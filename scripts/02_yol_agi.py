"""Aşama 2.2: Yol ağı indirme, öznitelik tamamlama, darboğaz (köprü/eklem) ve çıkış analizi."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import osmnx as ox
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRS_PROJ = CFG["crs_projected"]
CRS_GEO = CFG["crs_geographic"]
NET_BUF = float(CFG["wui"]["network_buffer_m"])
DEFAULT_SPEED = CFG["roads"]["default_speed_kmh"]
DEFAULT_LANES = CFG["roads"]["default_lanes"]


def _first_val(val):
    if isinstance(val, list):
        return val[0] if val else None
    return val


def _parse_numeric(val):
    val = _first_val(val)
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip().split()[0].replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def impute_edge_attributes(edges: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Eksik maxspeed ve lanes değerlerini config varsayılanlarıyla doldurur ve *_imputed işaretler."""
    edges = edges.copy()
    for col in ["highway", "lanes", "maxspeed", "width", "oneway", "name", "ref"]:
        if col not in edges.columns:
            edges[col] = None

    edges["highway_clean"] = edges["highway"].apply(lambda v: str(_first_val(v) or "unclassified"))

    # maxspeed
    parsed_speed = edges["maxspeed"].apply(_parse_numeric)
    edges["maxspeed_imputed"] = parsed_speed.isna()
    edges["maxspeed_kmh"] = [
        sp if pd.notna(sp) else float(DEFAULT_SPEED.get(hw, DEFAULT_SPEED["unclassified"]))
        for sp, hw in zip(parsed_speed, edges["highway_clean"])
    ]

    # lanes
    parsed_lanes = edges["lanes"].apply(_parse_numeric)
    edges["lanes_imputed"] = parsed_lanes.isna()
    edges["lanes_clean"] = [
        int(round(ln)) if pd.notna(ln) else int(DEFAULT_LANES.get(hw, DEFAULT_LANES["unclassified"]))
        for ln, hw in zip(parsed_lanes, edges["highway_clean"])
    ]

    # width
    parsed_width = edges["width"].apply(_parse_numeric)
    edges["width_missing"] = parsed_width.isna()
    edges["width_m"] = parsed_width

    return edges


def plot_network(
    area_key: str,
    calisma_poly,
    edges: gpd.GeoDataFrame,
    bridges: gpd.GeoDataFrame,
    art_pts: gpd.GeoDataFrame,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
    gpd.GeoSeries([calisma_poly], crs=CRS_PROJ).boundary.plot(
        ax=ax, color="#1565c0", linewidth=1.5, linestyle="--", label="Çalışma Alanı Sınırı"
    )
    edges.plot(ax=ax, color="#9e9e9e", linewidth=0.6, alpha=0.8, label="Yol Ağı")
    if not bridges.empty:
        bridges.plot(ax=ax, color="#d32f2f", linewidth=1.8, label="Köprü Kenarlar (Kritik)")
    if not art_pts.empty:
        art_pts.plot(ax=ax, color="#ff6f00", markersize=18, zorder=5, label="Eklem Noktaları")

    ax.set_title(f"Yol Ağı ve Darboğazlar: {area_key}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Doğu (m, EPSG:5253)")
    ax.set_ylabel("Kuzey (m, EPSG:5253)")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    study_gpkg = ROOT / "data" / "processed" / "study_areas.gpkg"
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")

    summary_rows = []
    crossing_rows = []

    for _, row in calisma_gdf.iterrows():
        area_key = row["study_area"]
        calisma_poly = row.geometry
        buf_poly_proj = calisma_poly.buffer(NET_BUF)
        buf_poly_geo = gpd.GeoSeries([buf_poly_proj], crs=CRS_PROJ).to_crs(CRS_GEO).iloc[0]

        print(f"[{area_key}] OSMnx sürüş ağı indiriliyor (tampon={NET_BUF:.0f} m)...")
        G = ox.graph_from_polygon(buf_poly_geo, network_type="drive", simplify=True)
        G_proj = ox.project_graph(G, to_crs=CRS_PROJ)

        nodes, edges = ox.graph_to_gdfs(G_proj)
        edges = impute_edge_attributes(edges)

        # Yönsüz graf (basit graf) üzerinden yapısal analiz
        G_undir = nx.Graph(G_proj.to_undirected())
        n_comp = nx.number_connected_components(G_undir)
        largest_comp = max(len(c) for c in nx.connected_components(G_undir)) if G_undir.number_of_nodes() > 0 else 0

        # Çıkmaz sokaklar (derece == 1)
        deg1_nodes = [n for n, d in G_undir.degree() if d == 1]
        dead_end_ratio = (len(deg1_nodes) / G_undir.number_of_nodes() * 100.0) if G_undir.number_of_nodes() > 0 else 0.0

        # Köprü kenarlar ve eklem noktaları
        bridge_pairs = set()
        for u, v in nx.bridges(G_undir):
            bridge_pairs.add((u, v))
            bridge_pairs.add((v, u))

        art_node_ids = set(nx.articulation_points(G_undir))
        edges["is_bridge"] = [((u, v) in bridge_pairs) for u, v, _ in edges.index]
        nodes["is_articulation"] = [n in art_node_ids for n in nodes.index]

        bridges_gdf = edges[edges["is_bridge"]].copy()
        art_gdf = nodes[nodes["is_articulation"]].copy()

        # Çalışma alanı sınırını geçen yollar
        boundary = calisma_poly.boundary
        crossings = edges[edges.intersects(boundary)].copy()
        for _, er in crossings.iterrows():
            crossing_rows.append(
                {
                    "study_area": area_key,
                    "name": _first_val(er.get("name")) or "",
                    "ref": _first_val(er.get("ref")) or "",
                    "highway": er["highway_clean"],
                    "lanes": er["lanes_clean"],
                    "maxspeed_kmh": er["maxspeed_kmh"],
                }
            )

        # Yol sınıfı dağılımı
        hw_dist = edges["highway_clean"].value_counts().to_dict()
        total_km = edges["length"].sum() / 1000.0

        summary_rows.append(
            {
                "study_area": area_key,
                "dugum_sayisi": int(len(nodes)),
                "kenar_sayisi": int(len(edges)),
                "toplam_yol_km": round(float(total_km), 2),
                "baglantili_bilesen_sayisi": int(n_comp),
                "en_buyuk_bilesen_orani_pct": round(largest_comp / len(nodes) * 100.0, 2) if len(nodes) else 0.0,
                "cikmaz_sokak_sayisi": int(len(deg1_nodes)),
                "cikmaz_sokak_orani_pct": round(dead_end_ratio, 2),
                "kopru_kenar_sayisi": int(len(bridges_gdf)),
                "eklem_noktasi_sayisi": int(len(art_gdf)),
                "sinir_gecen_kenar_sayisi": int(len(crossings)),
                "eksik_genislik_orani_pct": round(float(edges["width_missing"].mean() * 100.0), 2),
                "eksik_serit_orani_pct": round(float(edges["lanes_imputed"].mean() * 100.0), 2),
                "eksik_hiz_orani_pct": round(float(edges["maxspeed_imputed"].mean() * 100.0), 2),
                "yol_sinifi_dagilimi": json.dumps(hw_dist, ensure_ascii=False),
            }
        )

        # Çıktılar: GPKG, GraphML, PNG
        out_gpkg = ROOT / "data" / "processed" / f"roads_{area_key}.gpkg"
        if out_gpkg.exists():
            out_gpkg.unlink()
        nodes.to_file(out_gpkg, layer="nodes", driver="GPKG")
        edges.to_file(out_gpkg, layer="edges", driver="GPKG")
        if not bridges_gdf.empty:
            bridges_gdf.to_file(out_gpkg, layer="bridges", driver="GPKG")
        if not art_gdf.empty:
            art_gdf.to_file(out_gpkg, layer="articulation_points", driver="GPKG")

        ox.save_graphml(G_proj, filepath=ROOT / "data" / "processed" / f"roads_{area_key}.graphml")
        plot_network(
            area_key,
            calisma_poly,
            edges,
            bridges_gdf,
            art_gdf,
            ROOT / "outputs" / "maps" / f"02_yol_agi_{area_key}.png",
        )

    out_tables = ROOT / "outputs" / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_tables / "yol_agi_ozet.csv", index=False, encoding="utf-8-sig")

    crossing_df = pd.DataFrame(crossing_rows).drop_duplicates()
    crossing_df.to_csv(out_tables / "sinir_gecen_yollar.csv", index=False, encoding="utf-8-sig")

    print("\n--- AŞAMA 2.2 ÖZET ---")
    print(summary_df.drop(columns=["yol_sinifi_dagilimi"]).to_string(index=False))
    print(f"\nSınır geçen benzersiz yol kaydı: {len(crossing_df)}")


if __name__ == "__main__":
    main()
