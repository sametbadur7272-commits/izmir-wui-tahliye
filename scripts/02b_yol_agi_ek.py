"""Aşama 2.2 ek analizleri (a-d, f) ve wui_bandi -> wui_aday_bandi yeniden adlandırma."""

from __future__ import annotations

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


def rename_wui_layer(study_gpkg: Path) -> None:
    """study_areas.gpkg içindeki wui_bandi katmanını wui_aday_bandi olarak yeniden adlandırır."""
    import sqlite3

    with sqlite3.connect(study_gpkg) as conn:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='wui_bandi'")
        if cur.fetchone():
            cur.execute("ALTER TABLE wui_bandi RENAME TO wui_aday_bandi")
            cur.execute("UPDATE gpkg_contents SET table_name='wui_aday_bandi', identifier='wui_aday_bandi' WHERE table_name='wui_bandi'")
            cur.execute("UPDATE gpkg_geometry_columns SET table_name='wui_aday_bandi' WHERE table_name='wui_bandi'")
            conn.commit()
            print("study_areas.gpkg: 'wui_bandi' -> 'wui_aday_bandi' olarak yeniden adlandırıldı.")


def analyze_graph_metrics(G_proj, label: str) -> dict:
    """(a) retain_all bileşenleri, (b) çıkmaz olmayan anlamlı köprüler ve temel metrikler."""
    G_undir = nx.Graph(G_proj.to_undirected())
    n_nodes = G_undir.number_of_nodes()
    n_edges = G_undir.number_of_edges()
    comps = sorted([len(c) for c in nx.connected_components(G_undir)], reverse=True)
    n_comp = len(comps)
    largest_pct = (comps[0] / n_nodes * 100.0) if n_nodes else 0.0

    deg1 = [n for n, d in G_undir.degree() if d == 1]
    dead_end_pct = (len(deg1) / n_nodes * 100.0) if n_nodes else 0.0

    all_bridges = list(nx.bridges(G_undir))
    art_pts = list(nx.articulation_points(G_undir))

    # (b) Anlamlı köprüler: her iki tarafında da >= 5 düğüm olan köprüler (çıkmaz dal olmayan)
    meaningful_bridges = []
    for u, v in all_bridges:
        if G_undir.degree(u) == 1 or G_undir.degree(v) == 1:
            continue
        G_undir.remove_edge(u, v)
        c_u = len(nx.node_connected_component(G_undir, u))
        c_v = len(nx.node_connected_component(G_undir, v))
        G_undir.add_edge(u, v)
        if min(c_u, c_v) >= 5:
            meaningful_bridges.append((u, v, min(c_u, c_v)))

    return {
        "kapsam": label,
        "dugum": n_nodes,
        "kenar": n_edges,
        "bilesen_sayisi": n_comp,
        "en_buyuk_bilesen_pct": round(largest_pct, 2),
        "cikmaz_dugum": len(deg1),
        "cikmaz_orani_pct": round(dead_end_pct, 2),
        "toplam_kopru": len(all_bridges),
        "anlamli_kopru_min5": len(meaningful_bridges),
        "eklem_noktasi": len(art_pts),
    }


def main() -> None:
    study_gpkg = ROOT / "data" / "processed" / "study_areas.gpkg"
    rename_wui_layer(study_gpkg)

    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")
    wui_gdf = gpd.read_file(study_gpkg, layer="wui_aday_bandi")
    mahalleler_gdf = gpd.read_file(study_gpkg, layer="mahalleler")

    rows_a_b = []
    rows_c = []

    for _, row in calisma_gdf.iterrows():
        area_key = row["study_area"]
        buf_poly_proj = row.geometry.buffer(NET_BUF)
        buf_poly_geo = gpd.GeoSeries([buf_poly_proj], crs=CRS_PROJ).to_crs(CRS_GEO).iloc[0]

        print(f"[{area_key}] retain_all=True ile ağ indiriliyor...")
        G_raw = ox.graph_from_polygon(buf_poly_geo, network_type="drive", simplify=True, retain_all=True)
        G_raw_proj = ox.project_graph(G_raw, to_crs=CRS_PROJ)
        rows_a_b.append(analyze_graph_metrics(G_raw_proj, f"{area_key} (retain_all=True, 3km)"))

        # (c) WUI aday bandının 500 m çevresi
        wui_poly = wui_gdf[wui_gdf["study_area"] == area_key].geometry.iloc[0]
        wui_500_proj = wui_poly.buffer(500.0)
        nodes_gdf, _ = ox.graph_to_gdfs(G_raw_proj)
        sub_nodes = nodes_gdf[nodes_gdf.intersects(wui_500_proj)].index
        G_wui500 = G_raw_proj.subgraph(sub_nodes).copy()
        rows_c.append(analyze_graph_metrics(G_wui500, f"{area_key} (WUI+500m)"))

        # (d) Yakaköy yoğun sokak dokusu haritası
        if area_key == "bornova_yakakoy":
            _, edges_gdf = ox.graph_to_gdfs(G_raw_proj)
            yak_poly = mahalleler_gdf[mahalleler_gdf["study_area"] == "bornova_yakakoy"]
            fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
            edges_gdf.plot(ax=ax, color="#757575", linewidth=0.5, alpha=0.7, label="Sokak Dokusu (3 km tampon)")
            yak_poly.boundary.plot(ax=ax, color="#d32f2f", linewidth=2.0, label="Yakaköy Mahalle Sınırı")
            ax.set_title("Yakaköy Mahalle Poligonu ve Çevre Sokak Dokusu", fontsize=13, fontweight="bold")
            ax.set_xlabel("Doğu (m, EPSG:5253)")
            ax.set_ylabel("Kuzey (m, EPSG:5253)")
            ax.legend(loc="upper right")
            ax.grid(True, linestyle=":", alpha=0.5)
            plt.tight_layout()
            fig.savefig(ROOT / "outputs" / "maps" / "02d_yakakoy_sokak_dokusu.png", dpi=150)
            plt.close(fig)

    print("\n=== (a-b) RETAIN_ALL=TRUE VE ANLAMLI KÖPRÜLER ===")
    print(pd.DataFrame(rows_a_b).to_string(index=False))

    print("\n=== (c) WUI ADAY BANDI + 500 M ÇEVRESİ ===")
    print(pd.DataFrame(rows_c).to_string(index=False))

    # (f) sinir_gecen_yollar.csv
    crossing_df = pd.read_csv(ROOT / "outputs" / "tables" / "sinir_gecen_yollar.csv")
    print("\n=== (f) SINIR GEÇEN YOLLAR ===")
    print(crossing_df[["study_area", "name", "ref", "highway"]].to_string(index=False))


if __name__ == "__main__":
    main()
