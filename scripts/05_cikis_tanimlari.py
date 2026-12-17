"""Aşama 3 (Adım 1): E1, E2, E3 tahliye çıkış tanımları ve 100 m snap / izole bina kontrolü."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRS_PROJ = CFG["crs_projected"]
PROC_DIR = ROOT / "data" / "processed"
MAP_DIR = ROOT / "outputs" / "maps"
TAB_DIR = ROOT / "outputs" / "tables"

SNAP_M = float(CFG["evacuation"]["snap_threshold_m"])
ARTERIAL_HW = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}


def _hw(val) -> str:
    if isinstance(val, list):
        return str(val[0]) if val else ""
    return str(val or "")


def get_exit_nodes(area_key: str, calisma_poly, wui_poly, nodes_gdf: gpd.GeoDataFrame, edges_gdf: gpd.GeoDataFrame) -> dict[str, set]:
    """E1, E2, E3 çıkış düğümü kümelerini döndürür."""
    # E1: çalışma alanı sınırını geçen ana arterler (motorway..secondary)
    boundary = calisma_poly.boundary
    e1_edges = edges_gdf[edges_gdf.intersects(boundary) & edges_gdf["highway"].apply(_hw).isin(ARTERIAL_HW)]
    e1_nodes = set(e1_edges["u"]).union(set(e1_edges["v"]))

    # E2: WUI aday bandının 500 m dışında kalan secondary ve üstü yol düğümleri
    wui_500 = wui_poly.buffer(500.0)
    art_edges = edges_gdf[edges_gdf["highway"].apply(_hw).isin(ARTERIAL_HW)]
    art_nodes = set(art_edges["u"]).union(set(art_edges["v"]))
    outside_nodes = set(nodes_gdf[~nodes_gdf.within(wui_500)]["osmid"])
    e2_nodes = art_nodes & outside_nodes

    # E3: Buca için yalnızca Kaynaklar yolu + Çevre Yolu / Otoyol bağlantı düğümleri
    e3_nodes = set()
    if area_key == "buca":
        name_s = edges_gdf["name"].astype(str).str.lower() if "name" in edges_gdf.columns else pd.Series("", index=edges_gdf.index)
        ref_s = edges_gdf["ref"].astype(str).str.lower() if "ref" in edges_gdf.columns else pd.Series("", index=edges_gdf.index)
        hw_s = edges_gdf["highway"].apply(_hw)
        mask_e3 = (
            name_s.str.contains("kaynaklar", na=False)
            | name_s.str.contains("çevre yolu", na=False)
            | name_s.str.contains("otoyol", na=False)
            | ref_s.str.contains("o-30|o-31|e881", regex=True, na=False)
            | hw_s.isin({"motorway", "motorway_link"})
        )
        e3_edges = edges_gdf[mask_e3 & edges_gdf.intersects(calisma_poly.buffer(500.0))]
        e3_nodes = (set(e3_edges["u"]).union(set(e3_edges["v"]))) & outside_nodes

    return {"E1_sinir_ana_arter": e1_nodes, "E2_wui500_disi_arter": e2_nodes, "E3_buca_kaynaklar_otoyol": e3_nodes}


def main() -> None:
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")
    wui_gdf = gpd.read_file(study_gpkg, layer="wui_aday_bandi")

    exit_rows = []
    iso_rows = []

    for _, row in calisma_gdf.iterrows():
        area_key = row["study_area"]
        calisma_poly = row.geometry
        wui_poly = wui_gdf[wui_gdf["study_area"] == area_key].geometry.iloc[0]

        G = ox.load_graphml(PROC_DIR / f"roads_{area_key}.graphml")
        nodes_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="nodes")
        edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="edges")
        bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
        konut = bld[bld["eligible_pop"]].copy()
        pts = konut.geometry.representative_point()

        # Snap mesafe kontrolü
        nn, dists = ox.distance.nearest_nodes(G, pts.x.values, pts.y.values, return_dist=True)
        konut["snap_node"] = nn
        konut["snap_dist_m"] = dists
        snap_out = konut["snap_dist_m"] > SNAP_M

        exits_dict = get_exit_nodes(area_key, calisma_poly, wui_poly, nodes_gdf, edges_gdf)

        # Yönlü grafta ters graf üzerinden sink'lere ulaşılabilirlik
        G_rev = G.reverse(copy=False)
        for ename, enodes in exits_dict.items():
            if not enodes:
                continue
            reachable = set()
            for sn in enodes:
                if sn in G_rev:
                    reachable.update(nx.descendants(G_rev, sn))
                    reachable.add(sn)

            no_path = ~konut["snap_node"].isin(reachable)
            isolated = snap_out | no_path

            exit_rows.append({
                "study_area": area_key,
                "cikis_tanimi": ename,
                "cikis_dugum_sayisi": len(enodes),
                "toplam_konut_ge30m2": len(konut),
                "snap_gt100m": int(snap_out.sum()),
                "sinke_yolu_yok": int(no_path.sum()),
                "toplam_izole_bina": int(isolated.sum()),
                "izole_oran_pct": round(float(isolated.mean() * 100.0), 2),
            })

            if ename == "E1_sinir_ana_arter":
                iso_rows.append(konut[isolated].assign(study_area=area_key))

        # Harita: E1, E2, E3 çıkış düğümleri + izole binalar
        fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
        edges_gdf.plot(ax=ax, color="#bdbdbd", linewidth=0.5, alpha=0.7)
        gpd.GeoSeries([calisma_poly], crs=CRS_PROJ).boundary.plot(ax=ax, color="#1565c0", linewidth=1.4, linestyle="--", label="Çalışma Alanı")

        colors = {"E1_sinir_ana_arter": "#d32f2f", "E2_wui500_disi_arter": "#2e7d32", "E3_buca_kaynaklar_otoyol": "#ff6f00"}
        markers = {"E1_sinir_ana_arter": "o", "E2_wui500_disi_arter": "^", "E3_buca_kaynaklar_otoyol": "s"}
        for ename, enodes in exits_dict.items():
            if enodes:
                sub_n = nodes_gdf[nodes_gdf["osmid"].isin(enodes)]
                sub_n.plot(ax=ax, color=colors[ename], marker=markers[ename], markersize=26, zorder=6, label=f"{ename} ({len(enodes)})")

        ax.set_title(f"Tahliye Çıkış Tanımları (E1/E2/E3): {area_key}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Doğu (m, EPSG:5253)")
        ax.set_ylabel("Kuzey (m, EPSG:5253)")
        ax.legend(loc="upper right", fontsize=8.5)
        ax.grid(True, linestyle=":", alpha=0.5)
        plt.tight_layout()
        MAP_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(MAP_DIR / f"05_cikislar_{area_key}.png", dpi=150)
        plt.close(fig)

    out_df = pd.DataFrame(exit_rows)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(TAB_DIR / "cikis_tanimlari_ozet.csv", index=False, encoding="utf-8-sig")
    print("=== E1 / E2 / E3 ÇIKIŞ TANIMLARI VE İZOLE BİNA KONTROLÜ ===")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
