"""Ön kontrol 1-2: Yakaköy >100 m snap (drive vs track/service) ve retain_all izole 22/7 konut haritası."""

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
CRS_GEO = CFG["crs_geographic"]
NET_BUF = float(CFG["wui"]["network_buffer_m"])
SNAP_M = float(CFG["evacuation"]["snap_threshold_m"])
PROC_DIR = ROOT / "data" / "processed"
MAP_DIR = ROOT / "outputs" / "maps"
TAB_DIR = ROOT / "outputs" / "tables"


def _hw(val) -> str:
    if isinstance(val, list):
        return str(val[0]) if val else ""
    return str(val or "")


def yakakoy_snap_comparison() -> None:
    bld = gpd.read_file(PROC_DIR / "buildings_bornova_yakakoy.gpkg", layer="buildings")
    konut = bld[bld["eligible_pop"]].copy()
    pts = konut.geometry.representative_point()

    G_drive = ox.load_graphml(PROC_DIR / "roads_bornova_yakakoy.graphml")
    ne_d, dist_d = ox.distance.nearest_edges(G_drive, pts.x.values, pts.y.values, return_dist=True)
    dist_d = np.asarray(dist_d, dtype=float)
    edges_d = ox.graph_to_gdfs(G_drive, nodes=False)

    # >100 m olan 393 konutun drive ağındaki en yakın kenar highway sınıfı
    gt100_mask = dist_d > SNAP_M
    gt100_edges = [ne_d[i] for i in np.where(gt100_mask)[0]]
    hw_gt100 = [_hw(edges_d.loc[e, "highway"]) for e in gt100_edges]
    print("=== 1a) YAKAKÖY >100 M SNAP (393 KONUT) DRIVE EN YAKIN KENAR HIGHWAY DAĞILIMI ===")
    print(pd.Series(hw_gt100).value_counts().to_string())

    # (ii) track ve service dahil ağ (network_type="all" üzerinden track/service/drive)
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")
    yak_poly = calisma_gdf[calisma_gdf["study_area"] == "bornova_yakakoy"].geometry.iloc[0]
    buf_geo = gpd.GeoSeries([yak_poly.buffer(NET_BUF)], crs=CRS_PROJ).to_crs(CRS_GEO).iloc[0]

    print("\n[bornova_yakakoy] track+service dahil ağ indiriliyor...")
    G_all = ox.project_graph(
        ox.graph_from_polygon(buf_geo, network_type="all", simplify=True),
        to_crs=CRS_PROJ,
    )
    ne_a, dist_a = ox.distance.nearest_edges(G_all, pts.x.values, pts.y.values, return_dist=True)
    dist_a = np.asarray(dist_a, dtype=float)

    comp_df = pd.DataFrame([
        {
            "ag_secenegi": "(i) Yalnızca drive ağı",
            "konut": len(konut),
            "medyan_snap_m": round(float(np.median(dist_d)), 2),
            "p95_snap_m": round(float(np.quantile(dist_d, 0.95)), 2),
            "gt100m_zayif_bagli": int((dist_d > SNAP_M).sum()),
            "gt100m_oran_pct": round(float((dist_d > SNAP_M).mean() * 100.0), 2),
        },
        {
            "ag_secenegi": "(ii) track + service dahil (all)",
            "konut": len(konut),
            "medyan_snap_m": round(float(np.median(dist_a)), 2),
            "p95_snap_m": round(float(np.quantile(dist_a, 0.95)), 2),
            "gt100m_zayif_bagli": int((dist_a > SNAP_M).sum()),
            "gt100m_oran_pct": round(float((dist_a > SNAP_M).mean() * 100.0), 2),
        },
    ])
    comp_df.to_csv(TAB_DIR / "yakakoy_snap_karsilastirma.csv", index=False, encoding="utf-8-sig")
    print("\n=== 1b) YAKAKÖY SNAP KARŞILAŞTIRMA (drive vs all) ===")
    print(comp_df.to_string(index=False))


def isolated_homes_map() -> None:
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), dpi=150)
    for ax, (_, row) in zip(axes, calisma_gdf.iterrows()):
        area_key = row["study_area"]
        bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
        konut = bld[bld["eligible_pop"]].copy()
        pts = konut.geometry.representative_point()

        buf_geo = gpd.GeoSeries([row.geometry.buffer(NET_BUF)], crs=CRS_PROJ).to_crs(CRS_GEO).iloc[0]
        G_ret = ox.project_graph(
            ox.graph_from_polygon(buf_geo, network_type="drive", simplify=True, retain_all=True),
            to_crs=CRS_PROJ,
        )
        G_drive = ox.load_graphml(PROC_DIR / f"roads_{area_key}.graphml")
        ne_r, _ = ox.distance.nearest_edges(G_ret, pts.x.values, pts.y.values, return_dist=True)
        snap_u_r = [e[0] for e in ne_r]

        G_undir = nx.Graph(G_ret.to_undirected())
        largest_comp = max(nx.connected_components(G_undir), key=len)
        iso_mask = ~pd.Series(snap_u_r).isin(largest_comp).values
        iso_pts = pts[iso_mask]

        # Ana ağa uzaklıklar
        _, dist_main = ox.distance.nearest_edges(G_drive, iso_pts.x.values, iso_pts.y.values, return_dist=True)
        dist_main = np.asarray(dist_main, dtype=float)
        print(
            f"\n=== 2) {area_key} ANA BİLEŞEN DIŞI ({len(iso_pts)} KONUT) ANA AĞA UZAKLIK ==="
            f"\n  min={dist_main.min():.1f} m, medyan={np.median(dist_main):.1f} m, maks={dist_main.max():.1f} m"
        )

        edges_d = ox.graph_to_gdfs(G_drive, nodes=False)
        edges_d.plot(ax=ax, color="#bdbdbd", linewidth=0.5, alpha=0.7)
        gpd.GeoSeries([row.geometry], crs=CRS_PROJ).boundary.plot(ax=ax, color="#1565c0", linewidth=1.2, linestyle="--")
        gpd.GeoSeries(iso_pts, crs=CRS_PROJ).plot(ax=ax, color="#d32f2f", markersize=35, zorder=6, label=f"İzole konut ({len(iso_pts)})")
        ax.set_title(f"{area_key}: Ana Bileşen Dışı Konutlar ({len(iso_pts)})")
        ax.legend(loc="upper right")
        ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(MAP_DIR / "06_izole_konutlar.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    yakakoy_snap_comparison()
    isolated_homes_map()
