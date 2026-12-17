"""Aşama 3 (Düzeltme 1-2): En yakın kenara göre snap (100 m) ve retain_all=True izolasyon testi."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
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
TAB_DIR = ROOT / "outputs" / "tables"


def main() -> None:
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")

    snap_rows = []
    iso_rows = []

    for _, row in calisma_gdf.iterrows():
        area_key = row["study_area"]
        bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
        konut = bld[bld["eligible_pop"]].copy()
        pts = konut.geometry.representative_point()

        # 1) Mevcut drive ağı (GraphML) üzerinde en yakın kenara snap
        G_drive = ox.load_graphml(PROC_DIR / f"roads_{area_key}.graphml")
        ne, dists = ox.distance.nearest_edges(G_drive, pts.x.values, pts.y.values, return_dist=True)
        dists = np.asarray(dists, dtype=float)
        konut["edge_snap_m"] = dists
        konut["snap_u"] = [e[0] for e in ne]

        snap_rows.append({
            "study_area": area_key,
            "ag": "drive (simplify)",
            "konut_sayisi": len(konut),
            "medyan_snap_m": round(float(np.median(dists)), 2),
            "p95_snap_m": round(float(np.quantile(dists, 0.95)), 2),
            "gt100m_sayi": int((dists > SNAP_M).sum()),
            "gt100m_oran_pct": round(float((dists > SNAP_M).mean() * 100.0), 2),
        })

        # 2) retain_all=True ağı üzerinde bileşen ve izolasyon testi
        buf_geo = gpd.GeoSeries([row.geometry.buffer(NET_BUF)], crs=CRS_PROJ).to_crs(CRS_GEO).iloc[0]
        print(f"[{area_key}] retain_all=True ağı indiriliyor...")
        G_ret = ox.project_graph(
            ox.graph_from_polygon(buf_geo, network_type="drive", simplify=True, retain_all=True),
            to_crs=CRS_PROJ,
        )
        ne_r, dists_r = ox.distance.nearest_edges(G_ret, pts.x.values, pts.y.values, return_dist=True)
        snap_u_r = [e[0] for e in ne_r]

        G_undir = nx.Graph(G_ret.to_undirected())
        comps = sorted(nx.connected_components(G_undir), key=len, reverse=True)
        largest_comp = comps[0] if comps else set()
        node_to_comp = {}
        for cid, comp in enumerate(comps):
            for n in comp:
                node_to_comp[n] = cid

        konut_comp = pd.Series([node_to_comp.get(u, -1) for u in snap_u_r])
        not_in_largest = int((~pd.Series(snap_u_r).isin(largest_comp)).sum())

        iso_rows.append({
            "study_area": area_key,
            "bilesen_sayisi": len(comps),
            "en_buyuk_bilesen_dugum": len(largest_comp),
            "en_buyuk_disi_konut": not_in_largest,
            "en_buyuk_disi_oran_pct": round(not_in_largest / len(konut) * 100.0, 2),
            "konut_iceren_kucuk_bilesen_sayisi": int((konut_comp > 0).nunique()) if (konut_comp > 0).any() else 0,
        })

    s_df = pd.DataFrame(snap_rows)
    i_df = pd.DataFrame(iso_rows)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    s_df.to_csv(TAB_DIR / "snap_kenar_ozet.csv", index=False, encoding="utf-8-sig")
    i_df.to_csv(TAB_DIR / "izolasyon_retain_all_ozet.csv", index=False, encoding="utf-8-sig")

    print("\n=== (1) KENARA GÖRE SNAP ÖZETİ ===")
    print(s_df.to_string(index=False))
    print("\n=== (2) RETAIN_ALL=TRUE İZOLASYON TESTİ ===")
    print(i_df.to_string(index=False))


if __name__ == "__main__":
    main()
