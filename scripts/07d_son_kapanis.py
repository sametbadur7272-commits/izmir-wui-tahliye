"""Aşama 3 son kapanış: Hiyerarşik snap (>100 m), 50 kayıp konut, Buca tracktype, track duyarlılığı ve uydu örneklemi."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmium
import osmnx as ox
import pandas as pd
import yaml
from shapely.geometry import LineString

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRS_PROJ = CFG["crs_projected"]
CRS_GEO = CFG["crs_geographic"]
NET_BUF = float(CFG["wui"]["network_buffer_m"])
SNAP_M = float(CFG["evacuation"]["snap_threshold_m"])
SEED = int(CFG["reproducibility"]["seed"])
DEFAULT_SPEED = CFG["roads"]["default_speed_kmh"]

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"


class TrackAttrHandler(osmium.SimpleHandler):
    def __init__(self, bbox_geo):
        super().__init__()
        self.minx, self.miny, self.maxx, self.maxy = bbox_geo
        self.ways = []

    def way(self, w):
        hw = w.tags.get("highway")
        if hw in ("track", "service"):
            c = [(n.lon, n.lat) for n in w.nodes if n.location.valid()]
            if len(c) >= 2 and any(self.minx <= x <= self.maxx and self.miny <= y <= self.maxy for x, y in c):
                self.ways.append({
                    "osmid": int(w.id),
                    "highway": hw,
                    "tracktype": w.tags.get("tracktype", "yok"),
                    "surface": w.tags.get("surface", "yok"),
                    "oneway": w.tags.get("oneway", "no") == "yes",
                    "nids": [int(n.ref) for n in w.nodes if n.location.valid()],
                    "geometry": LineString(c),
                })


def weighted_q(vals: np.ndarray, wts: np.ndarray, q: float) -> float:
    m = np.isfinite(vals) & np.isfinite(wts) & (wts > 0)
    if not m.any():
        return float("nan")
    v, w = vals[m], wts[m]
    idx = np.argsort(v)
    v, w = v[idx], w[idx]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def _clean(val) -> str:
    if isinstance(val, list):
        return str(val[0]) if val else ""
    return str(val or "")


def add_ts_to_graph(G_base: nx.MultiDiGraph, ts_df: gpd.GeoDataFrame) -> nx.MultiDiGraph:
    G = G_base.copy()
    for _, tr in ts_df.iterrows():
        p = list(tr.geometry.coords)
        ni = tr["nids"]
        if len(p) != len(ni):
            continue
        for nid, (x, y) in zip(ni, p):
            if nid not in G:
                G.add_node(nid, x=float(x), y=float(y))
        for i in range(len(ni) - 1):
            u, v = ni[i], ni[i + 1]
            ln = float(np.hypot(p[i + 1][0] - p[i][0], p[i + 1][1] - p[i][1]))
            if ln > 0:
                G.add_edge(u, v, highway=tr["highway"], length=ln)
                if not tr["oneway"]:
                    G.add_edge(v, u, highway=tr["highway"], length=ln)
    return G


def main() -> None:
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    cal_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")
    wui_gdf = gpd.read_file(study_gpkg, layer="wui_aday_bandi")

    all_buf_geo = gpd.GeoSeries([cal_gdf.geometry.buffer(NET_BUF).union_all()], crs=CRS_PROJ).to_crs(CRS_GEO)
    h = TrackAttrHandler(tuple(all_buf_geo.total_bounds))
    h.apply_file(str(RAW_DIR / "turkey-latest.osm.pbf"), locations=True)
    ts_all = gpd.GeoDataFrame(h.ways, crs=CRS_GEO).drop_duplicates("osmid").to_crs(CRS_PROJ)

    sample_rows = []
    sens_rows = []
    hier_rows = []

    for area_key in ["bornova_yakakoy", "buca"]:
        row = cal_gdf[cal_gdf["study_area"] == area_key].iloc[0]
        buf_p = row.geometry.buffer(NET_BUF)
        ts_sub = ts_all[ts_all.intersects(buf_p)].copy()

        if area_key == "buca":
            trk = ts_sub[ts_sub["highway"] == "track"]
            print("=== 3) BUCA TRACKTYPE & SURFACE DAĞILIMI ===")
            print("tracktype:\n" + trk["tracktype"].value_counts().to_string())
            print("surface (ilk 6):\n" + trk["surface"].value_counts().head(6).to_string())

        Gd = ox.load_graphml(PROC_DIR / f"roads_{area_key}.graphml")
        Ge = add_ts_to_graph(Gd, ts_sub)
        Ge_notrack = add_ts_to_graph(Gd, ts_sub[ts_sub["highway"] == "service"])

        bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
        konut = bld[bld["eligible_pop"]].copy()
        pts = konut.geometry.representative_point()
        pts_geo = gpd.GeoSeries(pts.values, crs=CRS_PROJ).to_crs(CRS_GEO)

        ned, dd = ox.distance.nearest_edges(Gd, pts.x.values, pts.y.values, return_dist=True)
        nee, de = ox.distance.nearest_edges(Ge, pts.x.values, pts.y.values, return_dist=True)
        dd = np.asarray(dd, dtype=float)
        de = np.asarray(de, dtype=float)

        # 1) Hiyerarşik snap: drive <= 100 m ise drive'da kal, >100 m ise track+service'e bağla
        use_ts = dd > SNAP_M
        d_hier = np.where(use_ts, de, dd)
        su_hier = [nee[i][0] if use_ts[i] else ned[i][0] for i in range(len(konut))]
        su_drive = [e[0] for e in ned]

        hier_rows.append({
            "study_area": area_key,
            "drive_medyan_m": round(float(np.median(dd)), 2),
            "eski_ts_medyan_m": round(float(np.median(de)), 2),
            "hiyerarsik_medyan_m": round(float(np.median(d_hier)), 2),
            "drive_p95_m": round(float(np.quantile(dd, 0.95)), 2),
            "hiyerarsik_p95_m": round(float(np.quantile(d_hier, 0.95)), 2),
            "drive_gt100m": int((dd > SNAP_M).sum()),
            "hiyerarsik_gt100m": int((d_hier > SNAP_M).sum()),
        })

        # Sinkler
        ng = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="nodes")
        eg = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="edges")
        w500 = wui_gdf[wui_gdf["study_area"] == area_key].geometry.iloc[0].buffer(500.0)
        out = set(ng[~ng.within(w500)]["osmid"])
        ce = eg[eg.intersects(w500.boundary)]
        e2b = (set(ce["u"]) | set(ce["v"])) & out
        e2a = (set(ce[ce["highway"].isin(["motorway", "trunk", "primary", "secondary"])]["u"]) |
               set(ce[ce["highway"].isin(["motorway", "trunk", "primary", "secondary"])]["v"])) & out

        # Drive baz süreleri
        for _, _, _, d in Gd.edges(keys=True, data=True):
            hw = _clean(d.get("highway", "unclassified")).split(";")[0]
            d["tt_s"] = float(d.get("length", 0.0)) / (float(DEFAULT_SPEED.get(hw, 30.0)) / 3.6)
        Gdr = Gd.reverse(copy=False)

        # 4) Track geçilebilirlik duyarlılığı (yok / 15 / 5 km/s)
        wA = konut["pop_eq_bina"].values
        for label, G_cur, tsp in [("track_yok", Ge_notrack, 0.0), ("track_15kmh", Ge, 15.0), ("track_5kmh", Ge, 5.0)]:
            for _, _, _, d in G_cur.edges(keys=True, data=True):
                hw = _clean(d.get("highway", "unclassified")).split(";")[0]
                sp = tsp if hw == "track" else float(DEFAULT_SPEED.get(hw, 30.0))
                d["tt_s"] = float(d.get("length", 0.0)) / (sp / 3.6)
            Gr = G_cur.reverse(copy=False)
            for sname, sn in [("E2a", e2a), ("E2b", e2b)]:
                dn = nx.multi_source_dijkstra_path_length(Gr, sn, weight="tt_s")
                tn = np.array([dn.get(u, np.nan) for u in su_hier]) / 60.0
                sens_rows.append({
                    "study_area": area_key, "senaryo": label, "cikis": sname,
                    "medyan_dk": round(weighted_q(tn, wA, 0.50), 2),
                    "p95_dk": round(weighted_q(tn, wA, 0.95), 2),
                    "maks_dk": round(float(np.nanmax(tn)), 2),
                })
                if label == "track_15kmh":
                    do = nx.multi_source_dijkstra_path_length(Gdr, sn, weight="tt_s")
                    to = np.array([do.get(u, np.nan) for u in su_drive]) / 60.0
                    df = tn - to
                    print(f"[{area_key}] {sname} hiyerarşik fark: neg={int(np.sum(df < -1e-6))}, sifir={int(np.sum(np.abs(df) <= 1e-6))}, pos={int(np.sum(df > 1e-6))}, NaN={int(np.isnan(df).sum())}")

        # 5) Uydu doğrulaması örneklemi (seed=42)
        G_undir = nx.Graph(Ge.to_undirected())
        largest_comp = max(nx.connected_components(G_undir), key=len)
        kopuk_idx = np.where(~pd.Series([e[0] for e in nee]).isin(largest_comp).values)[0]
        gt100_idx = np.where(de > SNAP_M)[0]

        rng = np.random.default_rng(SEED)
        n_gt = 20 if area_key == "bornova_yakakoy" else 10
        n_kp = 10
        pick_gt = rng.choice(gt100_idx, size=min(n_gt, len(gt100_idx)), replace=False)
        pick_kp = rng.choice(kopuk_idx, size=min(n_kp, len(kopuk_idx)), replace=False)

        for grp_name, idxs in [("gt100m", pick_gt), ("kopuk_parca", pick_kp)]:
            for idx_i in idxs:
                sample_rows.append({
                    "study_area": area_key,
                    "grup": grp_name,
                    "seed": SEED,
                    "lat": round(float(pts_geo.iloc[idx_i].y), 6),
                    "lon": round(float(pts_geo.iloc[idx_i].x), 6),
                    "X_5253": round(float(pts.iloc[idx_i].x), 1),
                    "Y_5253": round(float(pts.iloc[idx_i].y), 1),
                    "en_yakin_yol_m": round(float(de[idx_i]), 1),
                })

    print("\n=== 1) HİYERARŞİK SNAP (>100 M) ÖZETİ ===")
    print(pd.DataFrame(hier_rows).to_string(index=False))
    print("\n=== 4) TRACK GEÇİLEBİLİRLİK DUYARLILIĞI ===")
    s_df = pd.DataFrame(sens_rows)
    s_df.to_csv(TAB_DIR / "track_gecilebilirlik_duyarlilik.csv", index=False, encoding="utf-8-sig")
    print(s_df.to_string(index=False))

    pd.DataFrame(sample_rows).to_csv(TAB_DIR / "uydu_dogrulama_orneklemi.csv", index=False, encoding="utf-8-sig")
    print(f"\n=== 5) UYDU DOĞRULAMA ÖRNEKLEMİ KAYDEDİLDİ ({len(sample_rows)} satır, seed={SEED}) ===")


if __name__ == "__main__":
    main()
