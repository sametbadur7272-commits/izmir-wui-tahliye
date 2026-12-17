"""5 netleştirme: kopuk parçaya snap vs >100m, 50m ana düğüm testi, 1397/1398, E2a/E2b farkı, tracktype/surface."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmium
import osmnx as ox
import pandas as pd
import yaml
from scipy.spatial import cKDTree
from shapely.geometry import LineString

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRS_PROJ = CFG["crs_projected"]
CRS_GEO = CFG["crs_geographic"]
NET_BUF = float(CFG["wui"]["network_buffer_m"])
DEFAULT_SPEED = CFG["roads"]["default_speed_kmh"]

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"


class TrackAttrHandler(osmium.SimpleHandler):
    def __init__(self, bbox_geo):
        super().__init__()
        self.minx, self.miny, self.maxx, self.maxy = bbox_geo
        self.ways = []

    def way(self, w):
        hw = w.tags.get("highway")
        if hw not in ("track", "service"):
            return
        coords = []
        in_b = False
        for n in w.nodes:
            if n.location.valid():
                coords.append((n.lon, n.lat))
                if self.minx <= n.lon <= self.maxx and self.miny <= n.lat <= self.maxy:
                    in_b = True
        if in_b and len(coords) >= 2:
            self.ways.append({
                "osmid": int(w.id),
                "highway": hw,
                "tracktype": w.tags.get("tracktype", "yok"),
                "surface": w.tags.get("surface", "yok"),
                "oneway": w.tags.get("oneway", "no") == "yes",
                "node_ids": [int(n.ref) for n in w.nodes if n.location.valid()],
                "geometry": LineString(coords),
            })


def _clean(val) -> str:
    if isinstance(val, list):
        return str(val[0]) if val else ""
    return str(val or "")


def main() -> None:
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")
    wui_gdf = gpd.read_file(study_gpkg, layer="wui_aday_bandi")

    all_buf_geo = gpd.GeoSeries([calisma_gdf.geometry.buffer(NET_BUF).union_all()], crs=CRS_PROJ).to_crs(CRS_GEO)
    handler = TrackAttrHandler(tuple(all_buf_geo.total_bounds))
    handler.apply_file(str(RAW_DIR / "turkey-latest.osm.pbf"), locations=True)
    ts_all = gpd.GeoDataFrame(handler.ways, crs=CRS_GEO).drop_duplicates(subset=["osmid"]).to_crs(CRS_PROJ)

    for area_key in ["bornova_yakakoy", "buca"]:
        row = calisma_gdf[calisma_gdf["study_area"] == area_key].iloc[0]
        buf_proj = row.geometry.buffer(NET_BUF)
        ts_sub = ts_all[ts_all.intersects(buf_proj)].copy()

        G_drive = ox.load_graphml(PROC_DIR / f"roads_{area_key}.graphml")
        G_exp = G_drive.copy()
        for _, tr in ts_sub.iterrows():
            pts_p = list(tr.geometry.coords)
            nids = tr["node_ids"]
            if len(pts_p) != len(nids):
                continue
            for nid, (px, py) in zip(nids, pts_p):
                if nid not in G_exp:
                    G_exp.add_node(nid, x=float(px), y=float(py))
            for i in range(len(nids) - 1):
                u, v = nids[i], nids[i + 1]
                p1, p2 = pts_p[i], pts_p[i + 1]
                ln = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                if ln > 0:
                    G_exp.add_edge(u, v, highway=tr["highway"], tracktype=tr["tracktype"], length=ln)
                    if not tr["oneway"]:
                        G_exp.add_edge(v, u, highway=tr["highway"], tracktype=tr["tracktype"], length=ln)

        bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
        konut = bld[bld["eligible_pop"]].copy()
        pts = konut.geometry.representative_point()

        ne_a, d_a = ox.distance.nearest_edges(G_exp, pts.x.values, pts.y.values, return_dist=True)
        d_a = np.asarray(d_a, dtype=float)
        snap_u = [e[0] for e in ne_a]

        G_undir = nx.Graph(G_exp.to_undirected())
        largest_comp = max(nx.connected_components(G_undir), key=len)
        kopuk = ~pd.Series(snap_u).isin(largest_comp).values
        gt100 = d_a > 100.0

        # 2) 50 m içinde ana bileşene ait düğüm var mı?
        main_coords = np.array([(G_exp.nodes[n]["x"], G_exp.nodes[n]["y"]) for n in largest_comp])
        tree = cKDTree(main_coords)
        b_coords = np.column_stack([pts.x.values, pts.y.values])
        dist_to_main_node, _ = tree.query(b_coords, k=1)
        has_main_50m = dist_to_main_node <= 50.0

        print(f"\n=== [{area_key}] 1-2) KOPUK PARÇAYA SNAP vs >100M & 50M ANA DÜĞÜM TESTİ ===")
        print(f"Toplam konut: {len(konut)} | >100m: {int(gt100.sum())} | kopuk parçaya snap: {int(kopuk.sum())} | "
              f"ikisinin kesişimi: {int((gt100 & kopuk).sum())}")
        print(f"Kopuk parçaya snap olanlardan 50m içinde ana düğüm olan (i - bağlantı hatası olasılığı): {int((kopuk & has_main_50m).sum())}")
        print(f"Kopuk parçaya snap olanlardan 50m içinde ana düğüm OLMAYAN (ii - gerçek izolasyon olasılığı): {int((kopuk & ~has_main_50m).sum())}")

        if area_key == "bornova_yakakoy":
            print("\n=== 5a) YAKAKÖY TRACKTYPE & SURFACE DAĞILIMI ===")
            trk = ts_sub[ts_sub["highway"] == "track"]
            print("tracktype:\n" + trk["tracktype"].value_counts().to_string())
            print("surface (ilk 6):\n" + trk["surface"].value_counts().head(6).to_string())

            # 4) Eski vs yeni süre farkı (E2a, E2b) + E2b maks track 10/15/20 + grade4-5=5 km/s
            nodes_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="nodes")
            edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="edges")
            wui_500 = wui_gdf[wui_gdf["study_area"] == area_key].geometry.iloc[0].buffer(500.0)
            outside_nodes = set(nodes_gdf[~nodes_gdf.within(wui_500)]["osmid"])
            cross_edges = edges_gdf[edges_gdf.intersects(wui_500.boundary)]
            e2b = (set(cross_edges["u"]).union(set(cross_edges["v"]))) & outside_nodes
            c_art = cross_edges[cross_edges["highway"].apply(lambda x: _clean(x).split(";")[0] in {"motorway", "trunk", "primary", "secondary"})]
            e2a = (set(c_art["u"]).union(set(c_art["v"]))) & outside_nodes

            # Eski (drive)
            ne_d, _ = ox.distance.nearest_edges(G_drive, pts.x.values, pts.y.values, return_dist=True)
            snap_u_d = [e[0] for e in ne_d]
            for _, _, _, d in G_drive.edges(keys=True, data=True):
                hw = _clean(d.get("highway", "unclassified")).split(";")[0]
                sp = float(DEFAULT_SPEED.get(hw, 30.0))
                d["tt_s"] = float(d.get("length", 0.0)) / (sp / 3.6)
            G_d_rev = G_drive.reverse(copy=False)

            print("\n=== 4 & 5b) YAKAKÖY SÜRE FARKI VE DUYARLILIK ===")
            for sname, snodes in [("E2a", e2a), ("E2b", e2b)]:
                d_old = nx.multi_source_dijkstra_path_length(G_d_rev, snodes, weight="tt_s")
                t_old = np.array([d_old.get(u, np.nan) for u in snap_u_d]) / 60.0

                for label, tsp, g45 in [("track=15", 15.0, None), ("track=10", 10.0, None), ("track=20", 20.0, None), ("track=15, grade4-5=5", 15.0, 5.0)]:
                    for _, _, _, d in G_exp.edges(keys=True, data=True):
                        hw = _clean(d.get("highway", "unclassified")).split(";")[0]
                        if hw == "track":
                            tt_t = d.get("tracktype", "yok")
                            sp = g45 if (g45 is not None and tt_t in ("grade4", "grade5")) else tsp
                        else:
                            sp = float(DEFAULT_SPEED.get(hw, 30.0))
                        d["tt_s"] = float(d.get("length", 0.0)) / (sp / 3.6)
                    d_new = nx.multi_source_dijkstra_path_length(G_exp.reverse(copy=False), snodes, weight="tt_s")
                    t_new = np.array([d_new.get(u, np.nan) for u in snap_u]) / 60.0
                    diff = t_new - t_old
                    n_neg = int(np.sum(diff < -1e-6))
                    n_zero = int(np.sum(np.abs(diff) <= 1e-6))
                    n_pos = int(np.sum(diff > 1e-6))
                    print(f"  {sname} [{label}]: maks={np.nanmax(t_new):.2f} dk | neg={n_neg}, sifir={n_zero}, pos={n_pos} | min={np.nanmin(diff):+.2f}, medyan={np.nanmedian(diff):+.2f}, P95={np.nanquantile(diff, 0.95):+.2f} dk")
                    if label == "track=15":
                        idx_m = int(np.nanargmax(t_new))
                        edo = next(iter(G_drive.get_edge_data(ne_d[idx_m][0], ne_d[idx_m][1]).values()))
                        edn = next(iter(G_exp.get_edge_data(ne_a[idx_m][0], ne_a[idx_m][1]).values()))
                        print(f"    -> Maks konut ({t_new[idx_m]:.2f} dk): eski={edo.get('highway')} | yeni={edn.get('highway')}")


if __name__ == "__main__":
    main()
