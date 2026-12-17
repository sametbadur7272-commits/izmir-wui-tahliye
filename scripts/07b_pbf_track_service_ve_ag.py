"""ADIM 1b, 2 ve 3: Geofabrik PBF'den track+service çıkarımı, ağ genişletme, snap, süreler ve izole konutlar."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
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
DEFAULT_SPEED = CFG["roads"]["default_speed_kmh"]

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MAP_DIR = ROOT / "outputs" / "maps"
TAB_DIR = ROOT / "outputs" / "tables"

ARTERIAL_HW = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
E3_SINKS = {2212699365, 2566123111, 33083153, 130237642, 130237709, 130237710, 282969187, 358703831}


class TrackServiceHandler(osmium.SimpleHandler):
    def __init__(self, union_bbox: tuple[float, float, float, float]):
        super().__init__()
        self.minx, self.miny, self.maxx, self.maxy = union_bbox
        self.ways = []

    def way(self, w):
        hw = w.tags.get("highway")
        if hw not in ("track", "service"):
            return
        coords = []
        in_bbox = False
        for n in w.nodes:
            if n.location.valid():
                lon, lat = n.lon, n.lat
                coords.append((lon, lat))
                if self.minx <= lon <= self.maxx and self.miny <= lat <= self.maxy:
                    in_bbox = True
        if in_bbox and len(coords) >= 2:
            self.ways.append({
                "osmid": int(w.id),
                "highway": hw,
                "name": w.tags.get("name", ""),
                "oneway": w.tags.get("oneway", "no") == "yes",
                "node_ids": [int(n.ref) for n in w.nodes if n.location.valid()],
                "coords": coords,
                "geometry": LineString(coords),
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
        return "; ".join(str(x) for x in val if x)
    s = str(val or "").strip()
    return s if s and s.lower() != "nan" else "-"


def main() -> None:
    pbf_path = RAW_DIR / "turkey-latest.osm.pbf"
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")
    wui_gdf = gpd.read_file(study_gpkg, layer="wui_aday_bandi")

    # Birleşik bbox (İzmir pilot alanları + 3 km tampon)
    all_buf_geo = gpd.GeoSeries([calisma_gdf.geometry.buffer(NET_BUF).union_all()], crs=CRS_PROJ).to_crs(CRS_GEO)
    union_bbox = tuple(all_buf_geo.total_bounds)

    print(f"PBF okunuyor: {pbf_path.name} (bbox={union_bbox})...", flush=True)
    handler = TrackServiceHandler(union_bbox)
    handler.apply_file(str(pbf_path), locations=True)
    ts_all = gpd.GeoDataFrame(handler.ways, crs=CRS_GEO).drop_duplicates(subset=["osmid"]).to_crs(CRS_PROJ)
    print(f"PBF'den toplam {len(ts_all)} tekil track/service yolu çıkarıldı.", flush=True)

    snap_comp_rows = []
    time_rows = []
    sens_rows = []
    iso_detail_rows = []

    fig_iso, axes_iso = plt.subplots(1, 2, figsize=(14, 7), dpi=150)

    for ax, area_key in zip(axes_iso, ["bornova_yakakoy", "buca"]):
        row = calisma_gdf[calisma_gdf["study_area"] == area_key].iloc[0]
        buf_proj = row.geometry.buffer(NET_BUF)
        ts_sub = ts_all[ts_all.intersects(buf_proj)].copy()
        ts_sub["len_km"] = ts_sub.geometry.length / 1000.0
        print(f"\n=== ADIM 1b [{area_key}] PBF TRACK+SERVICE ===")
        print(ts_sub.groupby("highway")["len_km"].agg(["count", "sum"]).to_string())

        # Mevcut drive ağı
        G_drive = ox.load_graphml(PROC_DIR / f"roads_{area_key}.graphml")
        G_exp = G_drive.copy()

        # track+service kenarlarını ekle (düğümler EPSG:5253 koordinatlarıyla)
        for _, tr in ts_sub.iterrows():
            pts_proj = list(tr.geometry.coords)
            nids = tr["node_ids"]
            if len(pts_proj) != len(nids):
                continue
            for nid, (px, py) in zip(nids, pts_proj):
                if nid not in G_exp:
                    G_exp.add_node(nid, x=float(px), y=float(py))
            for i in range(len(nids) - 1):
                u, v = nids[i], nids[i + 1]
                p1, p2 = pts_proj[i], pts_proj[i + 1]
                seg_len = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                if seg_len <= 0:
                    continue
                G_exp.add_edge(u, v, highway=tr["highway"], length=seg_len, speed_imputed=True, geometry=LineString([p1, p2]))
                if not tr["oneway"]:
                    G_exp.add_edge(v, u, highway=tr["highway"], length=seg_len, speed_imputed=True, geometry=LineString([p2, p1]))

        bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
        konut = bld[bld["eligible_pop"]].copy()
        pts = konut.geometry.representative_point()

        # Snap önce/sonra
        _, d_before = ox.distance.nearest_edges(G_drive, pts.x.values, pts.y.values, return_dist=True)
        ne_after, d_after = ox.distance.nearest_edges(G_exp, pts.x.values, pts.y.values, return_dist=True)
        d_before = np.asarray(d_before, dtype=float)
        d_after = np.asarray(d_after, dtype=float)

        snap_comp_rows.append({
            "study_area": area_key,
            "once_medyan_m": round(float(np.median(d_before)), 2),
            "sonra_medyan_m": round(float(np.median(d_after)), 2),
            "once_p95_m": round(float(np.quantile(d_before, 0.95)), 2),
            "sonra_p95_m": round(float(np.quantile(d_after, 0.95)), 2),
            "once_gt100m": int((d_before > SNAP_M).sum()),
            "sonra_gt100m": int((d_after > SNAP_M).sum()),
            "sonra_gt100m_pct": round(float((d_after > SNAP_M).mean() * 100.0), 2),
        })

        # İzole konutlar (sonra > 100 m)
        G_undir = nx.Graph(G_exp.to_undirected())
        largest_comp = max(nx.connected_components(G_undir), key=len)
        snap_u = [e[0] for e in ne_after]
        not_main = ~pd.Series(snap_u).isin(largest_comp).values
        iso_mask = (d_after > SNAP_M) | not_main

        # Sınıflandırma: 50 m içinde ağ düğümü var mı (OSM bağlantı hatası olasılığı) vs gerçek izolasyon olasılığı
        for idx_i in np.where(not_main | (d_after > SNAP_M))[0]:
            pt = pts.iloc[idx_i]
            e_uv = ne_after[idx_i]
            ed = G_exp.get_edge_data(e_uv[0], e_uv[1])
            hw_near = _clean(next(iter(ed.values())).get("highway")) if ed else "-"
            cls = "OSM bağlantı hatası olasılığı (uydu ile doğrulanacak)" if d_after[idx_i] <= 50.0 else "Gerçek izolasyon / uzak yol olasılığı (uydu ile doğrulanacak)"
            iso_detail_rows.append({
                "study_area": area_key,
                "en_yakin_kenar_m": round(float(d_after[idx_i]), 1),
                "en_yakin_sinif": hw_near,
                "ana_bilesen_disi": bool(not_main[idx_i]),
                "siniflandirma": cls,
            })

        # Harita (06_izole_konutlar.png)
        edges_d = ox.graph_to_gdfs(G_drive, nodes=False)
        edges_d.plot(ax=ax, color="#bdbdbd", linewidth=0.5, alpha=0.7)
        gpd.GeoSeries([row.geometry], crs=CRS_PROJ).boundary.plot(ax=ax, color="#1565c0", linewidth=1.2, linestyle="--")
        if iso_mask.any():
            gpd.GeoSeries(pts[iso_mask], crs=CRS_PROJ).plot(ax=ax, color="#d32f2f", markersize=14, zorder=6, label=f"İzole / >100 m ({int(iso_mask.sum())})")
        ax.set_title(f"{area_key}: track+service Sonrası İzole/>100m ({int(iso_mask.sum())})")
        ax.legend(loc="upper right")
        ax.grid(True, linestyle=":", alpha=0.5)

        # Çıkış süreleri (track=15 km/s) + Yakaköy E2a duyarlılık (10 ve 20 km/s)
        nodes_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="nodes")
        edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="edges")
        wui_500 = wui_gdf[wui_gdf["study_area"] == area_key].geometry.iloc[0].buffer(500.0)
        outside_nodes = set(nodes_gdf[~nodes_gdf.within(wui_500)]["osmid"])
        cross_edges = edges_gdf[edges_gdf.intersects(wui_500.boundary)]
        e2b = (set(cross_edges["u"]).union(set(cross_edges["v"]))) & outside_nodes
        c_art = cross_edges[cross_edges["highway"].apply(lambda x: _clean(x).split(";")[0] in ARTERIAL_HW)]
        e2a = (set(c_art["u"]).union(set(c_art["v"]))) & outside_nodes

        if area_key == "buca":
            b_edges = edges_gdf[edges_gdf.intersects(row.geometry.boundary) & edges_gdf["highway"].apply(lambda x: _clean(x).split(";")[0] in ARTERIAL_HW)]
            e1 = set(b_edges["u"]).union(set(b_edges["v"]))
            sinks_map = {"E1_sinir_ana_arter": e1, "E2a_cordon_secondary+": e2a, "E2b_cordon_tum": e2b, "E3_duzeltilmis_8sink": E3_SINKS}
        else:
            sinks_map = {"E2a_cordon_secondary+": e2a, "E2b_cordon_tum": e2b}

        track_speeds = [15.0, 10.0, 20.0] if area_key == "bornova_yakakoy" else [15.0]
        for tsp in track_speeds:
            for _, _, _, d in G_exp.edges(keys=True, data=True):
                hw = _clean(d.get("highway", "unclassified")).split(";")[0].strip()
                if hw == "track":
                    sp = tsp
                else:
                    try:
                        sp = float(str(d.get("maxspeed")).split()[0]) if d.get("maxspeed") else float(DEFAULT_SPEED.get(hw, 30.0))
                    except ValueError:
                        sp = float(DEFAULT_SPEED.get(hw, 30.0))
                d["tt_s"] = float(d.get("length", 0.0)) / (sp / 3.6)

            G_rev = G_exp.reverse(copy=False)
            for sname, snodes in sinks_map.items():
                dists = nx.multi_source_dijkstra_path_length(G_rev, snodes, weight="tt_s")
                t_min = np.array([dists.get(u, np.nan) for u in snap_u]) / 60.0
                wA = konut["pop_eq_bina"].values
                if tsp == 15.0:
                    time_rows.append({
                        "study_area": area_key, "cikis_tanimi": sname,
                        "medyan_dk": round(weighted_q(t_min, wA, 0.50), 2),
                        "p95_dk": round(weighted_q(t_min, wA, 0.95), 2),
                        "maks_dk": round(float(np.nanmax(t_min)), 2),
                    })
                if area_key == "bornova_yakakoy" and sname == "E2a_cordon_secondary+":
                    sens_rows.append({
                        "track_hiz_kmh": tsp,
                        "medyan_dk": round(weighted_q(t_min, wA, 0.50), 2),
                        "p95_dk": round(weighted_q(t_min, wA, 0.95), 2),
                        "maks_dk": round(float(np.nanmax(t_min)), 2),
                    })

    plt.tight_layout()
    fig_iso.savefig(MAP_DIR / "06_izole_konutlar.png", dpi=150)
    plt.close(fig_iso)

    pd.DataFrame(snap_comp_rows).to_csv(TAB_DIR / "snap_once_sonra_pbf.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(time_rows).to_csv(TAB_DIR / "cikis_sureleri_track_dahil.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sens_rows).to_csv(TAB_DIR / "yakakoy_track_hiz_duyarlilik.csv", index=False, encoding="utf-8-sig")
    if iso_detail_rows:
        pd.DataFrame(iso_detail_rows).to_csv(TAB_DIR / "izole_konutlar_siniflandirma.csv", index=False, encoding="utf-8-sig")

    print("\n=== ADIM 2: SNAP ÖNCE / SONRA ===")
    print(pd.DataFrame(snap_comp_rows).to_string(index=False))
    print("\n=== ADIM 2: ÇIKIŞ SÜRELERİ (TRACK=15 km/s DAHİL) ===")
    print(pd.DataFrame(time_rows).to_string(index=False))
    print("\n=== ADIM 2: YAKAKÖY E2a TRACK HIZ DUYARLILIĞI ===")
    print(pd.DataFrame(sens_rows).to_string(index=False))


if __name__ == "__main__":
    main()
