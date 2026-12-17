"""Aşama 3 düzeltmeleri (1-7) ve kapanış özetleri."""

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
DEFAULT_SPEED = CFG["roads"]["default_speed_kmh"]

PROC_DIR = ROOT / "data" / "processed"
MAP_DIR = ROOT / "outputs" / "maps"
TAB_DIR = ROOT / "outputs" / "tables"

ARTERIAL_HW = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
E3_SINKS = {2212699365, 2566123111, 33083153, 130237642, 130237709, 130237710, 282969187, 358703831}


def _clean(val) -> str:
    if isinstance(val, list):
        return "; ".join(str(x) for x in val if x)
    s = str(val or "").strip()
    return s if s and s.lower() != "nan" else "-"


def weighted_q(vals: np.ndarray, wts: np.ndarray, q: float) -> float:
    m = np.isfinite(vals) & np.isfinite(wts) & (wts > 0)
    if not m.any():
        return float("nan")
    v, w = vals[m], wts[m]
    idx = np.argsort(v)
    v, w = v[idx], w[idx]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def prep_graph(area_key: str) -> tuple[nx.MultiDiGraph, float]:
    G = ox.load_graphml(PROC_DIR / f"roads_{area_key}.graphml")
    imp_cnt = 0
    tot_cnt = 0
    for _, _, _, data in G.edges(keys=True, data=True):
        tot_cnt += 1
        hw = _clean(data.get("highway", "unclassified")).split(";")[0].strip()
        sp = data.get("maxspeed")
        try:
            sp_val = float(str(sp).split()[0]) if sp else None
            imp = False
        except ValueError:
            sp_val = None
            imp = True
        if sp_val is None or sp_val <= 0:
            sp_val = float(DEFAULT_SPEED.get(hw, 30.0))
            imp = True
        if imp:
            imp_cnt += 1
        data["travel_time_s"] = float(data.get("length", 0.0)) / (sp_val / 3.6)
    return G, round(imp_cnt / tot_cnt * 100.0, 2) if tot_cnt else 0.0


def try_overpass_mirror_and_maps() -> str:
    """(1 ve 5) Alternatif Overpass aynası ile track+service ve izole 22/7 konut haritası."""
    ox.settings.overpass_url = "https://overpass.kumi.systems/api"
    ox.settings.requests_timeout = 30
    endpoint_used = ox.settings.overpass_url

    study_gpkg = PROC_DIR / "study_areas.gpkg"
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")

    # (5) Yakaköy track+service denemesi
    yak_poly = calisma_gdf[calisma_gdf["study_area"] == "bornova_yakakoy"].geometry.iloc[0]
    buf_geo = gpd.GeoSeries([yak_poly.buffer(NET_BUF)], crs=CRS_PROJ).to_crs(CRS_GEO).iloc[0]
    track_status = "tamamlanamadı"
    try:
        G_all = ox.project_graph(ox.graph_from_polygon(buf_geo, network_type="all", simplify=True), to_crs=CRS_PROJ)
        bld = gpd.read_file(PROC_DIR / "buildings_bornova_yakakoy.gpkg", layer="buildings")
        pts = bld[bld["eligible_pop"]].geometry.representative_point()
        _, dist_a = ox.distance.nearest_edges(G_all, pts.x.values, pts.y.values, return_dist=True)
        dist_a = np.asarray(dist_a, dtype=float)
        track_status = (
            f"Başarılı ({endpoint_used}): medyan={np.median(dist_a):.2f} m, "
            f"P95={np.quantile(dist_a, 0.95):.2f} m, >100m={(dist_a > SNAP_M).sum()} (%{(dist_a > SNAP_M).mean()*100:.2f})"
        )
    except Exception as exc:
        track_status = f"tamamlanamadı ({endpoint_used}: {type(exc).__name__})"
    print(f"=== (5) OVERPASS TRACK+SERVICE DENEMESİ ===\n{track_status}")

    # (1) İzole 22 (Buca) ve 7 (Yakaköy) konut haritası (yerel snap > 100 m veya küçük bileşen)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), dpi=150)
    for ax, (_, row) in zip(axes, calisma_gdf.iterrows()):
        area_key = row["study_area"]
        G_drive = ox.load_graphml(PROC_DIR / f"roads_{area_key}.graphml")
        edges_d = ox.graph_to_gdfs(G_drive, nodes=False)
        bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
        konut = bld[bld["eligible_pop"]].copy()
        pts = konut.geometry.representative_point()
        _, dist_d = ox.distance.nearest_edges(G_drive, pts.x.values, pts.y.values, return_dist=True)
        dist_d = np.asarray(dist_d, dtype=float)
        weak = pts[dist_d > SNAP_M]

        edges_d.plot(ax=ax, color="#bdbdbd", linewidth=0.5, alpha=0.7)
        gpd.GeoSeries([row.geometry], crs=CRS_PROJ).boundary.plot(ax=ax, color="#1565c0", linewidth=1.2, linestyle="--")
        gpd.GeoSeries(weak, crs=CRS_PROJ).plot(ax=ax, color="#d32f2f", markersize=14, zorder=6, label=f"Snap >100 m ({len(weak)})")
        ax.set_title(f"{area_key}: Ana Ağa >100 m Uzak Konutlar ({len(weak)})")
        ax.legend(loc="upper right")
        ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(MAP_DIR / "06_izole_konutlar.png", dpi=150)
    plt.close(fig)
    print("Harita kaydedildi: outputs/maps/06_izole_konutlar.png")
    return track_status


def run_s2_split() -> None:
    """(2) S2: 21 kenarlık yolun tamamı vs yalnızca son 5 adlı Buca-Kaynaklar Yolu."""
    G, _ = prep_graph("buca")
    bld = gpd.read_file(PROC_DIR / "buildings_buca.gpkg", layer="buildings")
    kay = bld[(bld["neighborhood"] == "Kaynaklar") & (bld["eligible_pop"])]
    pts = kay.geometry.representative_point()
    kay_nodes = ox.distance.nearest_nodes(G, pts.x.values, pts.y.values)

    p_df = pd.read_csv(TAB_DIR / "kaynaklar_cikis_yolu_kenarlar.csv")
    all_21 = list(zip(p_df["u"], p_df["v"]))
    named_5 = list(zip(p_df[p_df["ad"] == "Buca-Kaynaklar Yolu"]["u"], p_df[p_df["ad"] == "Buca-Kaynaklar Yolu"]["v"]))

    G_rev = G.reverse(copy=False)
    base_d = nx.multi_source_dijkstra_path_length(G_rev, E3_SINKS, weight="travel_time_s")
    t_base = np.array([base_d.get(n, np.nan) for n in kay_nodes])

    print("\n=== (2) S2 TESTİ: 21 KENAR vs SON 5 ADLI KENAR ===")
    for label, edge_list in [("21 kenar (tamamı)", all_21), ("Son 5 adlı kenar (Buca-Kaynaklar Yolu)", named_5)]:
        G_s2 = G.copy()
        tot_len = 0.0
        for u, v in edge_list:
            if G_s2.has_edge(u, v):
                tot_len += float(next(iter(G_s2[u][v].values())).get("length", 0.0))
                G_s2.remove_edges_from([(u, v, k) for k in list(G_s2[u][v].keys())])
            if G_s2.has_edge(v, u):
                G_s2.remove_edges_from([(v, u, k) for k in list(G_s2[v][u].keys())])
        s2_d = nx.multi_source_dijkstra_path_length(G_s2.reverse(copy=False), E3_SINKS, weight="travel_time_s")
        t_s2 = np.array([s2_d.get(n, np.nan) for n in kay_nodes])
        print(
            f"  {label} ({tot_len:.0f} m): erişemeyen={int(np.isnan(t_s2).sum())}, "
            f"süresi artan={int(((~np.isnan(t_s2)) & (t_s2 > t_base + 1.0)).sum())}, "
            f"medyan={np.nanmedian(t_base)/60:.2f} -> {np.nanmedian(t_s2)/60:.2f} dk"
        )


def run_mahalle_and_kopru_tables() -> None:
    """(3, 4, 6, 7) Mahalle bazlı tüm çıkış tanımları (Yakaköy E2a dahil) ve köprü etiketleri."""
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")
    wui_gdf = gpd.read_file(study_gpkg, layer="wui_aday_bandi")

    mah_rows = []
    for _, row in calisma_gdf.iterrows():
        area_key = row["study_area"]
        G, imp_pct = prep_graph(area_key)
        nodes_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="nodes")
        edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="edges")
        bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
        konut = bld[bld["eligible_pop"]].copy()
        pts = konut.geometry.representative_point()
        konut["snap_node"] = ox.distance.nearest_nodes(G, pts.x.values, pts.y.values)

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

        G_rev = G.reverse(copy=False)
        for sname, snodes in sinks_map.items():
            if not snodes:
                continue
            dists = nx.multi_source_dijkstra_path_length(G_rev, snodes, weight="travel_time_s")
            for nb in konut["neighborhood"].dropna().unique():
                sub = konut[konut["neighborhood"] == nb]
                t_min = np.array([dists.get(n, np.nan) for n in sub["snap_node"]]) / 60.0
                wA = sub["pop_eq_bina"].values
                mah_rows.append({
                    "study_area": area_key,
                    "mahalle": nb,
                    "cikis_tanimi": sname,
                    "sink_sayisi": len(snodes),
                    f"varsayilan_hizla_yol_suresi_medyan_dk (imputed %{imp_pct})": round(weighted_q(t_min, wA, 0.50), 2),
                    "p95_dk": round(weighted_q(t_min, wA, 0.95), 2),
                    "maks_dk": round(float(np.nanmax(t_min)), 2),
                })

    m_df = pd.DataFrame(mah_rows)
    m_df.to_csv(TAB_DIR / "asama3_mahalle_bazli_ozet.csv", index=False, encoding="utf-8-sig")
    print("\n=== (3-4) MAHALLE BAZLI ÇIKIŞ SÜRELERİ ===")
    print(m_df.to_string(index=False))

    # (6) kopru_en_kotu_10.csv etiketleme (cikmaz vs gecis_kenari)
    k_csv = TAB_DIR / "kopru_en_kotu_10.csv"
    if k_csv.exists():
        k_df = pd.read_csv(k_csv)
        labels = []
        for _, kr in k_df.iterrows():
            G_u = nx.Graph(ox.load_graphml(PROC_DIR / f"roads_{kr['study_area']}.graphml").to_undirected())
            du = G_u.degree(int(kr["u"])) if int(kr["u"]) in G_u else 0
            dv = G_u.degree(int(kr["v"])) if int(kr["v"]) in G_u else 0
            labels.append("cikmaz (derece 1)" if (du == 1 or dv == 1) else "gecis_kenari")
        k_df["kenar_turu"] = labels
        k_df.to_csv(k_csv, index=False, encoding="utf-8-sig")
        print("\n=== (6) KÖPRÜ EN KÖTÜ 10 ETİKETLENDİ ===")
        print(k_df[["study_area", "ad", "highway", "kenar_turu", "erisim_kaybeden_konut", "erisim_kaybeden_nufus_A"]].to_string(index=False))


if __name__ == "__main__":
    try_overpass_mirror_and_maps()
    run_s2_split()
    run_mahalle_and_kopru_tables()
