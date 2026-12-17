"""Aşama 4.8: Dinamik yeniden yönlendirme, tek-yol karşılaştırması, Kaynaklar yolu tekil kapanması,
çepere bağımlı / <60 m² duyarlılığı ve S1 çekirdeğe bağlı ateşleme önerisi (YENİ MTT KOŞUSU YOK).
"""

from __future__ import annotations

import importlib.util
import math
import time
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import yaml
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
PROC_DIR = ROOT / "data" / "processed"
MTT_DIR = PROC_DIR / "mtt"
TAB_DIR = ROOT / "outputs" / "tables"

_spec_v2 = importlib.util.spec_from_file_location(
    "mtt_v2_mod", ROOT / "scripts" / "21_mtt_izgara_ve_atesleme_v2.py"
)
v2 = importlib.util.module_from_spec(_spec_v2)
assert _spec_v2.loader is not None
_spec_v2.loader.exec_module(v2)

_spec_22 = importlib.util.spec_from_file_location(
    "m22_mod", ROOT / "scripts" / "22_mtt_kosu.py"
)
m22 = importlib.util.module_from_spec(_spec_22)
assert _spec_22.loader is not None
_spec_22.loader.exec_module(m22)

_spec_26 = importlib.util.spec_from_file_location(
    "m26_mod", ROOT / "scripts" / "26_waset_wrset_hane.py"
)
m26 = importlib.util.module_from_spec(_spec_26)
assert _spec_26.loader is not None
_spec_26.loader.exec_module(m26)


def _prepare_graph_and_sinks(area_key: str) -> tuple[nx.MultiDiGraph, set[int]]:
    G = ox.load_graphml(PROC_DIR / f"roads_{area_key}.graphml")
    for _, _, _, data in G.edges(keys=True, data=True):
        hw = v2._clean_hw(data.get("highway", "unclassified"))
        sp = data.get("maxspeed")
        try:
            sp_val = float(str(sp).split()[0]) if sp else None
        except ValueError:
            sp_val = None
        if sp_val is None or sp_val <= 0:
            sp_val = float(v2.DEFAULT_SPEED.get(hw, 30.0))
        data["travel_time_s"] = float(data.get("length", 0.0)) / (sp_val / 3.6)

    study_gpkg = PROC_DIR / "study_areas.gpkg"
    cal_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")
    wui_gdf = gpd.read_file(study_gpkg, layer="wui_aday_bandi")
    nodes_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="nodes")
    edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="edges")

    cal_poly = cal_gdf[cal_gdf["study_area"] == area_key].geometry.iloc[0]
    wui_500 = wui_gdf[wui_gdf["study_area"] == area_key].geometry.iloc[0].buffer(500.0)
    outside_nodes = set(nodes_gdf[~nodes_gdf.within(wui_500)]["osmid"])
    cross_edges = edges_gdf[edges_gdf.intersects(wui_500.boundary)]
    e2b = (set(cross_edges["u"]).union(set(cross_edges["v"]))) & outside_nodes

    all_sinks = set(e2b)
    if area_key == "buca":
        b_edges = edges_gdf[edges_gdf.intersects(cal_poly.boundary) & edges_gdf["highway"].apply(lambda x: v2._clean_hw(x) in v2.ARTERIAL_HW)]
        e1 = set(b_edges["u"]).union(set(b_edges["v"]))
        c_art = cross_edges[cross_edges["highway"].apply(lambda x: v2._clean_hw(x) in v2.ARTERIAL_HW)]
        e2a = (set(c_art["u"]).union(set(c_art["v"]))) & outside_nodes
        all_sinks |= e1 | e2a | v2.E3_SINKS
    return G, all_sinks


def _build_simple_digraph(G: nx.MultiDiGraph) -> nx.DiGraph:
    """En hızlı seyahat süreli yönlü basit graf (nx.DiGraph) oluşturur."""
    D = nx.DiGraph()
    for u, v, data in G.edges(data=True):
        ui, vi = int(u), int(v)
        tt = float(data["travel_time_s"])
        if D.has_edge(ui, vi):
            if tt < D[ui][vi]["travel_time_s"]:
                D[ui][vi]["travel_time_s"] = tt
        else:
            D.add_edge(ui, vi, travel_time_s=tt)
    return D


def part1_and_2_dynamic_rerouting() -> tuple[pd.DataFrame, pd.DataFrame]:
    """1 & 2) Zamana bağlı yol ağı (t_0 anında varis<=t_0 kapalı + seyahat boyunca kapanma kontrolü)."""
    t_uyari_list = [float(x) for x in CFG["evacuation"]["t_uyari_min"]]
    t_prep_list = [float(x) for x in CFG["evacuation"]["t_prep_min"]]
    t0_unique = sorted({tu + tp for tu in t_uyari_list for tp in t_prep_list})

    ozet = pd.read_csv(TAB_DIR / "mtt_ozet_e.csv")
    ozet = ozet[ozet["sensitivity_case"] == "ana"].copy()
    rota = pd.read_csv(TAB_DIR / "mtt_rota_varis_e.csv", usecols=["run_id", "area", "u", "v", "varis_30m_dk"])
    kosu_g = pd.read_csv(TAB_DIR / "waset_wrset_kosu_ozet_g.csv")
    kosu_g = kosu_g[kosu_g["veri_seti"] == "ana_matris_e"].copy()

    area_data = {}
    for area in ["bornova_yakakoy", "buca"]:
        G, all_sinks = _prepare_graph_and_sinks(area)
        D = _build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        hdf, _ = m26.build_area_household_routes(area)

        # Çepere bağımlı ve <60m duyarlılık bayrakları için binaları yükle
        nbs = CFG["study_areas"][area]["neighborhoods"]
        bld = gpd.read_file(PROC_DIR / f"buildings_{area}.gpkg", layer="buildings")
        konut = bld[bld["eligible_pop"] & bld["neighborhood"].isin(nbs)].copy().reset_index(drop=True)
        wui_gdf = gpd.read_file(PROC_DIR / "study_areas.gpkg", layer="wui_aday_bandi")
        wui_500 = wui_gdf[wui_gdf["study_area"] == area].geometry.iloc[0].buffer(500.0)
        hdf["in_wui500"] = konut.geometry.representative_point().within(wui_500).values
        hdf["ge60_or_typed"] = ~((konut["building_type"].astype(str) == "yes") & (konut["area_m2"] < 60.0)).values

        mah_groups = {}
        for mah, mdf in hdf.groupby("mahalle"):
            agg = mdf.groupby("snap_node", as_index=False).agg(
                n_hane=("t_seyahat_dk", "count"),
                t_base=("t_seyahat_dk", "first"),
                pop=("pop_area_bina", "sum"),
                n_hane_wui500=("in_wui500", "sum"),
                pop_wui500=("pop_area_bina", lambda s: float(s[mdf.loc[s.index, "in_wui500"]].sum())),
                n_hane_ge60=("ge60_or_typed", "sum"),
                pop_ge60=("pop_area_bina", lambda s: float(s[mdf.loc[s.index, "ge60_or_typed"]].sum())),
            )
            mah_groups[str(mah)] = {
                "agg": agg,
                "tot_hane": int(agg["n_hane"].sum()),
                "tot_pop": float(agg["pop"].sum()),
                "tot_hane_wui500": int(agg["n_hane_wui500"].sum()),
                "tot_pop_wui500": float(agg["pop_wui500"].sum()),
                "tot_hane_ge60": int(agg["n_hane_ge60"].sum()),
                "tot_pop_ge60": float(agg["pop_ge60"].sum()),
            }

        area_data[area] = {"D": D, "D_rev": D_rev, "sinks": all_sinks, "mah_groups": mah_groups}

    rota_groups = {str(rid): g for rid, g in rota.groupby("run_id", sort=False)}
    # Önbellek: (area, frozenset(closed_edges)) -> (dists_dict, paths_dict)
    dijkstra_cache: dict[tuple[str, frozenset], tuple[dict, dict]] = {}

    dyn_rows = []
    for row in ozet.itertuples(index=False):
        rid = str(row.run_id)
        area = str(row.area)
        mah = str(row.mahalle)
        core_ym = str(row.core_durum_30m) == "yanmaz_erisilemez"

        ad = area_data[area]
        D, D_rev, sinks = ad["D"], ad["D_rev"], ad["sinks"]
        mg = ad["mah_groups"][mah]
        agg = mg["agg"]

        rg = rota_groups[rid]
        varis_map: dict[tuple[int, int], float] = {}
        for rr in rg.itertuples(index=False):
            if pd.notna(rr.varis_30m_dk):
                vt = float(rr.varis_30m_dk)
                u, v = int(rr.u), int(rr.v)
                varis_map[(u, v)] = min(varis_map.get((u, v), 1e18), vt)
                if D.has_edge(v, u):
                    varis_map[(v, u)] = min(varis_map.get((v, u), 1e18), vt)

        for t0 in t0_unique:
            closed = frozenset(uv for uv, vt in varis_map.items() if vt <= t0 and D.has_edge(uv[0], uv[1]))
            ckey = (area, closed)
            if ckey not in dijkstra_cache:
                if not closed:
                    dists, paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
                else:
                    Dr_open = D_rev.copy()
                    for u, v in closed:
                        if Dr_open.has_edge(v, u):
                            Dr_open.remove_edge(v, u)
                    dists, paths = nx.multi_source_dijkstra(Dr_open, sinks, weight="travel_time_s")
                # Bellek sınırı için 300 girişte temizle
                if len(dijkstra_cache) > 300:
                    dijkstra_cache.clear()
                dijkstra_cache[ckey] = (dists, paths)
            dists, paths = dijkstra_cache[ckey]

            n_cikabildi = n_cikamadi = n_yolda_kesildi = 0
            pop_cikamadi = pop_yolda = 0.0
            n_fail_ge60 = 0
            n_fail_wui500 = 0
            ek_gecikmeler = []
            ek_w_list = []

            for sr in agg.itertuples(index=False):
                sn = int(sr.snap_node)
                if sn not in dists:
                    n_cikamadi += int(sr.n_hane)
                    pop_cikamadi += float(sr.pop)
                    n_fail_ge60 += int(sr.n_hane_ge60)
                    n_fail_wui500 += int(sr.n_hane_wui500)
                else:
                    p = paths[sn]
                    t_alt_dk = float(dists[sn]) / 60.0
                    # Seyahat boyunca ilerleyen kapanma kontrolü
                    t_cum = t0
                    cut_on_way = False
                    # p: sink -> ... -> sn, yani hane yönü ters (p[-1] -> p[-2] -> ... -> p[0])
                    for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                        t_cum += float(D[a][b]["travel_time_s"]) / 60.0
                        vt = varis_map.get((a, b))
                        if vt is not None and vt <= t_cum:
                            cut_on_way = True
                            break
                    if cut_on_way:
                        n_yolda_kesildi += int(sr.n_hane)
                        pop_yolda += float(sr.pop)
                        n_fail_ge60 += int(sr.n_hane_ge60)
                        n_fail_wui500 += int(sr.n_hane_wui500)
                    else:
                        n_cikabildi += int(sr.n_hane)
                        ek = max(0.0, t_alt_dk - float(sr.t_base))
                        if ek > 1e-6:
                            ek_gecikmeler.append(ek)
                            ek_w_list.append(int(sr.n_hane))

            n_fail_tot = n_cikamadi + n_yolda_kesildi
            pop_fail_tot = pop_cikamadi + pop_yolda
            # Ağırlıklı ek gecikme (yalnız ek_gecikme > 0 olan çıkabilen haneler)
            if ek_gecikmeler:
                rep_ek = np.repeat(ek_gecikmeler, ek_w_list)
                ek_med = float(np.median(rep_ek))
                ek_p90 = float(np.percentile(rep_ek, 90))
            else:
                ek_med = np.nan
                ek_p90 = np.nan

            dyn_rows.append({
                "run_id": rid, "mahalle": mah, "point_id": str(row.point_id),
                "t0_min": t0, "cekirdek_yanmaz_sinif": core_ym,
                "toplam_hane": mg["tot_hane"], "toplam_nufus": mg["tot_pop"],
                "cikabildi_hane": n_cikabildi, "cikamadi_hane": n_cikamadi,
                "yolda_kesildi_hane": n_yolda_kesildi,
                "dyn_saglanmayan_hane": n_fail_tot,
                "dyn_cikamayan_nufus_pct": 100.0 * pop_fail_tot / mg["tot_pop"] if mg["tot_pop"] > 0 else 0.0,
                "dyn_fail_ge60": n_fail_ge60,
                "dyn_fail_wui500": n_fail_wui500,
                "ek_gecikme_medyan_dk": ek_med,
                "ek_gecikme_p90_dk": ek_p90,
            })

    dyn_df = pd.DataFrame(dyn_rows)

    # 12 (t_uyari, t_prep) kombinasyonu için tek-yol vs yeniden yönlendirme özeti
    cmp_rows = []
    for tu in t_uyari_list:
        for tp in t_prep_list:
            t0 = tu + tp
            k_sub = kosu_g[(kosu_g["t_uyari_min"] == tu) & (kosu_g["t_prep_min"] == tp) & (~kosu_g["cekirdek_yanmaz_sinif"])]
            d_sub = dyn_df[(dyn_df["t0_min"] == t0) & (~dyn_df["cekirdek_yanmaz_sinif"])]
            ek_fin = d_sub["ek_gecikme_medyan_dk"].dropna()
            ek_p90_fin = d_sub["ek_gecikme_p90_dk"].dropna()
            cmp_rows.append({
                "t_uyari_min": int(tu), "t_prep_min": int(tp), "t0_min": int(t0),
                "tekyol_hane_kosul": int(k_sub["saglanmayan_hane"].sum()),
                "tekyol_ort_nufus_pct": round(float(k_sub["saglanmayan_nufus_oran_pct"].mean()), 2),
                "dyn_hane_kosul": int(d_sub["dyn_saglanmayan_hane"].sum()),
                "dyn_cikamadi_hane_kosul": int(d_sub["cikamadi_hane"].sum()),
                "dyn_yolda_kesildi_hane_kosul": int(d_sub["yolda_kesildi_hane"].sum()),
                "dyn_ort_nufus_pct": round(float(d_sub["dyn_cikamayan_nufus_pct"].mean()), 2),
                "dyn_ge60_hane_kosul": int(d_sub["dyn_fail_ge60"].sum()),
                "dyn_wui500_hane_kosul": int(d_sub["dyn_fail_wui500"].sum()),
                "ek_gecikme_medyan_dk": round(float(ek_fin.median()), 2) if len(ek_fin) else 0.0,
                "ek_gecikme_p90_dk": round(float(ek_p90_fin.median()), 2) if len(ek_p90_fin) else 0.0,
            })

    return pd.DataFrame(cmp_rows), dyn_df


def part3_kaynaklar_segment_closure() -> None:
    """3) Kaynaklar yolu segmenti (7253338402-2199952790) kapalıyken alternatif yol analizi vs Aşama 3 S2."""
    G, all_sinks = _prepare_graph_and_sinks("buca")
    D = _build_simple_digraph(G)
    D_rev = D.reverse(copy=False)
    hdf, snap_paths = m26.build_area_household_routes("buca")

    u_t, v_t = 7253338402, 2199952790
    dep_sns = {sn for sn, edges in snap_paths.items() if (u_t, v_t) in edges or (v_t, u_t) in edges}
    dep_hdf = hdf[hdf["snap_node"].isin(dep_sns)].copy()

    D_closed = D_rev.copy()
    for a, b in [(v_t, u_t), (u_t, v_t)]:
        if D_closed.has_edge(a, b):
            D_closed.remove_edge(a, b)
    dists_alt = nx.multi_source_dijkstra_path_length(D_closed, all_sinks, weight="travel_time_s")

    alt_ek = []
    n_alt = n_no_alt = 0
    pop_alt = pop_no_alt = 0.0
    for sr in dep_hdf.itertuples(index=False):
        sn = int(sr.snap_node)
        if sn in dists_alt:
            n_alt += 1
            pop_alt += float(sr.pop_area_bina)
            alt_ek.append(float(dists_alt[sn]) / 60.0 - float(sr.t_seyahat_dk))
        else:
            n_no_alt += 1
            pop_no_alt += float(sr.pop_area_bina)

    print("\n=== 3) KAYNAKLAR YOLU SEGMENTİ (7253338402-2199952790) TEKİL KAPANMA ===")
    print(f"  Bağımlı hane: {len(dep_hdf)} (nüfus: {dep_hdf['pop_area_bina'].sum():.1f})")
    print(f"  Alternatif yol VAR: {n_alt} hane ({pop_alt:.1f} kişi) | Alternatif YOK: {n_no_alt} hane ({pop_no_alt:.1f} kişi)")
    if alt_ek:
        print(f"  Alternatif ek süre (dk): medyan={np.median(alt_ek):.2f}, P90={np.percentile(alt_ek, 90):.2f}, maks={np.max(alt_ek):.2f}")

    # Aşama 3 S2 (E3_SINKS üzerinde 21 kenarlı Kaynaklar Yolu kapanması) ile karşılaştırma
    kay_edges = pd.read_csv(TAB_DIR / "kaynaklar_cikis_yolu_kenarlar.csv")
    D_s2 = D_rev.copy()
    for kr in kay_edges.itertuples(index=False):
        for a, b in [(int(kr.v), int(kr.u)), (int(kr.u), int(kr.v))]:
            if D_s2.has_edge(a, b):
                D_s2.remove_edge(a, b)
    kay_h = hdf[hdf["mahalle"] == "Kaynaklar"]
    d_base_e3 = nx.multi_source_dijkstra_path_length(D_rev, v2.E3_SINKS, weight="travel_time_s")
    d_s2_e3 = nx.multi_source_dijkstra_path_length(D_s2, v2.E3_SINKS, weight="travel_time_s")
    s2_no = sum(1 for sn in kay_h["snap_node"] if int(sn) not in d_s2_e3)
    s2_ek = [
        (d_s2_e3[int(sn)] - d_base_e3[int(sn)]) / 60.0
        for sn in kay_h["snap_node"]
        if int(sn) in d_s2_e3 and int(sn) in d_base_e3 and d_s2_e3[int(sn)] > d_base_e3[int(sn)] + 1.0
    ]
    print(f"  [Karşılaştırma Aşama 3 S2 — 21 kenarlı yol kapanması, E3_SINKS, {len(kay_h)} Kaynaklar konutu]:")
    print(f"  Erişemeyen={s2_no}, süresi artan={len(s2_ek)}, ek süre medyan={np.median(s2_ek):.2f} dk, maks={np.max(s2_ek):.2f} dk")


def part4_population_bases() -> pd.DataFrame:
    """4) Nüfus tabanı (mahalle toplamı vs WUI+500m) ve <60 m² building=yes duyarlılığı."""
    rows = []
    for area in ["bornova_yakakoy", "buca"]:
        nbs = CFG["study_areas"][area]["neighborhoods"]
        bld = gpd.read_file(PROC_DIR / f"buildings_{area}.gpkg", layer="buildings")
        konut = bld[bld["eligible_pop"] & bld["neighborhood"].isin(nbs)].copy()
        wui_gdf = gpd.read_file(PROC_DIR / "study_areas.gpkg", layer="wui_aday_bandi")
        wui_500 = wui_gdf[wui_gdf["study_area"] == area].geometry.iloc[0].buffer(500.0)
        konut["in_wui500"] = konut.geometry.representative_point().within(wui_500)
        konut["lt60_yes"] = (konut["building_type"].astype(str) == "yes") & (konut["area_m2"] < 60.0)

        for mah, g in konut.groupby("neighborhood"):
            gw = g[g["in_wui500"]]
            gg = g[~g["lt60_yes"]]
            rows.append({
                "mahalle": mah,
                "toplam_hane": len(g),
                "toplam_nufus": round(float(g["pop_area_bina"].sum()), 1),
                "wui500_hane": len(gw),
                "wui500_hane_pct": round(100.0 * len(gw) / len(g), 1),
                "wui500_nufus": round(float(gw["pop_area_bina"].sum()), 1),
                "lt60_yes_cikarilan": int(g["lt60_yes"].sum()),
                "ge60_kalan_hane": len(gg),
                "ge60_kalan_nufus": round(float(gg["pop_area_bina"].sum()), 1),
            })
    df4 = pd.DataFrame(rows)
    df4.to_csv(TAB_DIR / "nufus_tabani_duyarlilik_h.csv", index=False)
    print("\n=== 4) NÜFUS TABANI VE <60 m² (building=yes) DUYARLILIĞI ===")
    print(df4.to_string(index=False))
    return df4


def part5_suggest_connected_s1() -> pd.DataFrame:
    """5) S1 için çekirdeğe 8-komşulu bağlı bileşen içinden yeni ateşleme noktası önerisi (KOŞMA)."""
    rng = np.random.default_rng(42)
    sugg_rows = []
    diag_rows = []
    pref_map = {"Yakaköy": "YK", "Zafer": "ZF", "Yıldızlar": "YL", "Kaynaklar": "KY"}

    for area in ["bornova_yakakoy", "buca"]:
        ctx = m22.prepare_area_context(area)
        arr_fd = ctx["fuels"]["dusuk"]
        arr_fy = ctx["fuels"]["yuksek"]
        tr = ctx["transform"]
        minx, miny, maxx, maxy = ctx["bounds"]

        forest_both = (arr_fd == 188) & (arr_fy == 165) & ctx["valid_dem"]
        # MTT 1-piksel çapraz duvar kuralıyla uyumlu 4-komşulu bağlı bileşen
        lbl4, _ = label(ctx["burn_by_set"]["dusuk"])

        fr, fc = np.where(forest_both)
        fx = tr.c + (fc + 0.5) * tr.a
        fy = tr.f + (fr + 0.5) * tr.e
        d_brd = np.minimum(np.minimum(fx - minx, maxx - fx), np.minimum(fy - miny, maxy - fy))
        edge_ok = d_brd >= 500.0
        fr, fc, fx, fy, d_brd = fr[edge_ok], fc[edge_ok], fx[edge_ok], fy[edge_ok], d_brd[edge_ok]

        for mah, cpoly in ctx["cores_by_mah"].items():
            cpix30 = ctx["core_pix"]["dusuk"][mah][30.0]
            core_comps = set(lbl4[cpix30[0], cpix30[1]]) - {0}
            conn_ok = np.isin(lbl4[fr, fc], list(core_comps))

            cx, cy = cpoly.centroid.x, cpoly.centroid.y
            pts = [None]
            import shapely
            d_core = shapely.distance(cpoly, shapely.points(fx, fy))
            az = (np.degrees(np.arctan2(fx - cx, fy - cy))) % 360.0
            north_ok = (az >= 315.0) | (az <= 45.0)
            band_ok = (d_core >= 300.0) & (d_core <= 1500.0)

            cand_idx = np.where(conn_ok & north_ok & band_ok)[0]
            perm = rng.permutation(cand_idx) if len(cand_idx) > 0 else cand_idx
            picked = []
            for idx in perm:
                px, py = float(fx[idx]), float(fy[idx])
                if all(math.hypot(px - sx, py - sy) >= 300.0 for _, sx, sy in picked):
                    picked.append((idx, px, py))
                if len(picked) == 3:
                    break
            diag_rows.append({"mahalle": mah, "bagli_kuzey_aday_piksel": len(cand_idx), "secilen_nokta": len(picked)})
            for k, (idx, px, py) in enumerate(picked, start=1):
                sugg_rows.append({
                    "point_id": f"{pref_map[mah]}_S1B_{k}",
                    "area": area, "mahalle": mah,
                    "x_5253": round(px, 2), "y_5253": round(py, 2),
                    "dist_core_m": round(float(d_core[idx]), 1),
                    "az_deg": round(float(az[idx]), 1),
                })

    sugg_df = pd.DataFrame(sugg_rows)
    sugg_df.to_csv(TAB_DIR / "atesleme_s1_bagli_oneri_h.csv", index=False)
    print("\n=== 5) S1 ÇEKİRDEĞE BAĞLI YENİ ATEŞLEME ÖNERİSİ (KOŞU YOK) ===")
    print(pd.DataFrame(diag_rows).to_string(index=False))
    print(sugg_df.to_string(index=False))
    return sugg_df


def main() -> None:
    t0 = time.perf_counter()
    cmp_df, dyn_df = part1_and_2_dynamic_rerouting()
    cmp_df.to_csv(TAB_DIR / "waset_wrset_yeniden_yonlendirme_ozet_h.csv", index=False)
    dyn_df.to_csv(TAB_DIR / "waset_wrset_yeniden_yonlendirme_kosu_h.csv", index=False)
    print("\n=== 1 & 2) TEK-YOL vs DİNAMİK YENİDEN YÖNLENDİRME (ana_matris_e, YANMAZ SINIF HARİÇ) ===")
    print(cmp_df.to_string(index=False))

    part3_kaynaklar_segment_closure()
    part4_population_bases()
    part5_suggest_connected_s1()
    print(f"\n4.8 TOPLAM SÜRE: {time.perf_counter() - t0:.2f} sn")


if __name__ == "__main__":
    main()
