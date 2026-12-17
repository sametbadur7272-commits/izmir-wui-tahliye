"""Task 1 & 2: Yakaköy şekil tanısı (waf, slope=0/U=0, wind_dir ±20°) + 4.7/4.8 ROS stres (k=1,2,3)."""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.mtt import _build_directed_edges, compute_elliptical_spread
from src.rothermel import FUEL_MODELS, FT_TO_M
from src.waf import u10_to_midflame

TAB_DIR = ROOT / "outputs" / "tables"
VAL_DIR = ROOT / "data" / "processed" / "validation_2025"

_spec22 = importlib.util.spec_from_file_location("m22", ROOT / "scripts" / "22_mtt_kosu.py")
m22 = importlib.util.module_from_spec(_spec22)
assert _spec22.loader is not None
_spec22.loader.exec_module(m22)

_spec26 = importlib.util.spec_from_file_location("m26", ROOT / "scripts" / "26_waset_wrset_hane.py")
m26 = importlib.util.module_from_spec(_spec26)
assert _spec26.loader is not None
_spec26.loader.exec_module(m26)

_spec27 = importlib.util.spec_from_file_location("m27", ROOT / "scripts" / "27_dinamik_yeniden_yonlendirme.py")
m27 = importlib.util.module_from_spec(_spec27)
assert _spec27.loader is not None
_spec27.loader.exec_module(m27)

_spec32 = importlib.util.spec_from_file_location("m32", ROOT / "scripts" / "32_yakakoy_tani_ve_carpan_k.py")
m32 = importlib.util.module_from_spec(_spec32)
assert _spec32.loader is not None
_spec32.loader.exec_module(m32)


def build_custom_graph(
    ctx: dict,
    fset: str,
    mr: pd.Series,
    u10_kmh: float,
    wind_from_deg: float,
    forest_waf: float,
    use_slope: bool = True,
) -> csr_matrix:
    fuel_arr = ctx["fuels"][fset]
    slope_arr = ctx["slope"]
    aspect_arr = ctx["aspect"]
    valid_dem = ctx["valid_dem"]
    rows, cols = ctx["shape"]

    ros_head = np.zeros((rows, cols), dtype=np.float64)
    theta_head = np.zeros((rows, cols), dtype=np.float64)
    ecc = np.zeros((rows, cols), dtype=np.float64)

    m1 = float(mr["mc1_pct"]) / 100.0
    m10 = float(mr["mc10_pct"]) / 100.0
    m100 = float(mr["mc100_pct"]) / 100.0
    mh = float(mr["m_herb_pct"]) / 100.0
    mw = float(mr["m_wood_pct"]) / 100.0

    for code, mname in m22.CODE_TO_MODEL.items():
        mask = (fuel_arr == code) & valid_dem
        if not np.any(mask):
            continue
        fm = FUEL_MODELS[mname]
        if mname in m22.SHELTERED_MODELS:
            midflame_kmh = (u10_kmh / 1.15) * forest_waf
        else:
            midflame_kmh = u10_to_midflame(u10_kmh, fm.depth_ft).midflame_wind_kmh

        if use_slope:
            sl_deg = np.clip(np.round(slope_arr[mask]), 0, 75).astype(np.int32)
            as_deg = (np.round(aspect_arr[mask] / 5.0).astype(np.int32) * 5) % 360
        else:
            sl_deg = np.zeros(int(np.sum(mask)), dtype=np.int32)
            as_deg = np.zeros(int(np.sum(mask)), dtype=np.int32)

        pairs, inv = np.unique(np.stack([sl_deg, as_deg], axis=1), axis=0, return_inverse=True)
        rh_lut = np.empty(len(pairs), dtype=np.float64)
        th_lut = np.empty(len(pairs), dtype=np.float64)
        ec_lut = np.empty(len(pairs), dtype=np.float64)
        for i, (sd, ad) in enumerate(pairs):
            ep = compute_elliptical_spread(
                fm, m1, m10, m100, m_herb=mh, m_wood=mw,
                midflame_wind_kmh=midflame_kmh, wind_from_deg=wind_from_deg,
                slope_tan=math.tan(math.radians(float(sd))), aspect_downslope_deg=float(ad),
                apply_wind_limit=False,
            )
            rh_lut[i] = ep.ros_head_mmin
            th_lut[i] = ep.theta_head_rad
            ec_lut[i] = ep.eccentricity
        ros_head[mask] = rh_lut[inv]
        theta_head[mask] = th_lut[inv]
        ecc[mask] = ec_lut[inv]

    s_i, d_i, w_i = _build_directed_edges(ros_head, theta_head, ecc, 20.0, 32)
    return csr_matrix((w_i, (s_i, d_i)), shape=(rows * cols, rows * cols))


def run_task1_shape_experiments() -> None:
    ctx = m22.prepare_area_context("bornova_yakakoy")
    tr, (rows, cols) = ctx["transform"], ctx["shape"]
    bmask = ctx["burn_by_set"]["dusuk"]
    eff_gdf = gpd.read_file(VAL_DIR / "effis_yakakoy_2025.geojson")
    eff_union = eff_gdf.geometry.union_all()
    eff_mask = ~geometry_mask([eff_union], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
    eff_burn = eff_mask & bmask
    eff_cx, eff_cy, eff_ang, eff_lw = m32._shape_metrics(eff_burn, tr)
    target_px = int(round((float(eff_union.area) / 1e4) / 0.04))

    pts_df = pd.read_csv(VAL_DIR / "yakakoy_2025_aday_noktalar.csv")
    era_df = pd.read_csv(VAL_DIR / "era5_yakakoy_20250627.csv")
    win = era_df.iloc[9:18]
    spd_mean_kmh = float(win["u10_kmh"].mean())
    dir_mean_deg = (math.degrees(math.atan2(-float(win["u10"].mean()), -float(win["v10"].mean())))) % 360.0

    v3 = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_v3.csv")
    yk_moist = v3[(v3["mahalle"] == "Yakaköy") & (v3["period"] == "Gunduz")][
        ["moisture_level", "mc1_pct", "mc10_pct", "mc100_pct", "m_herb_pct", "m_wood_pct"]
    ].drop_duplicates().set_index("moisture_level")

    exps = [
        ("1a_waf_0.15", spd_mean_kmh, dir_mean_deg, 0.15, True),
        ("1a_waf_0.30", spd_mean_kmh, dir_mean_deg, 0.30, True),
        ("1a_waf_0.50", spd_mean_kmh, dir_mean_deg, 0.50, True),
        ("1a_waf_1.00", spd_mean_kmh, dir_mean_deg, 1.00, True),
        ("1b_egim_kapali_ruzgar_acik", spd_mean_kmh, dir_mean_deg, 0.15, False),
        ("1b_ruzgar_kapali_egim_acik", 0.0, dir_mean_deg, 0.15, True),
        ("1c_yon_eksi20_0.3deg", spd_mean_kmh, (dir_mean_deg - 20.0) % 360.0, 0.15, True),
        ("1c_yon_arti20_40.3deg", spd_mean_kmh, (dir_mean_deg + 20.0) % 360.0, 0.15, True),
        ("Ref_Dairesel_U0_S0", 0.0, 0.0, 0.15, False),
    ]

    rows_out = []
    for fset, mlvl in [("yuksek", "kuru"), ("dusuk", "tipik")]:
        mr = yk_moist.loc[mlvl]
        for ename, u10, wdir, waf, uslp in exps:
            if ename == "Ref_Dairesel_U0_S0" and (fset, mlvl) != ("dusuk", "tipik"):
                continue
            csr_g = build_custom_graph(ctx, fset, mr, u10, wdir, waf, use_slope=uslp)
            for pr in pts_df.itertuples(index=False):
                t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[int(pr.row) * cols + int(pr.col)], min_only=True).reshape((rows, cols))
                fin_t = np.sort(t_arr[np.isfinite(t_arr)])
                t_match = float(fin_t[target_px - 1])
                mod_m = np.isfinite(t_arr) & (t_arr <= t_match)
                iou, _, _, _ = m32._iou_metrics(mod_m, eff_burn)
                mcx, mcy, mang, mlw = m32._shape_metrics(mod_m, tr)
                rows_out.append({
                    "kosul": f"{fset}_{mlvl}", "deney": ename, "point_id": pr.point_id,
                    "T_match_dk": t_match, "IoU_match": iou,
                    "ana_eksen_deg": mang, "L_W": mlw,
                    "merkez_fark_m": math.hypot(mcx - eff_cx, mcy - eff_cy),
                })

    df1 = pd.DataFrame(rows_out)
    df1.to_csv(TAB_DIR / "yakakoy_2025_sekil_deneyleri_m.csv", index=False)
    print(f"=== TASK 1) ŞEKİL DENEYLERİ (EFFIS: ana_eksen={eff_ang:.1f}°, L/W={eff_lw:.2f}, 5 NOKTA MEDYAN) ===")
    summ = df1.groupby(["kosul", "deney"], sort=False)[["T_match_dk", "IoU_match", "ana_eksen_deg", "L_W", "merkez_fark_m"]].median().round(3)
    print(summ.to_string())


def run_task2_stress_47_48() -> None:
    t0_list = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
    area_data = {}
    for area in ["bornova_yakakoy", "buca"]:
        G, all_sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        hdf, snap_paths = m26.build_area_household_routes(area)
        mah_groups = {}
        for mah, mdf in hdf.groupby("mahalle"):
            agg = mdf.groupby("snap_node", as_index=False).agg(
                n_hane=("t_seyahat_dk", "count"),
                t_base=("t_seyahat_dk", "first"),
                pop=("pop_area_bina", "sum"),
            )
            mah_groups[str(mah)] = {"agg": agg, "tot_pop": float(agg["pop"].sum())}
        area_data[area] = {"D": D, "D_rev": D_rev, "sinks": all_sinks, "snap_paths": snap_paths, "mah_groups": mah_groups}

    dijkstra_cache: dict[tuple[str, frozenset], tuple[dict, dict]] = {}
    stress_rows = []
    bridge_rows = []

    for set_name, oz_fn, rt_fn in [
        ("S5E_f", "mtt_ozet_f.csv", "mtt_rota_varis_f.csv"),
        ("S1B_i", "mtt_ozet_i.csv", "mtt_rota_varis_i.csv"),
    ]:
        oz = pd.read_csv(TAB_DIR / oz_fn)
        rt = pd.read_csv(TAB_DIR / rt_fn, usecols=["run_id", "area", "u", "v", "varis_30m_dk"])
        rt_groups = {str(rid): g for rid, g in rt.groupby("run_id", sort=False)}

        # Yıldızlar köprü kenarı (12846448821-8082160342) kapanış süreleri
        br_sub = rt[((rt["u"] == 12846448821) & (rt["v"] == 8082160342)) | ((rt["u"] == 8082160342) & (rt["v"] == 12846448821))]
        br_fin = br_sub["varis_30m_dk"].dropna()
        for k in [1, 2, 3]:
            scaled_br = br_fin / float(k)
            bridge_rows.append({
                "set": set_name, "carpan_k": k, "n_kesilen_kosu": len(scaled_br),
                "kopru_kapanis_min_dk": round(float(scaled_br.min()), 2) if len(scaled_br) else np.nan,
                "kopru_kapanis_medyan_dk": round(float(scaled_br.median()), 2) if len(scaled_br) else np.nan,
            })

        for row in oz.itertuples(index=False):
            rid, area, mah = str(row.run_id), str(row.area), str(row.mahalle)
            ad = area_data[area]
            D, D_rev, sinks = ad["D"], ad["D_rev"], ad["sinks"]
            mg = ad["mah_groups"][mah]
            agg = mg["agg"]
            rg = rt_groups[rid]

            base_vmap: dict[tuple[int, int], float] = {}
            for rr in rg.itertuples(index=False):
                if pd.notna(rr.varis_30m_dk):
                    vt = float(rr.varis_30m_dk)
                    u, v = int(rr.u), int(rr.v)
                    base_vmap[(u, v)] = min(base_vmap.get((u, v), 1e18), vt)
                    if D.has_edge(v, u):
                        base_vmap[(v, u)] = min(base_vmap.get((v, u), 1e18), vt)

            for k in [1, 2, 3]:
                vmap_k = {uv: vt / float(k) for uv, vt in base_vmap.items()}
                for t0 in t0_list:
                    closed = frozenset(uv for uv, vt in vmap_k.items() if vt <= t0 and D.has_edge(uv[0], uv[1]))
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
                        if len(dijkstra_cache) > 400:
                            dijkstra_cache.clear()
                        dijkstra_cache[ckey] = (dists, paths)
                    dists, paths = dijkstra_cache[ckey]

                    n_fail = 0
                    pop_fail = 0.0
                    for sr in agg.itertuples(index=False):
                        sn = int(sr.snap_node)
                        if sn not in dists:
                            n_fail += int(sr.n_hane)
                            pop_fail += float(sr.pop)
                        else:
                            p = paths[sn]
                            t_cum = t0
                            cut = False
                            for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                                t_cum += float(D[a][b]["travel_time_s"]) / 60.0
                                vt = vmap_k.get((a, b))
                                if vt is not None and vt <= t_cum:
                                    cut = True
                                    break
                            if cut:
                                n_fail += int(sr.n_hane)
                                pop_fail += float(sr.pop)

                    stress_rows.append({
                        "set": set_name, "carpan_k": k, "t0_min": int(t0),
                        "dyn_hane": n_fail,
                        "dyn_nufus_pct": 100.0 * pop_fail / mg["tot_pop"],
                    })

    st_df = pd.DataFrame(stress_rows)
    st_summ = st_df.groupby(["set", "carpan_k", "t0_min"], as_index=False).agg(
        saglanmayan_hane_kosul=("dyn_hane", "sum"),
        nufus_pct_medyan=("dyn_nufus_pct", "median"),
        nufus_pct_p90=("dyn_nufus_pct", lambda s: float(np.percentile(s, 90))),
        nufus_pct_maks=("dyn_nufus_pct", "max"),
    ).round(2)
    st_summ.to_csv(TAB_DIR / "waset_wrset_ros_stres_m.csv", index=False)
    pd.DataFrame(bridge_rows).to_csv(TAB_DIR / "yildizlar_kopru_stres_m.csv", index=False)

    print("\n=== TASK 2) 4.8 ROS STRES TESTİ (k=1,2,3; t0=45 dk & t0=90 dk ÖZETİ) ===")
    print(st_summ[st_summ["t0_min"].isin([30, 45, 60, 90])].to_string(index=False))
    print("\n=== YILDIZLAR KÖPRÜ KENARI (12846448821-8082160342) KAPANIŞ SÜRELERİ ===")
    print(pd.DataFrame(bridge_rows).to_string(index=False))


def main() -> None:
    t0 = time.perf_counter()
    run_task1_shape_experiments()
    run_task2_stress_47_48()
    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t0:.2f} sn")


if __name__ == "__main__":
    main()
