"""4.10-2: 4.7/4.8 yeniden koşusu (_q soneki):
- S5E (mtt_kosu_matrisi_f.csv, 384 koşu) ve S1B (mtt_kosu_matrisi_i.csv, 192 koşu)
- t0 = 15, 30, 45, 60, 90 dk (yol seyahat süresi ölçeklenmez)
- (a) Baz model (waf=0.15): k = 1, 2, 3, 4, 6
- (b) waf = 1.00: k = 1, 1.5, 2
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TAB_DIR = ROOT / "outputs" / "tables"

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


def _eval_vmap_stress(
    set_name: str,
    waf_val: float,
    k_list: list[float],
    t0_list: list[float],
    run_vmaps: list[tuple[str, str, str, dict[tuple[int, int], float]]],
    area_data: dict,
    dijkstra_cache: dict,
) -> tuple[list[dict], list[dict]]:
    stress_rows = []
    bridge_by_k: dict[float, list[float]] = {k: [] for k in k_list}

    for rid, area, mah, base_vmap in run_vmaps:
        ad = area_data[area]
        D, D_rev, sinks = ad["D"], ad["D_rev"], ad["sinks"]
        mg = ad["mah_groups"][mah]
        agg = mg["agg"]

        # Yıldızlar köprü kenarı (12846448821-8082160342)
        br_t = base_vmap.get((12846448821, 8082160342), base_vmap.get((8082160342, 12846448821)))
        if br_t is not None and math.isfinite(br_t):
            for k in k_list:
                bridge_by_k[k].append(br_t / float(k))

        for k in k_list:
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
                    if len(dijkstra_cache) > 10000:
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
                    "set": set_name, "waf": waf_val, "carpan_k": k, "t0_min": int(t0),
                    "dyn_hane": n_fail, "dyn_nufus_pct": 100.0 * pop_fail / mg["tot_pop"],
                })

    br_rows = []
    for k, vals in bridge_by_k.items():
        br_rows.append({
            "set": set_name, "waf": waf_val, "carpan_k": k,
            "n_kesilen_kosu": len(vals),
            "kopru_kapanis_min_dk": round(float(np.min(vals)), 2) if vals else np.nan,
            "kopru_kapanis_medyan_dk": round(float(np.median(vals)), 2) if vals else np.nan,
        })
    return stress_rows, br_rows


def _compute_waf100_vmaps(
    mat_df: pd.DataFrame,
    ign_df: pd.DataFrame,
    ctxs: dict[str, dict],
    area_data: dict,
) -> list[tuple[str, str, str, dict[tuple[int, int], float]]]:
    """waf=1.00 için 30 m segment varış haritalarını bellekte (rastersiz) üretir."""
    ign_lookup = ign_df.set_index("point_id").to_dict(orient="index")
    sort_cols = [
        "area", "fuel_set", "u10_kmh", "wind_from_deg",
        "mc1_pct", "mc10_pct", "mc100_pct", "m_herb_pct", "m_wood_pct", "neighbors", "wind_limit", "run_id",
    ]
    sorted_df = mat_df.sort_values(sort_cols).reset_index(drop=True)
    g_cache: dict[tuple, object] = {}
    out_vmaps = []

    for rcfg in sorted_df.itertuples(index=False):
        area = str(rcfg.area)
        mah = str(rcfg.mahalle)
        pid = str(rcfg.point_id)
        fset = str(rcfg.fuel_set)
        ctx = ctxs[area]
        D = area_data[area]["D"]

        g_key = (
            area, fset, float(rcfg.u10_kmh), float(rcfg.wind_from_deg),
            float(rcfg.mc1_pct), float(rcfg.mc10_pct), float(rcfg.mc100_pct),
            float(rcfg.m_herb_pct), float(rcfg.m_wood_pct), int(rcfg.neighbors), str(rcfg.wind_limit),
        )
        if g_key not in g_cache:
            g_cache.clear()
            cfg_d = rcfg._asdict()
            cfg_d["forest_waf"] = 1.00
            csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, cfg_d)
            g_cache[g_key] = csr_g
        csr_g = g_cache[g_key]

        rows, cols = ctx["shape"]
        ign_node = int(ign_lookup[pid]["row"]) * cols + int(ign_lookup[pid]["col"])
        t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[ign_node], min_only=True).reshape((rows, cols))

        vmap: dict[tuple[int, int], float] = {}
        for u, v, _, _, _, _, in_grid, bufs in ctx["egress_pix"][fset]:
            if not in_grid:
                continue
            v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
            if math.isfinite(v30):
                ui, vi = int(u), int(v)
                vmap[(ui, vi)] = min(vmap.get((ui, vi), 1e18), v30)
                if D.has_edge(vi, ui):
                    vmap[(vi, ui)] = min(vmap.get((vi, ui), 1e18), v30)
        out_vmaps.append((str(rcfg.run_id), area, mah, vmap))
    return out_vmaps


def main() -> None:
    t0_start = time.perf_counter()
    t0_list = [15.0, 30.0, 45.0, 60.0, 90.0]

    area_data = {}
    for area in ["bornova_yakakoy", "buca"]:
        G, all_sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        hdf, _ = m26.build_area_household_routes(area)
        mah_groups = {}
        for mah, mdf in hdf.groupby("mahalle"):
            agg = mdf.groupby("snap_node", as_index=False).agg(
                n_hane=("t_seyahat_dk", "count"), t_base=("t_seyahat_dk", "first"), pop=("pop_area_bina", "sum"),
            )
            mah_groups[str(mah)] = {"agg": agg, "tot_pop": float(agg["pop"].sum())}
        area_data[area] = {"D": D, "D_rev": D_rev, "sinks": all_sinks, "mah_groups": mah_groups}

    ctxs = {
        "bornova_yakakoy": m22.prepare_area_context("bornova_yakakoy"),
        "buca": m22.prepare_area_context("buca"),
    }

    dijkstra_cache: dict = {}
    all_stress, all_bridge = [], []

    for set_name, oz_fn, rt_fn, mat_fn, ign_fn in [
        ("S5E_f", "mtt_ozet_f.csv", "mtt_rota_varis_f.csv", "mtt_kosu_matrisi_f.csv", "atesleme_s5_esit_f.csv"),
        ("S1B_i", "mtt_ozet_i.csv", "mtt_rota_varis_i.csv", "mtt_kosu_matrisi_i.csv", "atesleme_s1_bagli_i.csv"),
    ]:
        # (a) waf=0.15 mevcut CSV'lerden
        oz = pd.read_csv(TAB_DIR / oz_fn)
        rt = pd.read_csv(TAB_DIR / rt_fn, usecols=["run_id", "area", "u", "v", "varis_30m_dk"])
        rt_grp = {str(rid): g for rid, g in rt.groupby("run_id", sort=False)}
        vmaps_015 = []
        for row in oz.itertuples(index=False):
            rid, area, mah = str(row.run_id), str(row.area), str(row.mahalle)
            D = area_data[area]["D"]
            vm: dict[tuple[int, int], float] = {}
            for rr in rt_grp[rid].itertuples(index=False):
                if pd.notna(rr.varis_30m_dk):
                    vt = float(rr.varis_30m_dk)
                    u, v = int(rr.u), int(rr.v)
                    vm[(u, v)] = min(vm.get((u, v), 1e18), vt)
                    if D.has_edge(v, u):
                        vm[(v, u)] = min(vm.get((v, u), 1e18), vt)
            vmaps_015.append((rid, area, mah, vm))

        s_rows, b_rows = _eval_vmap_stress(set_name, 0.15, [1.0, 2.0, 3.0, 4.0, 6.0], t0_list, vmaps_015, area_data, dijkstra_cache)
        all_stress.extend(s_rows)
        all_bridge.extend(b_rows)
        print(f"  [{set_name} waf=0.15 tamam: {time.perf_counter()-t0_start:.1f}s]", flush=True)

        # (b) waf=1.00 bellekte yeniden koşu
        mat_df = pd.read_csv(TAB_DIR / mat_fn)
        ign_df = pd.read_csv(TAB_DIR / ign_fn)
        vmaps_100 = _compute_waf100_vmaps(mat_df, ign_df, ctxs, area_data)
        print(f"  [{set_name} waf=1.00 MTT tamam: {time.perf_counter()-t0_start:.1f}s]", flush=True)
        s_rows2, b_rows2 = _eval_vmap_stress(set_name, 1.00, [1.0, 1.5, 2.0], t0_list, vmaps_100, area_data, dijkstra_cache)
        all_stress.extend(s_rows2)
        all_bridge.extend(b_rows2)
        print(f"  [{set_name} waf=1.00 eval tamam: {time.perf_counter()-t0_start:.1f}s]", flush=True)

    st_df = pd.DataFrame(all_stress)
    st_summ = st_df.groupby(["set", "waf", "carpan_k", "t0_min"], as_index=False).agg(
        saglanmayan_hane_kosul=("dyn_hane", "sum"),
        nufus_pct_medyan=("dyn_nufus_pct", "median"),
        nufus_pct_p90=("dyn_nufus_pct", lambda s: float(np.percentile(s, 90))),
        nufus_pct_maks=("dyn_nufus_pct", "max"),
    ).round(2)
    st_summ.to_csv(TAB_DIR / "waset_wrset_ros_stres_q.csv", index=False)
    br_df = pd.DataFrame(all_bridge)
    br_df.to_csv(TAB_DIR / "yildizlar_kopru_stres_q.csv", index=False)

    print("=== 2) 4.8 ROS STRES TESTİ (_q, t0=45 & 90 ÖZETİ) ===")
    print(st_summ[st_summ["t0_min"].isin([45, 90])].to_string(index=False))
    print("\n=== YILDIZLAR KÖPRÜ KENARI KAPANIŞI (_q) ===")
    print(br_df.to_string(index=False))
    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t0_start:.2f} sn")


if __name__ == "__main__":
    main()
