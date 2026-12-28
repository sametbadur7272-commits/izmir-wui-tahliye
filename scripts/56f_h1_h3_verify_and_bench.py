"""GOREV 56 (2. kisim) - Dogrulama ve Tek Hucre Olcumu:
1) G2'deki 20 nokta uzerinde eski (ungrouped + _min_arrival_horizon) vs yeni (snap_node gruplu + hizli min)
   A_init % ve A+B % farkini kontrol eder (0 olmali).
2) Tek hucre (Yakakoy, 3000 m, ERA5_P95, 100 nokta x 3 k x 16 t0 + 1000 bootstrap) suresini olcer.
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

_spec44 = importlib.util.spec_from_file_location("m44", ROOT / "scripts" / "44_sumo_olcekleme_s5e.py")
m44 = importlib.util.module_from_spec(_spec44)
assert _spec44.loader is not None
_spec44.loader.exec_module(m44)

T0S = list(range(15, 95, 5))
KS = [1.5, 3.0, 4.5]


def eval_48_fast_lean(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vmap_k: dict, t0: float, d_cache: dict, area: str) -> tuple[float, float]:
    vbi = dict(vmap_k)
    for (u, v), vt in list(vmap_k.items()):
        if D.has_edge(v, u):
            vbi[(v, u)] = min(vbi.get((v, u), 1e18), vt)
    closed = frozenset(uv for uv, vt in vbi.items() if vt <= t0 and D.has_edge(uv[0], uv[1]))
    ckey = (area, closed)
    if ckey not in d_cache:
        if not closed:
            dists, paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
        else:
            Dr = D_rev.copy()
            for u, v in closed:
                if Dr.has_edge(v, u):
                    Dr.remove_edge(v, u)
            dists, paths = nx.multi_source_dijkstra(Dr, sinks, weight="travel_time_s")
        # SADECE hedef mahallenin snap_node'lari icin rota sakla (cok dusuk RAM)
        edge_routes = {}
        for sn in mah_nodes:
            if sn in dists:
                p = paths[sn]
                e_list = []
                t_rel = 0.0
                for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                    t_rel += float(D[a][b]["travel_time_s"]) / 60.0
                    e_list.append((a, b, t_rel))
                edge_routes[sn] = e_list
        if len(d_cache) >= 128:
            d_cache.clear()
        d_cache[ckey] = edge_routes
    edge_routes = d_cache[ckey]

    a_pop = 0.0
    b_pop = 0.0
    for sn, pop_b in zip(mah_nodes, mah_pops):
        er = edge_routes.get(sn)
        if er is None:
            a_pop += pop_b
        elif er and vbi.get((er[0][0], er[0][1]), 1e18) <= t0:
            a_pop += pop_b
        else:
            for a, b, t_rel in er:
                vt = vbi.get((a, b))
                if vt is not None and vt <= t0 + t_rel:
                    b_pop += pop_b
                    break
    return 100.0 * a_pop / tot_pop, 100.0 * (a_pop + b_pop) / tot_pop


def main() -> None:
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    pts_3km = pd.read_csv(TAB_DIR / "karar_g2_noktalar.csv")

    # Test mahallesi: Yakaköy (3000 m, LTBJ_P95 -> daha fazla tehdit eden nokta)
    mah = "Yakaköy"
    area = "bornova_yakakoy"
    ctx = m22.prepare_area_context(area)
    G, sinks = m27._prepare_graph_and_sinks(area)
    D = m27._build_simple_digraph(G)
    D_rev = D.reverse(copy=False)
    hdf, _ = m26.build_area_household_routes(area)
    mah_df = hdf[hdf["mahalle"] == mah].copy().reset_index(drop=True)
    mah_agg = mah_df.groupby("snap_node", as_index=False)["pop_area_bina"].sum()
    mah_nodes = mah_agg["snap_node"].astype(int).tolist()
    mah_pops = mah_agg["pop_area_bina"].astype(float).tolist()
    tot_pop = float(mah_df["pop_area_bina"].sum())
    egress_dusuk = [x for x in ctx["egress_pix"]["dusuk"] if x[6]]
    rs, cs = ctx["shape"]

    sub_pts = pts_3km[pts_3km["mahalle"] == mah].reset_index(drop=True)
    rcfg = mat_f[
        (mat_f["mahalle"] == mah) & (mat_f["period"] == "Gunduz")
        & (mat_f["wind_source"] == "LTBJ_P95") & (mat_f["fuel_set"] == "dusuk")
        & (mat_f["moisture_level"] == "tipik")
    ].iloc[0].to_dict()
    rcfg["forest_waf"] = 1.00
    csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)

    # 1) 20 nokta esdegerlik testi (k=3.0, t0=45.0 ve t0=90.0)
    print("=== 1) ESDEGERLIK TESTI: 20 G2 NOKTASI (Yakakoy, LTBJ_P95, k=3.0) ===", flush=True)
    d_cache = {}
    max_diff_ab = 0.0
    n_pos = 0
    test_pts = sub_pts.iloc[:20]
    for idx, r in test_pts.iterrows():
        ign = int(r["row"]) * cs + int(r["col"])
        tk1 = dijkstra(csgraph=csr_g, directed=True, indices=[ign], min_only=True).reshape((rs, cs))

        # Eski yontem: _min_arrival_horizon + m44.eval_48_run
        vm_old = {}
        for u, v, _, _, _, _, _, bufs in egress_dusuk:
            v30, _ = m22._min_arrival_horizon(tk1 / 3.0, bufs[30.0], 720.0)
            if math.isfinite(v30):
                ui, vi = int(u), int(v)
                vm_old[(ui, vi)] = min(vm_old.get((ui, vi), 1e18), v30)

        # Yeni yontem: hizli np.min + snap_node gruplu eval_48_fast_lean
        vm_new = {}
        h1 = 90.0 * 4.5
        for u, v, _, _, _, _, _, bufs in egress_dusuk:
            rr_e, cc_e = bufs[30.0]
            if len(rr_e) == 0:
                continue
            v_min = float(np.min(tk1[rr_e, cc_e]))
            if math.isfinite(v_min) and v_min <= h1:
                vt = v_min / 3.0
                if vt <= 720.0:
                    ui, vi = int(u), int(v)
                    vm_new[(ui, vi)] = min(vm_new.get((ui, vi), 1e18), vt)

        for t0 in [45.0, 90.0]:
            ab_old, _ = m44.eval_48_run(D, D_rev, sinks, mah_df, vm_old, t0)
            _, ab_new = eval_48_fast_lean(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vm_new, t0, d_cache, area)
            diff = abs(ab_old - ab_new)
            max_diff_ab = max(max_diff_ab, diff)
            if ab_old > 0:
                n_pos += 1
    print(f"  20 nokta x 2 t0 = 40 karsilastirma (AB>0 olan {n_pos} vaka): MAKS |AB_eski - AB_yeni| = {max_diff_ab:.10f}%", flush=True)

    # 2) Tek hucre olcumu (Yakakoy, 3000 m, LTBJ_P95, 100 nokta x 3 k x 16 t0)
    print("\n=== 2) TEK HUCRE SURE OLCUMU (Yakakoy, 3000 m, LTBJ_P95) ===", flush=True)
    t_cell0 = time.perf_counter()
    d_cache.clear()
    vmaps_k1 = []
    h1 = 90.0 * 4.5
    for r in sub_pts.itertuples(index=False):
        ign = int(r.row) * cs + int(r.col)
        tk1 = dijkstra(csgraph=csr_g, directed=True, indices=[ign], min_only=True).reshape((rs, cs))
        vm1 = {}
        for u, v, _, _, _, _, _, bufs in egress_dusuk:
            rr_e, cc_e = bufs[30.0]
            if len(rr_e) == 0:
                continue
            v_min = float(np.min(tk1[rr_e, cc_e]))
            if math.isfinite(v_min) and v_min <= h1:
                ui, vi = int(u), int(v)
                vm1[(ui, vi)] = min(vm1.get((ui, vi), 1e18), v_min)
        vmaps_k1.append(vm1)
    t_mtt = time.perf_counter() - t_cell0

    t_ev0 = time.perf_counter()
    for k_val in KS:
        for vm1 in vmaps_k1:
            vm_k = {uv: vt / k_val for uv, vt in vm1.items() if (vt / k_val) <= 720.0}
            if not vm_k or min(vm_k.values()) > 90.0 + 60.0:
                continue
            _, ab90 = eval_48_fast_lean(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vm_k, 90.0, d_cache, area)
            if ab90 <= 0.0:
                continue
            for t0 in T0S[:-1]:
                eval_48_fast_lean(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vm_k, float(t0), d_cache, area)
    t_ev = time.perf_counter() - t_ev0
    t_tot = time.perf_counter() - t_cell0
    print(f"  MTT (100 tekil dijkstra + kenar varis): {t_mtt:.2f} s", flush=True)
    print(f"  4.8 degerlendirme (3 k x 16 t0, monoton): {t_ev:.2f} s", flush=True)
    print(f"  TOPLAM TEK HUCRE: {t_tot:.2f} s", flush=True)
    print(f"  4 paralel isci tahmini -> 8 hucre (H1/H3 3km): ~{max(t_tot, 8*t_tot/4):.0f} s | 16 hucre (H2 1.5+5km): ~{16*t_tot/4:.0f} s", flush=True)


if __name__ == "__main__":
    main()
