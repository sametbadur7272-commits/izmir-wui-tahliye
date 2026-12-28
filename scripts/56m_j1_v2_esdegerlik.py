"""GOREV 56 (3. kisim) - J1 v2 Esdegerlik Testi (h1 = 720.0 * 4.5):
4 mahallenin hepsi (Yakakoy, Zafer, Kaynaklar, Yildizlar), 20 nokta,
iki ruzgar (ERA5_P95, LTBJ_P95), k = {1.5, 3.0, 4.5}, t0 = {0, 15, 45, 90}.
Eski (m22._min_arrival_horizon + m44.eval_48_run) vs yeni (np.min + h1=720*4.5 + snap_node gruplu).
4 paralel isci (mahalle bazli).
Cikti: outputs/tables/karar_j1_v2_esdegerlik.csv
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import math
import sys
import time
from pathlib import Path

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

_spec56g = importlib.util.spec_from_file_location("m56g", ROOT / "scripts" / "56g_h1_h3_3km_parallel.py")
m56g = importlib.util.module_from_spec(_spec56g)
assert _spec56g.loader is not None
_spec56g.loader.exec_module(m56g)

H1_MAX = 720.0 * 4.5
T0_CHK = [0.0, 15.0, 45.0, 90.0]


def worker_mah(mah: str) -> list[dict]:
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    pts_3km = pd.read_csv(TAB_DIR / "karar_g2_noktalar.csv")
    sub_pts = pts_3km[pts_3km["mahalle"] == mah].reset_index(drop=True).iloc[:20]
    area = str(sub_pts["area"].iloc[0])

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

    rows = []
    for wsrc in ["ERA5_P95", "LTBJ_P95"]:
        rcfg = mat_f[
            (mat_f["mahalle"] == mah) & (mat_f["period"] == "Gunduz")
            & (mat_f["wind_source"] == wsrc) & (mat_f["fuel_set"] == "dusuk")
            & (mat_f["moisture_level"] == "tipik")
        ].iloc[0].to_dict()
        rcfg["forest_waf"] = 1.00
        csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)

        tk1_list = [
            dijkstra(csgraph=csr_g, directed=True, indices=[int(r.row) * cs + int(r.col)], min_only=True).reshape((rs, cs))
            for r in sub_pts.itertuples(index=False)
        ]

        for k_val in [1.5, 3.0, 4.5]:
            d_cache = {}
            max_diff = 0.0
            n_pos = 0
            n_cmp = 0
            for tk1 in tk1_list:
                vm_old = {}
                vm_new = {}
                for u, v, _, _, _, _, _, bufs in egress_dusuk:
                    v30, _ = m22._min_arrival_horizon(tk1 / k_val, bufs[30.0], 720.0)
                    if math.isfinite(v30):
                        ui, vi = int(u), int(v)
                        vm_old[(ui, vi)] = min(vm_old.get((ui, vi), 1e18), v30)
                    rr_e, cc_e = bufs[30.0]
                    if len(rr_e) > 0:
                        vmin = float(np.min(tk1[rr_e, cc_e]))
                        if math.isfinite(vmin) and vmin <= H1_MAX:
                            vt = vmin / k_val
                            if vt <= 720.0:
                                ui, vi = int(u), int(v)
                                vm_new[(ui, vi)] = min(vm_new.get((ui, vi), 1e18), vt)

                for t0 in T0_CHK:
                    ab_old, _ = m44.eval_48_run(D, D_rev, sinks, mah_df, vm_old, t0)
                    _, ab_new = m56g.eval_48_fast_lean(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vm_new, t0, d_cache, area)
                    diff = abs(ab_old - ab_new)
                    max_diff = max(max_diff, diff)
                    if ab_old > 0.0 or ab_new > 0.0:
                        n_pos += 1
                    n_cmp += 1

            rows.append({
                "mahalle": mah, "ruzgar": wsrc, "k": k_val,
                "n_karsilastirma": n_cmp, "n_ab_gt_0": n_pos, "maks_fark_pct": max_diff,
            })
    return rows


def main() -> None:
    t0_w = time.perf_counter()
    mahs = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(worker_mah, mahs):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)
    df.to_csv(TAB_DIR / "karar_j1_v2_esdegerlik.csv", index=False)
    print(df.to_string(index=False))
    print(f"\n=== J1 v2 TOPLAM MAKS FARK = {df['maks_fark_pct'].max():.10f}% (sure={time.perf_counter()-t0_w:.1f}s) ===")


if __name__ == "__main__":
    main()
