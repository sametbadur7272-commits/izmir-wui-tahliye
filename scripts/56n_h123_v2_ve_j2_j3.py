"""GOREV 56 (3. kisim) - H1/H2/H3 _v2 + J2 + J3 (h1 = 720.0 * 4.5, RAM < 12 GB, 4 isci):
- Her hucre outputs/tables/karar_v2_cells/cell_{buf}_{mah}_{wsrc}.csv dosyasina yazilir (resume destekli).
- t0 = {0, 5, 10, ..., 90} (19 deger).
- 3 km kumesinde n_tehdit < 30 olan (mahalle, ruzgar) ciftleri icin 500 noktaya kadar genisletilir (J3).
- Ciktilar (_v2 adlariyla, eski dosyalar silinmez):
  - outputs/tables/karar_h1_kosullu_esik_v2.csv
  - outputs/tables/karar_h2_tampon_duyarlilik_v2.csv
  - outputs/tables/karar_j2_j3_esikler_v2.csv
  - outputs/tables/karar_j3_ortak_kume_esikler_v2.csv
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TAB_DIR = ROOT / "outputs" / "tables"
CELL_DIR = TAB_DIR / "karar_v2_cells"
CELL_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = CELL_DIR / "progress.log"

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

_spec56g = importlib.util.spec_from_file_location("m56g", ROOT / "scripts" / "56g_h1_h3_3km_parallel.py")
m56g = importlib.util.module_from_spec(_spec56g)
assert _spec56g.loader is not None
_spec56g.loader.exec_module(m56g)

_spec56h = importlib.util.spec_from_file_location("m56h", ROOT / "scripts" / "56h_h2_tampon_parallel.py")
m56h = importlib.util.module_from_spec(_spec56h)
assert _spec56h.loader is not None
_spec56h.loader.exec_module(m56h)

_spec56l = importlib.util.spec_from_file_location("m56l", ROOT / "scripts" / "56l_j2_j3_ve_j8.py")
m56l = importlib.util.module_from_spec(_spec56l)
assert _spec56l.loader is not None
_spec56l.loader.exec_module(m56l)

MAHS = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
KS = [1.5, 3.0, 4.5]
T0S = list(range(0, 95, 5))  # 0..90 (19 deger)
H1_MAX = 720.0 * 4.5


def log_msg(msg: str) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_cell_v2(task: dict) -> str:
    buf_m = int(task["buf_m"])
    mah = task["mahalle"]
    wsrc = task["ruzgar"]
    pts_csv = task["pts_csv"]
    max_pts = int(task["max_pts"])
    tag = task.get("tag", str(buf_m))
    cell_csv = CELL_DIR / f"cell_{tag}_{mah}_{wsrc}.csv"
    if cell_csv.exists():
        return f"SKIP {cell_csv.name}"

    t0_w = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    pts_df = pd.read_csv(pts_csv)
    sub_pts = pts_df[pts_df["mahalle"] == mah].reset_index(drop=True).iloc[:max_pts]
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

    rcfg = mat_f[
        (mat_f["mahalle"] == mah) & (mat_f["period"] == "Gunduz")
        & (mat_f["wind_source"] == wsrc) & (mat_f["fuel_set"] == "dusuk")
        & (mat_f["moisture_level"] == "tipik")
    ].iloc[0].to_dict()
    rcfg["forest_waf"] = 1.00
    csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)

    d_cache = {}
    out_rows = []
    for pr in sub_pts.itertuples(index=False):
        ign = int(pr.row) * cs + int(pr.col)
        tk1 = dijkstra(csgraph=csr_g, directed=True, indices=[ign], min_only=True).reshape((rs, cs))
        vm1 = {}
        for u, v, _, _, _, _, _, bufs in egress_dusuk:
            rr_e, cc_e = bufs[30.0]
            if len(rr_e) == 0:
                continue
            vmin = float(np.min(tk1[rr_e, cc_e]))
            if math.isfinite(vmin) and vmin <= H1_MAX:
                ui, vi = int(u), int(v)
                vm1[(ui, vi)] = min(vm1.get((ui, vi), 1e18), vmin)

        for k_val in KS:
            vm_k = {uv: vt / k_val for uv, vt in vm1.items() if (vt / k_val) <= 720.0}
            min_vt = min(vm_k.values()) if vm_k else 1e18
            rec = {"tampon_m": buf_m, "mahalle": mah, "ruzgar": wsrc, "k": k_val, "ign_id": str(pr.ign_id)}
            if min_vt <= 90.0 + 60.0:
                a90, ab90 = m56g.eval_48_fast_lean(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vm_k, 90.0, d_cache, area)
            else:
                a90, ab90 = 0.0, 0.0
            rec["A_90"] = a90
            rec["AB_90"] = ab90
            for t0 in T0S[:-1]:
                if ab90 <= 0.0 or min_vt > float(t0) + 60.0:
                    rec[f"A_{t0}"] = 0.0
                    rec[f"AB_{t0}"] = 0.0
                else:
                    at, abt = m56g.eval_48_fast_lean(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vm_k, float(t0), d_cache, area)
                    rec[f"A_{t0}"] = at
                    rec[f"AB_{t0}"] = abt
            out_rows.append(rec)

    pd.DataFrame(out_rows).to_csv(cell_csv, index=False)
    return f"DONE {cell_csv.name} (n={len(sub_pts)}, {time.perf_counter()-t0_w:.1f}s)"


def main() -> None:
    t_start = time.perf_counter()
    p15 = str(m56h.ensure_buffer_points(1500.0))
    p30 = str(TAB_DIR / "karar_g2_noktalar.csv")
    p50 = str(m56h.ensure_buffer_points(5000.0))
    p500 = str(m56l.build_500_points())

    # 1) H1, H2, H3 _v2 (24 hucre: 3 tampon x 4 mahalle x 2 ruzgar, 100 nokta)
    tasks_h = []
    for buf_m, p_csv in [(3000, p30), (1500, p15), (5000, p50)]:
        for mah in MAHS:
            for wsrc in ["ERA5_P95", "LTBJ_P95"]:
                tasks_h.append({"buf_m": buf_m, "mahalle": mah, "ruzgar": wsrc, "pts_csv": p_csv, "max_pts": 100, "tag": str(buf_m)})

    log_msg(f"H1/H2/H3 _v2 basliyor: {len(tasks_h)} hucre (h1=720*4.5, t0=0..90), 4 paralel isci...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(run_cell_v2, tasks_h):
            log_msg(res)

    # Summarize H1_v2 & H3_v2 (3 km, 100 nokta)
    h1_rows = []
    for mah in MAHS:
        for wsrc in ["ERA5_P95", "LTBJ_P95"]:
            df = pd.read_csv(CELL_DIR / f"cell_3000_{mah}_{wsrc}.csv")
            for k_val in KS:
                sub = df[df["k"] == k_val].reset_index(drop=True)
                ma = sub[[f"A_{t}" for t in T0S]].to_numpy(dtype=float)
                mab = sub[[f"AB_{t}" for t in T0S]].to_numpy(dtype=float)
                thr = mab[:, -1] > 0.0
                n_t = int(thr.sum())
                if n_t < 10:
                    e5 = e10 = ea5 = "yetersiz ornek"
                    t5 = t10 = t5a = ci_lo = ci_hi = p_none = float("nan")
                    med45 = p90_45 = float("nan")
                else:
                    t5, c5 = m56l.thresh_j2(mab[thr], 5.0)
                    t10, c10 = m56l.thresh_j2(mab[thr], 10.0)
                    t5a, c5a = m56l.thresh_j2(ma[thr], 5.0)
                    ci_lo, ci_hi, p_none = m56l.boot_ci_j2(mab[thr], 5.0, 1000, 42)
                    e5 = m56l.fmt_esik(t5, c5)
                    e10 = m56l.fmt_esik(t10, c10)
                    ea5 = m56l.fmt_esik(t5a, c5a)
                    j45 = T0S.index(45)
                    med45 = float(np.median(mab[thr, j45]))
                    p90_45 = float(np.percentile(mab[thr, j45], 90))
                h1_rows.append({
                    "mahalle": mah, "k": k_val, "ruzgar": wsrc, "n_tehdit": n_t,
                    "ulasma_payi_pct": 100.0 * n_t / len(sub),
                    "t45_kosullu_medyan": med45, "t45_kosullu_p90": p90_45,
                    "esik_ab_5pct": e5, "esik_ab_5pct_num": t5,
                    "ci90_lo": ci_lo, "ci90_hi": ci_hi, "boot_esik_yok_pct": p_none,
                    "esik_ab_10pct": e10, "esik_ab_10pct_num": t10,
                    "esik_ainit_5pct": ea5, "esik_ainit_5pct_num": t5a,
                })
    df_h1_v2 = pd.DataFrame(h1_rows)
    df_h1_v2.to_csv(TAB_DIR / "karar_h1_kosullu_esik_v2.csv", index=False)

    # Compare k=1.5/3.0 vs old & print k=4.5 old vs new
    old = pd.read_csv(TAB_DIR / "karar_h1_kosullu_esik.csv")
    print("\n=== KONTROL: ESKI vs _v2 (k=1.5 & 3.0) ===")
    m12 = old[old["k"] < 4.5].merge(df_h1_v2[df_h1_v2["k"] < 4.5], on=["mahalle", "k", "ruzgar"], suffixes=("_eski", "_v2"))
    print("  maks |n_tehdit fark| (k=1.5, 3.0):", int((m12["n_tehdit_eski"] - m12["n_tehdit_v2"]).abs().max()))
    print("\n=== k=4.5 ESKI (GECERSIZ) vs _v2 ===")
    m45 = old[old["k"] == 4.5].merge(df_h1_v2[df_h1_v2["k"] == 4.5], on=["mahalle", "k", "ruzgar"], suffixes=("_eski_GECERSIZ", "_v2"))
    print(m45[["mahalle", "ruzgar", "n_tehdit_eski_GECERSIZ", "esik_ab_5pct_eski_GECERSIZ", "n_tehdit_v2", "esik_ab_5pct_v2"]].to_string(index=False))

    # Summarize H2_v2
    h2_rows = []
    for buf_m in [1500, 3000, 5000]:
        for mah in MAHS:
            for wsrc in ["ERA5_P95", "LTBJ_P95"]:
                df = pd.read_csv(CELL_DIR / f"cell_{buf_m}_{mah}_{wsrc}.csv")
                for k_val in KS:
                    sub = df[df["k"] == k_val].reset_index(drop=True)
                    mab = sub[[f"AB_{t}" for t in T0S]].to_numpy(dtype=float)
                    thr = mab[:, -1] > 0.0
                    n_t = int(thr.sum())
                    e5 = "yetersiz ornek" if n_t < 10 else m56l.fmt_esik(*m56l.thresh_j2(mab[thr], 5.0))
                    h2_rows.append({"tampon_m": buf_m, "mahalle": mah, "k": k_val, "ruzgar": wsrc, "n_tehdit": n_t, "ulasma_payi_pct": 100.0 * n_t / len(sub), "esik_ab_5pct": e5})
    pd.DataFrame(h2_rows).to_csv(TAB_DIR / "karar_h2_tampon_duyarlilik_v2.csv", index=False)

    # 2) J3: n_tehdit < 30 olan (mahalle, ruzgar) icin 500 nokta
    tasks_j3 = []
    for mah in MAHS:
        for wsrc in ["ERA5_P95", "LTBJ_P95"]:
            min_n = int(df_h1_v2[(df_h1_v2["mahalle"] == mah) & (df_h1_v2["ruzgar"] == wsrc)]["n_tehdit"].min())
            if min_n < 30:
                tasks_j3.append({"buf_m": 3000, "mahalle": mah, "ruzgar": wsrc, "pts_csv": p500, "max_pts": 500, "tag": "j3_500"})

    log_msg(f"J3 genisletme basliyor: {len(tasks_j3)} hucre (500 nokta)...")
    if tasks_j3:
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
            for res in ex.map(run_cell_v2, tasks_j3):
                log_msg(res)

    j_rows = []
    o_rows = []
    for mah in MAHS:
        for wsrc in ["ERA5_P95", "LTBJ_P95"]:
            p_j3 = CELL_DIR / f"cell_j3_500_{mah}_{wsrc}.csv"
            df = pd.read_csv(p_j3 if p_j3.exists() else (CELL_DIR / f"cell_3000_{mah}_{wsrc}.csv"))
            s45 = df[df["k"] == 4.5]
            common_ids = set(s45[s45["AB_90"] > 0.0]["ign_id"].astype(str))
            n_tot = len(s45)
            for k_val in KS:
                sub = df[df["k"] == k_val].reset_index(drop=True)
                mab = sub[[f"AB_{t}" for t in T0S]].to_numpy(dtype=float)
                thr = mab[:, -1] > 0.0
                n_t = int(thr.sum())
                if n_t < 10:
                    e5 = e10 = "yetersiz ornek"
                    t5 = ci_lo = ci_hi = p_none = float("nan")
                    p90_45 = float("nan")
                else:
                    t5, c5 = m56l.thresh_j2(mab[thr], 5.0)
                    t10, c10 = m56l.thresh_j2(mab[thr], 10.0)
                    ci_lo, ci_hi, p_none = m56l.boot_ci_j2(mab[thr], 5.0, 1000, 42)
                    e5 = m56l.fmt_esik(t5, c5)
                    e10 = m56l.fmt_esik(t10, c10)
                    p90_45 = float(np.percentile(mab[thr, T0S.index(45)], 90))
                j_rows.append({
                    "mahalle": mah, "k": k_val, "ruzgar": wsrc, "n_toplam_nokta": n_tot,
                    "n_tehdit": n_t, "esik_ab_5pct": e5, "esik_ab_5pct_num": t5,
                    "ci90_lo": ci_lo, "ci90_hi": ci_hi, "boot_esik_yok_pct": p_none,
                    "esik_ab_10pct": e10, "t45_kosullu_p90_ab_pct": p90_45,
                })
                sub_c = sub[sub["ign_id"].astype(str).isin(common_ids)]
                mc = sub_c[[f"AB_{t}" for t in T0S]].to_numpy(dtype=float)
                ec5 = "yetersiz ornek" if len(sub_c) < 10 else m56l.fmt_esik(*m56l.thresh_j2(mc, 5.0))
                o_rows.append({"mahalle": mah, "k": k_val, "ruzgar": wsrc, "n_ortak_k45": len(sub_c), "ortak_esik_ab_5pct": ec5})

    df_j = pd.DataFrame(j_rows)
    df_j.to_csv(TAB_DIR / "karar_j2_j3_esikler_v2.csv", index=False)
    df_o = pd.DataFrame(o_rows)
    df_o.to_csv(TAB_DIR / "karar_j3_ortak_kume_esikler_v2.csv", index=False)
    print("\n=== J2/J3 _v2 ESIKLER ===")
    print(df_j[["mahalle", "k", "ruzgar", "n_toplam_nokta", "n_tehdit", "esik_ab_5pct", "ci90_lo", "ci90_hi", "boot_esik_yok_pct"]].to_string(index=False))
    print("\n=== J3 ORTAK KUME _v2 (k=4.5, t0=90 AB>0) ===")
    print(df_o.to_string(index=False))
    log_msg(f"H1/H2/H3_v2 + J2 + J3 TAMAMLANDI ({time.perf_counter()-t_start:.1f}s)")


if __name__ == "__main__":
    main()
