"""GOREV 56 (2. kisim) - H1 & H3 (3 km tampon, 4 paralel isci, hucre bazli CSV + log):
- Her (mahalle, ruzgar) hucresi tamamlaninca outputs/tables/karar_h_cells/cell_3000_{mah}_{wsrc}.csv
  dosyasina yazilir; yeniden baslatilinca var olan hucreler atlanir.
- Bootstrap (1000 tekrar, %90 GA) yalnizca hazir A+B matrisinden yapilir.
- Ciktilar:
  - outputs/tables/karar_h1_kosullu_esik.csv
  - outputs/tables/karar_h1_3km_nokta_sonuclari.csv (H4 icin)
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TAB_DIR = ROOT / "outputs" / "tables"
CELL_DIR = TAB_DIR / "karar_h_cells"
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

MAHS = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
KS = [1.5, 3.0, 4.5]
T0S = list(range(15, 95, 5))


def log_msg(msg: str) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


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


def threshold_from_matrix(mat: np.ndarray, pct_limit: float) -> tuple[float, bool]:
    p90s = np.percentile(mat, 90, axis=0)
    ok = [T0S[j] for j in range(len(T0S)) if p90s[j] <= pct_limit]
    if not ok:
        return 0.0, False
    tmax = float(max(ok))
    return tmax, (tmax >= 90.0)


def bootstrap_ci(mat: np.ndarray, pct_limit: float, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = mat.shape[0]
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        t_b, _ = threshold_from_matrix(mat[idx], pct_limit)
        vals[b] = t_b
    return float(np.percentile(vals, 5)), float(np.percentile(vals, 95))


def run_cell(task: dict) -> str:
    buf_m = int(task["buf_m"])
    mah = task["mahalle"]
    wsrc = task["ruzgar"]
    pts_csv = task["pts_csv"]
    cell_csv = CELL_DIR / f"cell_{buf_m}_{mah}_{wsrc}.csv"
    if cell_csv.exists():
        return f"SKIP {cell_csv.name}"

    t0_w = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    pts_df = pd.read_csv(pts_csv)
    sub_pts = pts_df[pts_df["mahalle"] == mah].reset_index(drop=True)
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

    h1 = 90.0 * 4.5
    vmaps_k1 = []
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

    d_cache = {}
    out_rows = []
    for k_val in KS:
        for i, vm1 in enumerate(vmaps_k1):
            pr = sub_pts.iloc[i]
            vmap_k = {uv: vt / k_val for uv, vt in vm1.items() if (vt / k_val) <= 720.0}
            min_vt = min(vmap_k.values()) if vmap_k else 1e18
            rec = {
                "tampon_m": buf_m, "mahalle": mah, "ruzgar": wsrc, "k": k_val,
                "ign_id": str(pr["ign_id"]), "row": int(pr["row"]), "col": int(pr["col"]),
            }
            if min_vt <= 90.0 + 60.0:
                a90, ab90 = eval_48_fast_lean(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vmap_k, 90.0, d_cache, area)
            else:
                a90, ab90 = 0.0, 0.0
            rec["A_90"] = a90
            rec["AB_90"] = ab90
            for t0 in T0S[:-1]:
                if ab90 <= 0.0 or min_vt > float(t0) + 60.0:
                    rec[f"A_{t0}"] = 0.0
                    rec[f"AB_{t0}"] = 0.0
                else:
                    at, abt = eval_48_fast_lean(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vmap_k, float(t0), d_cache, area)
                    rec[f"A_{t0}"] = at
                    rec[f"AB_{t0}"] = abt
            out_rows.append(rec)

    pd.DataFrame(out_rows).to_csv(cell_csv, index=False)
    return f"DONE {cell_csv.name} ({time.perf_counter()-t0_w:.1f}s)"


def summarize_h1_h3() -> None:
    h1_rows = []
    pts3_rows = []
    for mah in MAHS:
        for wsrc in ["ERA5_P95", "LTBJ_P95"]:
            cell_csv = CELL_DIR / f"cell_3000_{mah}_{wsrc}.csv"
            df = pd.read_csv(cell_csv)
            for k_val in KS:
                sub = df[df["k"] == k_val].reset_index(drop=True)
                mat_a = sub[[f"A_{t}" for t in T0S]].to_numpy(dtype=float)
                mat_ab = sub[[f"AB_{t}" for t in T0S]].to_numpy(dtype=float)
                thr_mask = mat_ab[:, -1] > 0.0
                n_tehdit = int(thr_mask.sum())
                ulasma_pct = 100.0 * n_tehdit / len(sub)

                if n_tehdit < 10:
                    e5_s = e10_s = ea5_s = "yetersiz ornek"
                    t5 = t10 = t5a = ci_lo = ci_hi = float("nan")
                    med45 = p75_45 = p90_45 = p95_45 = float("nan")
                else:
                    sab = mat_ab[thr_mask]
                    sa = mat_a[thr_mask]
                    t5, c5 = threshold_from_matrix(sab, 5.0)
                    t10, c10 = threshold_from_matrix(sab, 10.0)
                    t5a, c5a = threshold_from_matrix(sa, 5.0)
                    ci_lo, ci_hi = bootstrap_ci(sab, 5.0, 1000, 42)
                    e5_s = f">={int(t5)} (sagdan sansurlu)" if c5 else (f"{int(t5)}" if t5 > 0 else "<15")
                    e10_s = f">={int(t10)} (sagdan sansurlu)" if c10 else (f"{int(t10)}" if t10 > 0 else "<15")
                    ea5_s = f">={int(t5a)} (sagdan sansurlu)" if c5a else (f"{int(t5a)}" if t5a > 0 else "<15")
                    j45 = T0S.index(45)
                    med45 = float(np.median(sab[:, j45]))
                    p75_45 = float(np.percentile(sab[:, j45], 75))
                    p90_45 = float(np.percentile(sab[:, j45], 90))
                    p95_45 = float(np.percentile(sab[:, j45], 95))

                h1_rows.append({
                    "mahalle": mah, "k": k_val, "ruzgar": wsrc,
                    "n_tehdit": n_tehdit, "ulasma_payi_pct": ulasma_pct,
                    "t45_kosullu_medyan": med45, "t45_kosullu_p75": p75_45,
                    "t45_kosullu_p90": p90_45, "t45_kosullu_p95": p95_45,
                    "esik_ab_5pct": e5_s, "esik_ab_5pct_num": t5,
                    "ci90_lo": ci_lo, "ci90_hi": ci_hi,
                    "esik_ab_10pct": e10_s, "esik_ab_10pct_num": t10,
                    "esik_ainit_5pct": ea5_s, "esik_ainit_5pct_num": t5a,
                })
                if k_val == 3.0 and wsrc == "LTBJ_P95":
                    for i in range(len(sub)):
                        if thr_mask[i]:
                            pts3_rows.append({
                                "mahalle": mah,
                                "ign_id": str(sub.iloc[i]["ign_id"]),
                                "row": int(sub.iloc[i]["row"]),
                                "col": int(sub.iloc[i]["col"]),
                                "ab_t90_pct": float(sub.iloc[i]["AB_90"]),
                                "ab_t45_pct": float(sub.iloc[i]["AB_45"]),
                            })

    df_h1 = pd.DataFrame(h1_rows)
    df_h1.to_csv(TAB_DIR / "karar_h1_kosullu_esik.csv", index=False)
    pd.DataFrame(pts3_rows).to_csv(TAB_DIR / "karar_h1_3km_nokta_sonuclari.csv", index=False)
    print("\n=== H1 & H3 KOSULLU ESIK (3.0 km) ===")
    print(df_h1[["mahalle", "k", "ruzgar", "n_tehdit", "esik_ab_5pct", "ci90_lo", "ci90_hi", "esik_ab_10pct", "esik_ainit_5pct"]].to_string(index=False))


def main() -> None:
    t0 = time.perf_counter()
    pts_3km = str(TAB_DIR / "karar_g2_noktalar.csv")
    tasks = [{"buf_m": 3000, "mahalle": m, "ruzgar": w, "pts_csv": pts_3km} for m in MAHS for w in ["ERA5_P95", "LTBJ_P95"]]
    log_msg(f"H1/H3 basliyor: {len(tasks)} hucre, 4 paralel isci...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(run_cell, tasks):
            log_msg(res)
    summarize_h1_h3()
    log_msg(f"H1/H3 TAMAMLANDI ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
