"""GOREV 56 (3. kisim) - J2 & J3 (4 paralel isci, hucre bazli CSV + log, RAM < 12 GB):
- J2: t0 izgarasi {0, 5, 10, 15, ..., 90} dk (0, 5, 10 eklendi).
      Hicbir t0'da P90 <= %5 saglanmiyorsa "esik yok" yazilir (GA'daki 0'in anlami: en az %5 bootstrap ornekte esik yok).
- J3: n_tehdit < 30 hucrelerde ayni yontemle mahalle basina en cok 500 noktaya kadar yeni tutusma noktasi eklenir,
      esikler ve %90 bootstrap GA (1000 tekrar) yenilenir.
      Ayrica k'dan bagimsiz ortak kume (ayni ruzgarda k=4.5, t0=90'da AB > 0) icin esikler verilir.
Ciktilar:
- outputs/tables/karar_j2_j3_esikler.csv
- outputs/tables/karar_j3_ortak_kume_esikler.csv
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from rasterio.features import geometry_mask
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"
CELL_DIR = TAB_DIR / "karar_j_cells"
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

MAHS = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
MAH_GPKG_NAME = {
    "Yakaköy": "Yakaköy Mahallesi",
    "Zafer": "Zafer Mahallesi",
    "Kaynaklar": "Kaynaklar Merkez Mahallesi",
    "Yıldızlar": "Yıldızlar Mahallesi",
}
KS = [1.5, 3.0, 4.5]
T0S = list(range(0, 95, 5))  # 0, 5, 10, 15, ..., 90 (19 deger)


def log_msg(msg: str) -> None:
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def thresh_j2(mat: np.ndarray, pct_limit: float) -> tuple[float, bool]:
    """None/-1 -> esik yok; >=90 -> sagdan sansurlu."""
    p90s = np.percentile(mat, 90, axis=0)
    ok = [T0S[j] for j in range(len(T0S)) if p90s[j] <= pct_limit]
    if not ok:
        return -1.0, False
    tmax = float(max(ok))
    return tmax, (tmax >= 90.0)


def boot_ci_j2(mat: np.ndarray, pct_limit: float, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = mat.shape[0]
    vals = np.empty(n_boot, dtype=float)
    n_none = 0
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        t_b, _ = thresh_j2(mat[idx], pct_limit)
        if t_b < 0:
            n_none += 1
            vals[b] = -1.0
        else:
            vals[b] = t_b
    return float(np.percentile(vals, 5)), float(np.percentile(vals, 95)), 100.0 * n_none / n_boot


def build_500_points() -> Path:
    out_csv = TAB_DIR / "karar_j3_noktalar_500.csv"
    if out_csv.exists():
        return out_csv

    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    pts_100 = pd.read_csv(TAB_DIR / "karar_g2_noktalar.csv")
    mah_gdf = gpd.read_file(PROC_DIR / "study_areas.gpkg", layer="mahalleler").to_crs("EPSG:5253")
    ctx_cache = {a: m22.prepare_area_context(a) for a in ["bornova_yakakoy", "buca"]}
    rng = np.random.default_rng(42)

    all_rows = []
    for mah in MAHS:
        sub100 = pts_100[pts_100["mahalle"] == mah].copy()
        area = str(sub100["area"].iloc[0])
        ctx = ctx_cache[area]
        tr, (rows, cols) = ctx["transform"], ctx["shape"]
        bmask = ctx["burn_by_set"]["dusuk"]
        mpoly = mah_gdf[mah_gdf["name"] == MAH_GPKG_NAME[mah]].geometry.iloc[0].buffer(3000.0)
        buf_mask = ~geometry_mask([mpoly], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
        cand_mask = bmask & buf_mask

        used_rc = set((int(r.row), int(r.col)) for r in sub100.itertuples(index=False))
        for r in sub100.to_dict(orient="records"):
            all_rows.append(r)

        rr_all, cc_all = np.where(cand_mask)
        avail = [(int(r), int(c)) for r, c in zip(rr_all, cc_all) if (int(r), int(c)) not in used_rc]
        need = min(500 - len(used_rc), len(avail))
        chosen = rng.choice(len(avail), size=need, replace=False)
        for j, idx in enumerate(chosen):
            rr, cc = avail[int(idx)]
            all_rows.append({
                "mahalle": mah, "area": area, "ign_id": f"{mah[:2].upper()}_J3_{j+1:03d}",
                "kaynak": "rastgele_3km_ek", "row": rr, "col": cc,
                "x_5253": float(tr.c + (cc + 0.5) * tr.a),
                "y_5253": float(tr.f + (rr + 0.5) * tr.e),
            })

    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    return out_csv


def run_cell_j3(task: dict) -> str:
    mah = task["mahalle"]
    wsrc = task["ruzgar"]
    pts_csv = task["pts_csv"]
    need_500 = bool(task["need_500"])
    cell_csv = CELL_DIR / f"cell_j3_{mah}_{wsrc}.csv"
    if cell_csv.exists():
        return f"SKIP {cell_csv.name}"

    t0_w = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    pts_all = pd.read_csv(pts_csv)
    sub_pts = pts_all[pts_all["mahalle"] == mah].reset_index(drop=True)
    if not need_500:
        sub_pts = sub_pts.iloc[:100].copy()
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
    d_cache = {}
    out_rows = []
    # Her nokta icin tek seferde dijkstra (RAM < 10 MB!) ve hemen degerlendir
    for pr in sub_pts.itertuples(index=False):
        ign = int(pr.row) * cs + int(pr.col)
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

        for k_val in KS:
            vm_k = {uv: vt / k_val for uv, vt in vm1.items() if (vt / k_val) <= 720.0}
            min_vt = min(vm_k.values()) if vm_k else 1e18
            rec = {"mahalle": mah, "ruzgar": wsrc, "k": k_val, "ign_id": str(pr.ign_id)}
            if min_vt <= 90.0 + 60.0:
                a90, ab90 = m56g.eval_48_fast_lean(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vm_k, 90.0, d_cache, area)
            else:
                a90, ab90 = 0.0, 0.0
            rec["AB_90"] = ab90
            rec["A_90"] = a90
            for t0 in T0S[:-1]:
                if ab90 <= 0.0 or min_vt > float(t0) + 60.0:
                    rec[f"AB_{t0}"] = 0.0
                else:
                    _, abt = m56g.eval_48_fast_lean(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vm_k, float(t0), d_cache, area)
                    rec[f"AB_{t0}"] = abt
            out_rows.append(rec)

    pd.DataFrame(out_rows).to_csv(cell_csv, index=False)
    return f"DONE {cell_csv.name} (n_pts={len(sub_pts)}, {time.perf_counter()-t0_w:.1f}s)"


def fmt_esik(tval: float, cens: bool) -> str:
    if tval < 0:
        return "esik yok"
    if cens:
        return f">={int(tval)} (sagdan sansurlu)"
    return f"{int(tval)}"


def main() -> None:
    t0 = time.perf_counter()
    h1_old = pd.read_csv(TAB_DIR / "karar_h1_kosullu_esik.csv")
    pts_500 = str(build_500_points())

    tasks = []
    for mah in MAHS:
        for wsrc in ["ERA5_P95", "LTBJ_P95"]:
            min_n = int(h1_old[(h1_old["mahalle"] == mah) & (h1_old["ruzgar"] == wsrc)]["n_tehdit"].min())
            need_500 = (min_n < 30)
            tasks.append({"mahalle": mah, "ruzgar": wsrc, "pts_csv": pts_500, "need_500": need_500})

    log_msg(f"J2/J3 basliyor: 8 hucre (4 paralel isci, n_tehdit<30 -> 500 nokta)...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(run_cell_j3, tasks):
            log_msg(res)

    j_rows = []
    ortak_rows = []
    for mah in MAHS:
        for wsrc in ["ERA5_P95", "LTBJ_P95"]:
            df = pd.read_csv(CELL_DIR / f"cell_j3_{mah}_{wsrc}.csv")
            # Ortak kume: k=4.5, t0=90'da AB > 0
            s45 = df[df["k"] == 4.5]
            common_ids = set(s45[s45["AB_90"] > 0.0]["ign_id"].astype(str))
            n_pts_tot = int(len(s45))

            for k_val in KS:
                sub = df[df["k"] == k_val].reset_index(drop=True)
                mat_ab = sub[[f"AB_{t}" for t in T0S]].to_numpy(dtype=float)
                thr = mat_ab[:, -1] > 0.0
                n_teh = int(thr.sum())
                if n_teh < 10:
                    e5_s = e10_s = "yetersiz ornek"
                    t5 = ci_lo = ci_hi = p_none = float("nan")
                else:
                    t5, c5 = thresh_j2(mat_ab[thr], 5.0)
                    t10, c10 = thresh_j2(mat_ab[thr], 10.0)
                    ci_lo, ci_hi, p_none = boot_ci_j2(mat_ab[thr], 5.0, 1000, 42)
                    e5_s = fmt_esik(t5, c5)
                    e10_s = fmt_esik(t10, c10)

                j_rows.append({
                    "mahalle": mah, "k": k_val, "ruzgar": wsrc, "n_toplam_nokta": n_pts_tot,
                    "n_tehdit": n_teh, "esik_ab_5pct": e5_s, "esik_ab_5pct_num": t5,
                    "ci90_lo": ci_lo, "ci90_hi": ci_hi, "boot_esik_yok_pct": p_none,
                    "esik_ab_10pct": e10_s,
                })

                # Ortak kume (k=4.5 AB_90 > 0)
                sub_c = sub[sub["ign_id"].astype(str).isin(common_ids)]
                mat_c = sub_c[[f"AB_{t}" for t in T0S]].to_numpy(dtype=float)
                n_c = len(sub_c)
                if n_c < 10:
                    ec5 = "yetersiz ornek"
                    tc5 = float("nan")
                else:
                    tc5, cc5 = thresh_j2(mat_c, 5.0)
                    ec5 = fmt_esik(tc5, cc5)
                ortak_rows.append({
                    "mahalle": mah, "k": k_val, "ruzgar": wsrc,
                    "n_ortak_k45": n_c, "ortak_esik_ab_5pct": ec5, "ortak_esik_num": tc5,
                })

    df_j = pd.DataFrame(j_rows)
    df_j.to_csv(TAB_DIR / "karar_j2_j3_esikler.csv", index=False)
    df_o = pd.DataFrame(ortak_rows)
    df_o.to_csv(TAB_DIR / "karar_j3_ortak_kume_esikler.csv", index=False)

    print("\n=== J2/J3 GUNCEL ESIKLER (t0=0..90, n_tehdit<30 -> 500 nokta) ===")
    print(df_j[["mahalle", "k", "ruzgar", "n_toplam_nokta", "n_tehdit", "esik_ab_5pct", "ci90_lo", "ci90_hi", "boot_esik_yok_pct", "esik_ab_10pct"]].to_string(index=False))
    print("\n=== J3 ORTAK KUME (k=4.5, t0=90 AB>0) ===")
    print(df_o.to_string(index=False))
    log_msg(f"J2/J3 TAMAMLANDI ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
