"""GOREV 56 (2. kisim) - H2 (1.5 km ve 5.0 km tampon, 4 paralel isci, hucre bazli CSV + log):
- 3.0 km hucreleri H1/H3'ten hazir okunur (MTT yeniden kosulmaz).
- Her yeni hucre outputs/tables/karar_h_cells/cell_{buf}_{mah}_{wsrc}.csv dosyasina yazilir.
- Cikti: outputs/tables/karar_h2_tampon_duyarlilik.csv
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import geometry_mask

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"
CELL_DIR = TAB_DIR / "karar_h_cells"

_spec22 = importlib.util.spec_from_file_location("m22", ROOT / "scripts" / "22_mtt_kosu.py")
m22 = importlib.util.module_from_spec(_spec22)
assert _spec22.loader is not None
_spec22.loader.exec_module(m22)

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
T0S = list(range(15, 95, 5))


def run_cell_wrap(task: dict) -> str:
    return m56g.run_cell(task)


def ensure_buffer_points(buf_m: float) -> Path:
    out_csv = TAB_DIR / f"karar_h2_noktalar_{int(buf_m)}m.csv"
    if out_csv.exists():
        return out_csv

    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv")
    mah_gdf = gpd.read_file(PROC_DIR / "study_areas.gpkg", layer="mahalleler").to_crs("EPSG:5253")

    ctx_cache = {a: m22.prepare_area_context(a) for a in ["bornova_yakakoy", "buca"]}
    rng = np.random.default_rng(42)
    pts_rows = []
    for mah in MAHS:
        area = str(mat_f[mat_f["mahalle"] == mah]["area"].iloc[0])
        ctx = ctx_cache[area]
        tr, (rows, cols) = ctx["transform"], ctx["shape"]
        bmask = ctx["burn_by_set"]["dusuk"]
        mpoly = mah_gdf[mah_gdf["name"] == MAH_GPKG_NAME[mah]].geometry.iloc[0].buffer(buf_m)
        buf_mask = ~geometry_mask([mpoly], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
        cand_mask = bmask & buf_mask

        existing = ign_f[ign_f["mahalle"] == mah].copy()
        used_rc = set()
        for r in existing.itertuples(index=False):
            rr, cc = int(r.row), int(r.col)
            if buf_mask[rr, cc]:
                used_rc.add((rr, cc))
                pts_rows.append({
                    "mahalle": mah, "area": area, "ign_id": str(r.point_id), "kaynak": "mevcut_S5E_f",
                    "row": rr, "col": cc,
                    "x_5253": float(tr.c + (cc + 0.5) * tr.a),
                    "y_5253": float(tr.f + (rr + 0.5) * tr.e),
                })

        rr_all, cc_all = np.where(cand_mask)
        avail = [(int(r), int(c)) for r, c in zip(rr_all, cc_all) if (int(r), int(c)) not in used_rc]
        need = 100 - len(used_rc)
        chosen_idx = rng.choice(len(avail), size=need, replace=False)
        for j, idx in enumerate(chosen_idx):
            rr, cc = avail[int(idx)]
            pts_rows.append({
                "mahalle": mah, "area": area, "ign_id": f"{mah[:2].upper()}_B{int(buf_m)}_{j+1:03d}",
                "kaynak": f"rastgele_{int(buf_m)}m", "row": rr, "col": cc,
                "x_5253": float(tr.c + (cc + 0.5) * tr.a),
                "y_5253": float(tr.f + (rr + 0.5) * tr.e),
            })
    pd.DataFrame(pts_rows).to_csv(out_csv, index=False)
    return out_csv


def main() -> None:
    t0 = time.perf_counter()
    p15 = ensure_buffer_points(1500.0)
    p50 = ensure_buffer_points(5000.0)

    tasks = []
    for buf_m, pts_csv in [(1500, str(p15)), (5000, str(p50))]:
        for mah in MAHS:
            for wsrc in ["ERA5_P95", "LTBJ_P95"]:
                tasks.append({"buf_m": buf_m, "mahalle": mah, "ruzgar": wsrc, "pts_csv": pts_csv})

    m56g.log_msg(f"H2 basliyor: {len(tasks)} yeni hucre (1.5 ve 5 km), 4 paralel isci...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(run_cell_wrap, tasks):
            m56g.log_msg(res)

    # 1.5, 3.0 ve 5.0 km ozeti
    h2_rows = []
    for buf_m in [1500, 3000, 5000]:
        for mah in MAHS:
            for wsrc in ["ERA5_P95", "LTBJ_P95"]:
                df = pd.read_csv(CELL_DIR / f"cell_{buf_m}_{mah}_{wsrc}.csv")
                for k_val in KS:
                    sub = df[df["k"] == k_val].reset_index(drop=True)
                    mat_ab = sub[[f"AB_{t}" for t in T0S]].to_numpy(dtype=float)
                    thr_mask = mat_ab[:, -1] > 0.0
                    n_tehdit = int(thr_mask.sum())
                    ulasma_pct = 100.0 * n_tehdit / len(sub)
                    if n_tehdit < 10:
                        e5_s = "yetersiz ornek"
                        t5 = float("nan")
                    else:
                        t5, c5 = m56g.threshold_from_matrix(mat_ab[thr_mask], 5.0)
                        e5_s = f">={int(t5)} (sagdan sansurlu)" if c5 else (f"{int(t5)}" if t5 > 0 else "<15")
                    h2_rows.append({
                        "tampon_m": buf_m, "mahalle": mah, "k": k_val, "ruzgar": wsrc,
                        "n_tehdit": n_tehdit, "ulasma_payi_pct": ulasma_pct,
                        "kosullu_esik_ab_5pct": e5_s, "kosullu_esik_ab_5pct_num": t5,
                    })

    df_h2 = pd.DataFrame(h2_rows)
    df_h2.to_csv(TAB_DIR / "karar_h2_tampon_duyarlilik.csv", index=False)
    print("\n=== H2 TAMPON DUYARLILIGI (k=3.0, LTBJ_P95) ===")
    print(df_h2[(df_h2["k"] == 3.0) & (df_h2["ruzgar"] == "LTBJ_P95")].to_string(index=False))
    m56g.log_msg(f"H2 TAMAMLANDI ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
