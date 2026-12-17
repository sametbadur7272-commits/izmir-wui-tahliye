"""Task 1: 4-komşuluk vs 8-komşuluk kontrolleri (a, b) ve ZF_S1B_1/ZF_S1B_3 yenileme (32 koşu, c)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import geometry_mask
from scipy.ndimage import label
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TAB_DIR = ROOT / "outputs" / "tables"
MTT_DIR = ROOT / "data" / "processed" / "mtt"
RASTER_OUT_DIR = ROOT / "outputs" / "mtt_rasters" / "tam_i"

_spec22 = importlib.util.spec_from_file_location("m22", ROOT / "scripts" / "22_mtt_kosu.py")
m22 = importlib.util.module_from_spec(_spec22)
assert _spec22.loader is not None
_spec22.loader.exec_module(m22)

_spec28 = importlib.util.spec_from_file_location("m28", ROOT / "scripts" / "28_s1b_kosu_ve_analiz_i.py")
m28 = importlib.util.module_from_spec(_spec28)
assert _spec28.loader is not None
_spec28.loader.exec_module(m28)


def main() -> None:
    ctx_by = m22.prepare_area_context("bornova_yakakoy")
    ctx_bc = m22.prepare_area_context("buca")
    ctxs = {"bornova_yakakoy": ctx_by, "buca": ctx_bc}

    # 1a) S5 eşit mesafe bantları (100m, 300m, 135-225°): 4-conn vs 8-conn
    print("=== 1a) S5E ADAY PİKSELLERİ: 4-KOMŞULUK vs 8-KOMŞULUK ===")
    for area, ctx in ctxs.items():
        arr_fd, arr_fy = ctx["fuels"]["dusuk"], ctx["fuels"]["yuksek"]
        tr, (rows, cols) = ctx["transform"], ctx["shape"]
        minx, miny, maxx, maxy = ctx["bounds"]
        forest_both = (arr_fd == 188) & (arr_fy == 165) & ctx["valid_dem"]
        fr, fc = np.where(forest_both)
        fx, fy = tr.c + (fc + 0.5) * tr.a, tr.f + (fr + 0.5) * tr.e
        d_brd = np.minimum(np.minimum(fx - minx, maxx - fx), np.minimum(fy - miny, maxy - fy))
        eok = d_brd >= 500.0
        fr, fc, fx, fy = fr[eok], fc[eok], fx[eok], fy[eok]

        bmask = ctx["burn_by_set"]["dusuk"]
        lbl4, _ = label(bmask)
        lbl8, _ = label(bmask, structure=np.ones((3, 3), dtype=int))

        for mah, cpoly in ctx["cores_by_mah"].items():
            cmask = ~geometry_mask([cpoly], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
            cr, cc = np.where(cmask)
            cx_p, cy_p = tr.c + (cc + 0.5) * tr.a, tr.f + (cr + 0.5) * tr.e
            tree = cKDTree(np.column_stack([cx_p, cy_p]))
            d_min, idx_min = tree.query(np.column_stack([fx, fy]))
            az = (np.degrees(np.arctan2(cx_p[idx_min] - fx, cy_p[idx_min] - fy))) % 360.0
            dok = (az >= 135.0) & (az <= 225.0)

            cp30 = ctx["core_pix"]["dusuk"][mah][30.0]
            c4 = set(lbl4[cp30[0], cp30[1]]) - {0}
            c8 = set(lbl8[cp30[0], cp30[1]]) - {0}

            for bname, dlo, dhi in [("100m", 80.0, 120.0), ("300m", 280.0, 320.0)]:
                m = dok & (d_min >= dlo) & (d_min <= dhi)
                n_tot = int(m.sum())
                b4 = int(np.isin(lbl4[fr[m], fc[m]], list(c4)).sum())
                b8 = int(np.isin(lbl8[fr[m], fc[m]], list(c8)).sum())
                print(f"  {mah:10s} {bname}: toplam={n_tot:4d} | 4conn_bagli={b4:4d} (degil={n_tot-b4:2d}) | 8conn_bagli={b8:4d} (degil={n_tot-b8:2d})")

    # 1b) e, f, h setlerinde 4-conn vs 8-conn farkı
    print("\n=== 1b) e (v3), f (S5E), h (S1B_oneri) SETLERİNDE 4-CONN vs 8-CONN FARKI ===")
    for tag, fn in [
        ("e (atesleme_noktalari_v3.csv)", "atesleme_noktalari_v3.csv"),
        ("f (atesleme_s5_esit_f.csv)", "atesleme_s5_esit_f.csv"),
        ("h (atesleme_s1_bagli_oneri_h.csv)", "atesleme_s1_bagli_oneri_h.csv"),
    ]:
        df = pd.read_csv(TAB_DIR / fn)
        diffs = []
        for _, r in df.iterrows():
            ctx = ctxs[str(r["area"])]
            tr = ctx["transform"]
            if "row" in df.columns and pd.notna(r.get("row")):
                rr, cc = int(r["row"]), int(r["col"])
            else:
                rr, cc = rasterio.transform.rowcol(tr, float(r["x_5253"]), float(r["y_5253"]))
            bmask = ctx["burn_by_set"]["dusuk"]
            lbl4, _ = label(bmask)
            lbl8, _ = label(bmask, structure=np.ones((3, 3), dtype=int))
            cp30 = ctx["core_pix"]["dusuk"][str(r["mahalle"])][30.0]
            in4 = lbl4[rr, cc] in (set(lbl4[cp30[0], cp30[1]]) - {0})
            in8 = lbl8[rr, cc] in (set(lbl8[cp30[0], cp30[1]]) - {0})
            if in4 != in8:
                diffs.append((r["point_id"], in4, in8))
        print(f"  {tag}: farkli_nokta={len(diffs)} -> {diffs}")

    # 1c) ZF_S1B_1 ve ZF_S1B_3 yerine 4-komşulu bağlı 2 yeni nokta seç
    ign_i = pd.read_csv(TAB_DIR / "atesleme_s1_bagli_i.csv")
    zf2 = ign_i[ign_i["point_id"] == "ZF_S1B_2"].iloc[0]
    zf2_xy = (float(zf2["x_5253"]), float(zf2["y_5253"]))

    arr_fd, arr_fy = ctx_bc["fuels"]["dusuk"], ctx_bc["fuels"]["yuksek"]
    tr, (rows, cols) = ctx_bc["transform"], ctx_bc["shape"]
    minx, miny, maxx, maxy = ctx_bc["bounds"]
    forest_both = (arr_fd == 188) & (arr_fy == 165) & ctx_bc["valid_dem"]
    lbl4_bc, _ = label(ctx_bc["burn_by_set"]["dusuk"])
    cp30_zf = ctx_bc["core_pix"]["dusuk"]["Zafer"][30.0]
    c4_zf = set(lbl4_bc[cp30_zf[0], cp30_zf[1]]) - {0}

    fr, fc = np.where(forest_both)
    fx, fy = tr.c + (fc + 0.5) * tr.a, tr.f + (fr + 0.5) * tr.e
    d_brd = np.minimum(np.minimum(fx - minx, maxx - fx), np.minimum(fy - miny, maxy - fy))
    eok = d_brd >= 500.0
    fr, fc, fx, fy = fr[eok], fc[eok], fx[eok], fy[eok]

    cpoly_zf = ctx_bc["cores_by_mah"]["Zafer"]
    cx, cy = cpoly_zf.centroid.x, cpoly_zf.centroid.y
    d_core = shapely.distance(cpoly_zf, shapely.points(fx, fy))
    az = (np.degrees(np.arctan2(fx - cx, fy - cy))) % 360.0
    conn4 = np.isin(lbl4_bc[fr, fc], list(c4_zf))
    cand_idx = np.where(conn4 & ((az >= 315.0) | (az <= 45.0)) & (d_core >= 300.0) & (d_core <= 1500.0))[0]

    rng = np.random.default_rng(42)
    perm = rng.permutation(cand_idx)
    picked = [zf2_xy]
    new_pts = []
    for idx in perm:
        px, py = float(fx[idx]), float(fy[idx])
        if all(math.hypot(px - sx, py - sy) >= 300.0 for sx, sy in picked):
            picked.append((px, py))
            new_pts.append((idx, int(fr[idx]), int(fc[idx]), px, py, float(d_core[idx]), float(az[idx])))
        if len(new_pts) == 2:
            break

    print(f"\n=== 1c) ZAFER 4-CONN ADAY={len(cand_idx)}, YENİ SEÇİLEN 2 NOKTA ===")
    for pid, np_t in zip(["ZF_S1B_1", "ZF_S1B_3"], new_pts):
        _, rr, cc, px, py, dc, azd = np_t
        print(f"  {pid}: row={rr}, col={cc}, x={px:.1f}, y={py:.1f}, dist_core_m={dc:.1f}, az_deg={azd:.1f}")
        mask_p = ign_i["point_id"] == pid
        ign_i.loc[mask_p, ["row", "col", "x_5253", "y_5253", "dist_core_m", "az_deg"]] = [rr, cc, round(px, 2), round(py, 2), round(dc, 1), round(azd, 1)]
    ign_i.to_csv(TAB_DIR / "atesleme_s1_bagli_i.csv", index=False)

    # Yalnız ZF_S1B_1 ve ZF_S1B_3 için 32 koşuyu yeniden koş (eski satırları _i'den çıkarıp append+resume)
    mat_i = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_i.csv")
    upd_ids = set(mat_i[mat_i["point_id"].isin(["ZF_S1B_1", "ZF_S1B_3"])]["run_id"].astype(str))
    oz_prev = pd.read_csv(TAB_DIR / "mtt_ozet_i.csv")
    rt_prev = pd.read_csv(TAB_DIR / "mtt_rota_varis_i.csv")
    oz_prev[~oz_prev["run_id"].astype(str).isin(upd_ids)].to_csv(TAB_DIR / "mtt_ozet_i.csv", index=False)
    rt_prev[~rt_prev["run_id"].astype(str).isin(upd_ids)].to_csv(TAB_DIR / "mtt_rota_varis_i.csv", index=False)

    m22.run_batch(
        mat_i, ign_i,
        TAB_DIR / "mtt_ozet_i.csv",
        TAB_DIR / "mtt_rota_varis_i.csv",
        RASTER_OUT_DIR,
        horizon_min=720.0,
    )
    m28.analyze_s1b_47_48(ign_i)


if __name__ == "__main__":
    main()
