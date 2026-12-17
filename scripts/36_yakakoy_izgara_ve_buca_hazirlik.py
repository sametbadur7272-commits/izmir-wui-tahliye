"""4.9-Final-1 & 2: Yakaköy waf x k (4x4) ızgarası + Buca Olduruk araması ve K=5 aday (KOŞU YOK)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from scipy.ndimage import binary_dilation
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TAB_DIR = ROOT / "outputs" / "tables"
VAL_DIR = ROOT / "data" / "processed" / "validation_2025"

_spec22 = importlib.util.spec_from_file_location("m22", ROOT / "scripts" / "22_mtt_kosu.py")
m22 = importlib.util.module_from_spec(_spec22)
assert _spec22.loader is not None
_spec22.loader.exec_module(m22)

_spec32 = importlib.util.spec_from_file_location("m32", ROOT / "scripts" / "32_yakakoy_tani_ve_carpan_k.py")
m32 = importlib.util.module_from_spec(_spec32)
assert _spec32.loader is not None
_spec32.loader.exec_module(m32)

_spec34 = importlib.util.spec_from_file_location("m34", ROOT / "scripts" / "34_yakakoy_sekil_ve_47_stres.py")
m34 = importlib.util.module_from_spec(_spec34)
assert _spec34.loader is not None
_spec34.loader.exec_module(m34)


def run_yakakoy_grid() -> None:
    ctx = m22.prepare_area_context("bornova_yakakoy")
    tr, (rows, cols) = ctx["transform"], ctx["shape"]
    bmask = ctx["burn_by_set"]["dusuk"]
    eff_gdf = gpd.read_file(VAL_DIR / "effis_yakakoy_2025.geojson")
    eff_union = eff_gdf.geometry.union_all()
    eff_mask = ~geometry_mask([eff_union], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
    eff_burn = eff_mask & bmask
    eff_ha = float(eff_union.area) / 1e4
    target_px = int(round(eff_ha / 0.04))

    pts_df = pd.read_csv(VAL_DIR / "yakakoy_2025_aday_noktalar.csv")
    era_df = pd.read_csv(VAL_DIR / "era5_yakakoy_20250627.csv")
    win = era_df.iloc[9:18]
    spd_mean_kmh = float(win["u10_kmh"].mean())
    dir_mean_deg = (math.degrees(math.atan2(-float(win["u10"].mean()), -float(win["v10"].mean())))) % 360.0

    v3 = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_v3.csv")
    yk_moist = v3[(v3["mahalle"] == "Yakaköy") & (v3["period"] == "Gunduz")][
        ["moisture_level", "mc1_pct", "mc10_pct", "mc100_pct", "m_herb_pct", "m_wood_pct"]
    ].drop_duplicates().set_index("moisture_level")

    mr = yk_moist.loc["kuru"]
    grid_rows = []
    for waf in [0.15, 0.30, 0.50, 1.00]:
        csr_g = m34.build_custom_graph(ctx, "yuksek", mr, spd_mean_kmh, dir_mean_deg, waf, use_slope=True)
        t_arrays = [
            dijkstra(csgraph=csr_g, directed=True, indices=[int(pr.row) * cols + int(pr.col)], min_only=True).reshape((rows, cols))
            for pr in pts_df.itertuples(index=False)
        ]
        # Şekil metrikleri (k'dan bağımsız, alan eşlemeli)
        ious, angs, lws, t_matches_k1 = [], [], [], []
        for t_arr in t_arrays:
            fin_t = np.sort(t_arr[np.isfinite(t_arr)])
            tm = float(fin_t[target_px - 1])
            t_matches_k1.append(tm)
            mod_m = np.isfinite(t_arr) & (t_arr <= tm)
            iou, _, _, _ = m32._iou_metrics(mod_m, eff_burn)
            _, _, mang, mlw = m32._shape_metrics(mod_m, tr)
            ious.append(iou)
            angs.append(mang)
            lws.append(mlw)

        for k in [1, 2, 3, 4]:
            a180, a240, d180, d240 = [], [], [], []
            for pr, t_arr in zip(pts_df.itertuples(index=False), t_arrays):
                ts = t_arr / float(k)
                for T_chk, alst, dlst in [(180.0, a180, d180), (240.0, a240, d240)]:
                    rr_m, cc_m = np.where(np.isfinite(ts) & (ts <= T_chk))
                    alst.append(len(rr_m) * 0.04)
                    if len(rr_m):
                        xs_m = tr.c + (cc_m + 0.5) * tr.a
                        ys_m = tr.f + (rr_m + 0.5) * tr.e
                        dlst.append(float(np.max(np.hypot(xs_m - pr.x_5253, ys_m - pr.y_5253))) / 1000.0)
                    else:
                        dlst.append(0.0)
            grid_rows.append({
                "waf": waf, "k": k,
                "T180_ha": round(float(np.median(a180)), 1),
                "T240_ha": round(float(np.median(a240)), 1),
                "T180_km": round(float(np.median(d180)), 2),
                "T240_km": round(float(np.median(d240)), 2),
                "T_match_dk": round(float(np.median(t_matches_k1)) / float(k), 1),
                "IoU_match": round(float(np.median(ious)), 3),
                "ana_eksen_deg": round(float(np.median(angs)), 1),
                "L_W": round(float(np.median(lws)), 2),
            })

    gdf_res = pd.DataFrame(grid_rows)
    # Bileşik sıralama skoru: |T240_km - 1.7|/1.7 + |T240_ha - 193.1|/193.1 + (1 - IoU_match)
    gdf_res["birlesik_hata"] = (
        (gdf_res["T240_km"] - 1.7).abs() / 1.7
        + (gdf_res["T240_ha"] - 193.1).abs() / 193.1
        + (1.0 - gdf_res["IoU_match"])
    ).round(3)
    gdf_res.to_csv(TAB_DIR / "yakakoy_2025_waf_k_izgara_n.csv", index=False)
    print("=== 1) YAKAKÖY waf x k IZGARASI (yuksek_kuru, 5 NOKTA MEDYAN) ===")
    print(gdf_res.to_string(index=False))
    print("\n--- En iyi 2 kombinasyon (birlesik_hata en küçük) + baz model (waf=0.15, k=1) ---")
    top2 = gdf_res.nsmallest(2, "birlesik_hata")
    base = gdf_res[(gdf_res["waf"] == 0.15) & (gdf_res["k"] == 1)]
    print(pd.concat([base, top2]).drop_duplicates().to_string(index=False))


def prepare_buca_candidates() -> None:
    # Olduruk mevkii lokal veri kontrolü
    print("\n=== 2) BUCA OLDURUK ARAMASI ===")
    found = []
    for gpkg_p, lyr in [
        (ROOT / "data/processed/buildings_buca.gpkg", "buildings"),
        (ROOT / "data/processed/roads_buca.gpkg", "edges"),
    ]:
        g = gpd.read_file(gpkg_p, layer=lyr)
        for col in g.columns:
            if g[col].dtype == object:
                m = g[col].astype(str).str.contains("olduruk", case=False, na=False)
                if m.any():
                    found.append((gpkg_p.name, col, int(m.sum())))
    print("  Lokal Buca GPKG içinde 'Olduruk':", found if found else "bulunamadı")

    # 3c kuralı ile K=5 aday nokta (Zafer Mahallesi ∩ EFFIS ∩ yanabilir ∩ <=100m yerleşim ∩ kuzey/KD y>=P60, >=300m ayrık, seed=42)
    ctx_b = m22.prepare_area_context("buca")
    tr, (rows, cols) = ctx_b["transform"], ctx_b["shape"]
    bmask = ctx_b["burn_by_set"]["dusuk"]

    eff_b = gpd.read_file(VAL_DIR / "effis_buca_2025.geojson")
    # Ana 2-4 Temmuz poligonu (id=273500)
    eff_main = eff_b[eff_b["id"] == 273500].geometry.union_all()
    mah_gdf = gpd.read_file(ROOT / "data/processed/study_areas.gpkg", layer="mahalleler")
    zf_poly = mah_gdf[mah_gdf["target_name"] == "Zafer"].geometry.iloc[0]

    inter_poly = eff_main.intersection(zf_poly)
    inter_mask = ~geometry_mask([inter_poly], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)

    # Yerleşim arayüzü (91 NB1'e <=100 m -> 5 piksel = 100 m)
    urb_mask = ctx_b["fuels"]["dusuk"] == 91
    urb_100 = binary_dilation(urb_mask, iterations=5)

    cand_mask = inter_mask & bmask & urb_100
    cr, cc = np.where(cand_mask)
    cx = tr.c + (cc + 0.5) * tr.a
    cy = tr.f + (cr + 0.5) * tr.e

    y_p60 = float(np.percentile(cy, 60))
    north_idx = np.where(cy >= y_p60)[0]

    rng = np.random.default_rng(42)
    perm = rng.permutation(north_idx)
    picked = []
    for idx in perm:
        px, py = float(cx[idx]), float(cy[idx])
        if all(math.hypot(px - sx, py - sy) >= 300.0 for _, _, _, sx, sy in picked):
            picked.append((f"BC25_P{len(picked)+1}", int(cr[idx]), int(cc[idx]), px, py))
        if len(picked) == 5:
            break

    df_b = pd.DataFrame(picked, columns=["point_id", "row", "col", "x_5253", "y_5253"])
    df_b.to_csv(VAL_DIR / "buca_2025_aday_noktalar.csv", index=False)
    print(f"  K=5 aday havuzu (Zafer ∩ EFFIS ∩ yanabilir ∩ <=100m yerleşim): {len(cr)} piksel (y>=P60: {len(north_idx)})")
    print(df_b.to_string(index=False))


def main() -> None:
    run_yakakoy_grid()
    prepare_buca_candidates()


if __name__ == "__main__":
    main()
