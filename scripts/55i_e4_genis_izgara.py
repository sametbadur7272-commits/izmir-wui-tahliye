"""GOREV 55 (3. kisim) - E4:
- Genisletilmis izgara: waf in {0.5, 1.0, 1.5, 2.0, 3.0} x k in {0.25, 0.5, 1.0, 1.5, 2.0, 3.0}
- E1a (Menderes 272681): T_obs=72h ve T_firms=38h
- Buca 2025 (EFFIS_Kuzey_1km ve Olduruk_OSM_1km): T_obs=24h ve T_firms=23h
- Ruzgar carpani testi (x1.0, x1.5, x2.0) x waf in {0.5, 1.0} (k=1.5)
Cikti: outputs/tables/dogrulama_izgara_genis.csv
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import geometry_mask
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_GEO = ROOT / "data" / "processed" / "dogrulama_2025"
OUT_TBL = ROOT / "outputs" / "tables"

_spec32 = importlib.util.spec_from_file_location("m32", ROOT / "scripts" / "32_yakakoy_tani_ve_carpan_k.py")
m32 = importlib.util.module_from_spec(_spec32)
assert _spec32.loader is not None
_spec32.loader.exec_module(m32)

_spec34 = importlib.util.spec_from_file_location("m34", ROOT / "scripts" / "34_yakakoy_sekil_ve_47_stres.py")
m34 = importlib.util.module_from_spec(_spec34)
assert _spec34.loader is not None
_spec34.loader.exec_module(m34)

_spec55d = importlib.util.spec_from_file_location("m55d", ROOT / "scripts" / "55d_hazirlik_ve_maliyet.py")
m55d = importlib.util.module_from_spec(_spec55d)
assert _spec55d.loader is not None
_spec55d.loader.exec_module(m55d)

_spec55e = importlib.util.spec_from_file_location("m55e", ROOT / "scripts" / "55e_baslangic_ve_kiyas.py")
m55e = importlib.util.module_from_spec(_spec55e)
assert _spec55e.loader is not None
_spec55e.loader.exec_module(m55e)

WAFS = [0.5, 1.0, 1.5, 2.0, 3.0]
KS = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]


def run_wide_grid(
    olay_tag: str,
    ctx: dict,
    obs_mask: np.ndarray,
    pts_df: pd.DataFrame,
    w_mean: float,
    dir_from: float,
    T_list_h: list[int],
    mr: pd.Series,
) -> list[dict]:
    tr, (rows, cols) = ctx["transform"], ctx["shape"]
    ocx, ocy, oang, _ = m32._shape_metrics(obs_mask, tr)
    ign_nodes = [int(r.row) * cols + int(r.col) for r in pts_df.itertuples(index=False)]

    rows_out = []
    for waf in WAFS:
        csr_g = m34.build_custom_graph(ctx, "dusuk", mr, w_mean, dir_from, waf, use_slope=True)
        t_all = dijkstra(csgraph=csr_g, directed=True, indices=ign_nodes, min_only=False)
        for k in KS:
            for Th in T_list_h:
                T_min = Th * 60.0
                dices, ars, jacs, precs, recs = [], [], [], [], []
                for i in range(len(ign_nodes)):
                    ts = t_all[i].reshape((rows, cols)) / k
                    mod_m = np.isfinite(ts) & (ts <= T_min)
                    met = m55e.compute_metrics(mod_m, obs_mask, tr, ocx, ocy, oang)
                    dices.append(met["dice"])
                    ars.append(met["area_ratio"])
                    jacs.append(met["jaccard"])
                    precs.append(met["precision"])
                    recs.append(met["recall"])
                rows_out.append({
                    "olay": olay_tag,
                    "T_saat": Th,
                    "waf": waf,
                    "k": k,
                    "n_nokta": len(ign_nodes),
                    "dice_med": float(np.median(dices)),
                    "dice_min": float(np.min(dices)),
                    "dice_max": float(np.max(dices)),
                    "area_ratio_med": float(np.median(ars)),
                    "jaccard_med": float(np.median(jacs)),
                    "precision_med": float(np.median(precs)),
                    "recall_med": float(np.median(recs)),
                    "alan_orani_08_125": bool(0.8 <= float(np.median(ars)) <= 1.25),
                })
    return rows_out


def main() -> None:
    t0 = time.perf_counter()
    v3 = pd.read_csv(OUT_TBL / "mtt_kosu_matrisi_v3.csv")
    mr = v3[(v3["mahalle"] == "Zafer") & (v3["period"] == "Gunduz") & (v3["moisture_level"] == "tipik")].iloc[0]

    # Contexts
    ctx_buca = m55e.load_ctx("buca2025")
    tr_b, (rb, cb) = ctx_buca["transform"], ctx_buca["shape"]
    eff_b = gpd.read_file(OUT_GEO / "effis_buca2025.gpkg").to_crs("EPSG:5253")
    obs_b = ~geometry_mask([eff_b.geometry.union_all()], out_shape=(rb, cb), transform=tr_b, invert=False, all_touched=True)
    wb, db = m55d.vector_mean_wind(OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00", 24)

    # Buca noktalari: EFFIS_Kuzey_1km (8) ve Olduruk_OSM_1km (25)
    duy = pd.read_csv(OUT_TBL / "dogrulama_buca_cikis_duyarlilik.csv")
    pts_b_kuzey = duy[duy["grup"] == "EFFIS_Kuzey_1km"].copy()
    pts_b_kuzey["col"] = np.floor((pts_b_kuzey["x_5253"] - tr_b.c) / tr_b.a).astype(int)
    pts_b_kuzey["row"] = np.floor((pts_b_kuzey["y_5253"] - tr_b.f) / tr_b.e).astype(int)
    pts_b_old = pd.read_csv(OUT_TBL / "dogrulama_cikis_noktalari_buca2025_olduruk.csv")

    ctx_mend = m55e.load_ctx("menderes2025")
    tr_m, (rm, cm) = ctx_mend["transform"], ctx_mend["shape"]
    eff_m = gpd.read_file(OUT_GEO / "effis_menderes_seferihisar2025.gpkg").to_crs("EPSG:5253")
    g_m272681 = eff_m[eff_m["id"] == "272681"].geometry.iloc[0]
    obs_m = ~geometry_mask([g_m272681], out_shape=(rm, cm), transform=tr_m, invert=False, all_touched=True)
    wm, dm = m55d.vector_mean_wind(OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00", 24)
    pts_m = pd.read_csv(OUT_TBL / "dogrulama_cikis_noktalari_menderes2025.csv")

    all_rows = []
    all_rows.extend(run_wide_grid("Buca_Kuzey_1km", ctx_buca, obs_b, pts_b_kuzey, wb, db, [24, 23], mr))
    all_rows.extend(run_wide_grid("Buca_Olduruk_OSM", ctx_buca, obs_b, pts_b_old, wb, db, [24, 23], mr))
    all_rows.extend(run_wide_grid("Menderes_272681", ctx_mend, obs_m, pts_m, wm, dm, [72, 38], mr))

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_TBL / "dogrulama_izgara_genis.csv", index=False)

    print(f"\n=== E4 GENIS IZGARA OZETI (sure={time.perf_counter()-t0:.1f}s) ===")
    for (olay, Th), grp in df.groupby(["olay", "T_saat"], sort=False):
        best = grp.loc[grp["dice_med"].idxmax()]
        on_bound = (best["waf"] in (min(WAFS), max(WAFS))) or (best["k"] in (min(KS), max(KS)))
        print(f"  {olay} (T={Th}h): en iyi waf={best['waf']}, k={best['k']} -> Dice={best['dice_med']:.3f}, area={best['area_ratio_med']:.3f}, sinirda={on_bound}")

    # Ruzgar carpani testi: x1.0, x1.5, x2.0 x waf in {0.5, 1.0} (k=1.5)
    print("\n=== E4 RUZGAR CARPANI TESTI (k=1.5) ===")
    for lbl, ctx, obs, pts, w0, d0, Th in [
        ("Buca_Kuzey_1km", ctx_buca, obs_b, pts_b_kuzey, wb, db, 24),
        ("Menderes_272681", ctx_mend, obs_m, pts_m, wm, dm, 38),
    ]:
        tr, (rows, cols) = ctx["transform"], ctx["shape"]
        ocx, ocy, oang, _ = m32._shape_metrics(obs, tr)
        ign_nodes = [int(r.row) * cols + int(r.col) for r in pts.itertuples(index=False)]
        T_min = Th * 60.0
        for mult in [1.0, 1.5, 2.0]:
            for waf in [0.5, 1.0]:
                csr_g = m34.build_custom_graph(ctx, "dusuk", mr, w0 * mult, d0, waf, use_slope=True)
                t_all = dijkstra(csgraph=csr_g, directed=True, indices=ign_nodes, min_only=False)
                dices, ars = [], []
                for i in range(len(ign_nodes)):
                    ts = t_all[i].reshape((rows, cols)) / 1.5
                    met = m55e.compute_metrics(np.isfinite(ts) & (ts <= T_min), obs, tr, ocx, ocy, oang)
                    dices.append(met["dice"]); ars.append(met["area_ratio"])
                print(f"  {lbl} (T={Th}h) | wind x{mult} ({w0*mult:.1f} km/h), waf={waf}: Dice={np.median(dices):.3f}, area={np.median(ars):.3f}")


if __name__ == "__main__":
    main()
