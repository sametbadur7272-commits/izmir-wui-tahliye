"""GOREV 55 (2. kisim) - D6 & D7:
- D6: waf in {0.25, 0.5, 0.75, 1.0, 1.25, 1.5} x k in {0.5, 1.0, 1.5, 2.0, 3.0}
  Buca (T=24h, 25 nokta) ve Menderes-Seferihisar (T=72h, 9 nokta)
  Cikti: outputs/tables/dogrulama_izgara.csv
- D7: Capraz dogrulama (Menderes en iyi -> Buca; Buca en iyi -> Menderes)
  Cikti: outputs/tables/dogrulama_capraz.csv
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

WAFS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
KS = [0.5, 1.0, 1.5, 2.0, 3.0]


def run_grid_event(
    event_label: str,
    event_key: str,
    effis_path: Path,
    firms_csv: Path,
    weather_csv: Path,
    fire_start_trt: str,
    T_h: int,
    mr: pd.Series,
) -> tuple[pd.DataFrame, tuple[float, float]]:
    t0 = time.perf_counter()
    ctx = m55e.load_ctx(event_key)
    tr, (rows, cols) = ctx["transform"], ctx["shape"]
    eff = gpd.read_file(effis_path).to_crs("EPSG:5253")
    obs_mask = ~geometry_mask([eff.geometry.union_all()], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
    obs_cx, obs_cy, obs_ang, _ = m32._shape_metrics(obs_mask, tr)

    w_mean, dir_from = m55d.vector_mean_wind(weather_csv, fire_start_trt[:16], 24)
    pts = pd.read_csv(OUT_TBL / f"dogrulama_cikis_noktalari_{event_key}.csv")
    firms_df = m55e.prepare_firms_points(firms_csv, fire_start_trt, tr, (rows, cols))
    ign_nodes = [int(r.row) * cols + int(r.col) for r in pts.itertuples(index=False)]
    T_min = T_h * 60.0

    grid_rows = []
    for waf in WAFS:
        csr_g = m34.build_custom_graph(ctx, "dusuk", mr, w_mean, dir_from, waf, use_slope=True)
        t_all = dijkstra(csgraph=csr_g, directed=True, indices=ign_nodes, min_only=False)
        for k in KS:
            per_pt = []
            for i in range(len(ign_nodes)):
                ts = t_all[i].reshape((rows, cols)) / k
                mod_m = np.isfinite(ts) & (ts <= T_min)
                per_pt.append(m55e.compute_metrics(mod_m, obs_mask, tr, obs_cx, obs_cy, obs_ang, ts, firms_df, T_min))
            pdf = pd.DataFrame(per_pt)
            ar_med = float(pdf["area_ratio"].median())
            row = {
                "olay": event_label,
                "T_saat": T_h,
                "waf": waf,
                "k": k,
                "n_nokta": len(ign_nodes),
                "alan_orani_08_125": bool(0.8 <= ar_med <= 1.25),
            }
            for col in ["area_mod_ha", "area_ratio", "dice", "jaccard", "precision", "recall", "centroid_shift_m", "axis_diff_deg", "spearman_rho"]:
                v = pdf[col].dropna()
                row[f"{col}_med"] = float(v.median()) if len(v) else float("nan")
                row[f"{col}_min"] = float(v.min()) if len(v) else float("nan")
                row[f"{col}_max"] = float(v.max()) if len(v) else float("nan")
            grid_rows.append(row)

    gdf = pd.DataFrame(grid_rows)
    best = gdf.loc[gdf["dice_med"].idxmax()]
    elapsed = time.perf_counter() - t0
    print(f"\n=== D6 {event_label} (T={T_h}h, sure={elapsed:.1f}s) ===")
    print(f"En iyi Dice: waf={best['waf']}, k={best['k']} -> Dice={best['dice_med']:.3f}, area_ratio={best['area_ratio_med']:.3f}, Jaccard={best['jaccard_med']:.3f}, Spearman={best['spearman_rho_med']:.3f}")
    within_02 = gdf[gdf["dice_med"] >= best["dice_med"] - 0.02]
    within_05 = gdf[gdf["dice_med"] >= best["dice_med"] - 0.05]
    in_band = gdf[gdf["alan_orani_08_125"]]
    print(f"Dice yuzeyi: max-0.02 icinde {len(within_02)}/30 cift, max-0.05 icinde {len(within_05)}/30 cift; 0.8<=alan_orani<=1.25 icinde {len(in_band)}/30 cift")
    return gdf, (float(best["waf"]), float(best["k"]))


def eval_single_pair(
    event_label: str,
    event_key: str,
    effis_path: Path,
    firms_csv: Path,
    weather_csv: Path,
    fire_start_trt: str,
    T_h: int,
    mr: pd.Series,
    waf: float,
    k: float,
    tag: str,
) -> dict:
    ctx = m55e.load_ctx(event_key)
    tr, (rows, cols) = ctx["transform"], ctx["shape"]
    eff = gpd.read_file(effis_path).to_crs("EPSG:5253")
    obs_mask = ~geometry_mask([eff.geometry.union_all()], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
    obs_cx, obs_cy, obs_ang, _ = m32._shape_metrics(obs_mask, tr)
    w_mean, dir_from = m55d.vector_mean_wind(weather_csv, fire_start_trt[:16], 24)
    pts = pd.read_csv(OUT_TBL / f"dogrulama_cikis_noktalari_{event_key}.csv")
    firms_df = m55e.prepare_firms_points(firms_csv, fire_start_trt, tr, (rows, cols))
    ign_nodes = [int(r.row) * cols + int(r.col) for r in pts.itertuples(index=False)]
    T_min = T_h * 60.0

    csr_g = m34.build_custom_graph(ctx, "dusuk", mr, w_mean, dir_from, waf, use_slope=True)
    t_all = dijkstra(csgraph=csr_g, directed=True, indices=ign_nodes, min_only=False)
    per_pt = []
    for i in range(len(ign_nodes)):
        ts = t_all[i].reshape((rows, cols)) / k
        mod_m = np.isfinite(ts) & (ts <= T_min)
        per_pt.append(m55e.compute_metrics(mod_m, obs_mask, tr, obs_cx, obs_cy, obs_ang, ts, firms_df, T_min))
    pdf = pd.DataFrame(per_pt)
    row = {"olay": event_label, "kosul": tag, "T_saat": T_h, "waf": waf, "k": k}
    for col in ["area_ratio", "dice", "jaccard", "precision", "recall", "centroid_shift_m", "axis_diff_deg", "spearman_rho"]:
        v = pdf[col].dropna()
        row[f"{col}_med"] = float(v.median()) if len(v) else float("nan")
        row[f"{col}_min"] = float(v.min()) if len(v) else float("nan")
        row[f"{col}_max"] = float(v.max()) if len(v) else float("nan")
    return row


def main() -> None:
    v3 = pd.read_csv(OUT_TBL / "mtt_kosu_matrisi_v3.csv")
    mr = v3[(v3["mahalle"] == "Zafer") & (v3["period"] == "Gunduz") & (v3["moisture_level"] == "tipik")].iloc[0]

    g_buca, best_buca = run_grid_event(
        "Buca 2025", "buca2025",
        OUT_GEO / "effis_buca2025.gpkg",
        OUT_TBL / "firms_buca2025.csv",
        OUT_TBL / "hava_buca2025.csv",
        "2025-07-03 16:00:00", 24, mr,
    )
    g_mend, best_mend = run_grid_event(
        "Menderes-Seferihisar 2025", "menderes2025",
        OUT_GEO / "effis_menderes_seferihisar2025.gpkg",
        OUT_TBL / "firms_menderes_seferihisar2025.csv",
        OUT_TBL / "hava_menderes2025.csv",
        "2025-06-29 13:00:00", 72, mr,
    )

    grid_df = pd.concat([g_buca, g_mend], ignore_index=True)
    grid_df.to_csv(OUT_TBL / "dogrulama_izgara.csv", index=False)

    # D7 Capraz dogrulama
    cv_rows = [
        eval_single_pair("Buca 2025", "buca2025", OUT_GEO / "effis_buca2025.gpkg", OUT_TBL / "firms_buca2025.csv", OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00:00", 24, mr, 1.00, 1.5, "Baslangic (1.0, 1.5)"),
        eval_single_pair("Buca 2025", "buca2025", OUT_GEO / "effis_buca2025.gpkg", OUT_TBL / "firms_buca2025.csv", OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00:00", 24, mr, best_buca[0], best_buca[1], f"Buca kalibre ({best_buca[0]}, {best_buca[1]})"),
        eval_single_pair("Buca 2025", "buca2025", OUT_GEO / "effis_buca2025.gpkg", OUT_TBL / "firms_buca2025.csv", OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00:00", 24, mr, best_mend[0], best_mend[1], f"Capraz: Menderes kalibre ({best_mend[0]}, {best_mend[1]})"),
        eval_single_pair("Menderes-Seferihisar 2025", "menderes2025", OUT_GEO / "effis_menderes_seferihisar2025.gpkg", OUT_TBL / "firms_menderes_seferihisar2025.csv", OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00:00", 72, mr, 1.00, 1.5, "Baslangic (1.0, 1.5)"),
        eval_single_pair("Menderes-Seferihisar 2025", "menderes2025", OUT_GEO / "effis_menderes_seferihisar2025.gpkg", OUT_TBL / "firms_menderes_seferihisar2025.csv", OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00:00", 72, mr, best_mend[0], best_mend[1], f"Menderes kalibre ({best_mend[0]}, {best_mend[1]})"),
        eval_single_pair("Menderes-Seferihisar 2025", "menderes2025", OUT_GEO / "effis_menderes_seferihisar2025.gpkg", OUT_TBL / "firms_menderes_seferihisar2025.csv", OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00:00", 72, mr, best_buca[0], best_buca[1], f"Capraz: Buca kalibre ({best_buca[0]}, {best_buca[1]})"),
    ]
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(OUT_TBL / "dogrulama_capraz.csv", index=False)
    print("\n=== D7 CAPRAZ DOGRULAMA ===")
    print(cv_df[["olay", "kosul", "area_ratio_med", "dice_med", "jaccard_med", "precision_med", "recall_med", "spearman_rho_med"]].to_string(index=False))


if __name__ == "__main__":
    main()
