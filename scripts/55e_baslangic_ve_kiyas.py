"""GOREV 55 (2. kisim) - D3, D4, D5:
- Baslangic kosusu: waf=1.00, k=1.5, T={12, 24, 48, 72} saat
- D4 metrikleri (medyan [min-maks])
- D5 kiyas modelleri: (a) 2:1 ruzgar yonlu elips, (b) ayni alanli daire
Cikti: outputs/tables/dogrulama_baslangic_metrikleri.csv
"""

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
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_GEO = ROOT / "data" / "processed" / "dogrulama_2025"
MTT_OUT = OUT_GEO / "mtt"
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

BURNABLE_CODES = {101, 102, 145, 147, 165, 188}


def load_ctx(event_key: str) -> dict:
    with rasterio.open(MTT_OUT / f"fuel_dusuk_20m_{event_key}.tif") as s:
        fuel = s.read(1)
        tr = s.transform
        shape = fuel.shape
    with rasterio.open(MTT_OUT / f"slope_deg_20m_{event_key}.tif") as s:
        slope = s.read(1)
    with rasterio.open(MTT_OUT / f"aspect_deg_20m_{event_key}.tif") as s:
        aspect = s.read(1)
    valid_dem = np.isfinite(slope) & np.isfinite(aspect)
    burn_mask = np.isin(fuel, list(BURNABLE_CODES)) & valid_dem
    return {
        "shape": shape,
        "transform": tr,
        "fuels": {"dusuk": fuel},
        "slope": slope,
        "aspect": aspect,
        "valid_dem": valid_dem,
        "burn_mask": burn_mask,
    }


def prepare_firms_points(firms_csv: Path, fire_start_trt: str, tr: rasterio.Affine, shape: tuple[int, int]) -> pd.DataFrame:
    df = pd.read_csv(firms_csv)
    df["dt_trt"] = pd.to_datetime(df["datetime_trt"])
    sub = df[df["in_effis"] & (df["dt_trt"] >= pd.Timestamp(fire_start_trt))].copy()
    sub["t_obs_min"] = (sub["dt_trt"] - pd.Timestamp(fire_start_trt)).dt.total_seconds() / 60.0
    gdf = gpd.GeoDataFrame(sub, geometry=gpd.points_from_xy(sub["longitude"], sub["latitude"]), crs="EPSG:4326").to_crs("EPSG:5253")
    rows, cols = shape
    xs = gdf.geometry.x.to_numpy()
    ys = gdf.geometry.y.to_numpy()
    cc = np.floor((xs - tr.c) / tr.a).astype(int)
    rr = np.floor((ys - tr.f) / tr.e).astype(int)
    valid = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
    gdf = gdf[valid].copy()
    gdf["row"] = rr[valid]
    gdf["col"] = cc[valid]
    gdf["x_5253"] = xs[valid]
    gdf["y_5253"] = ys[valid]
    return gdf


def compute_metrics(
    mod_mask: np.ndarray,
    obs_mask: np.ndarray,
    tr: rasterio.Affine,
    obs_cx: float,
    obs_cy: float,
    obs_ang: float,
    ts_arr: np.ndarray | None = None,
    firms_df: pd.DataFrame | None = None,
    T_min: float | None = None,
) -> dict:
    px_ha = 0.04
    n_m = int(np.sum(mod_mask))
    n_o = int(np.sum(obs_mask))
    inter = int(np.sum(mod_mask & obs_mask))
    union = int(np.sum(mod_mask | obs_mask))

    area_mod_ha = n_m * px_ha
    area_obs_ha = n_o * px_ha
    area_ratio = area_mod_ha / area_obs_ha if area_obs_ha else 0.0
    dice = (2.0 * inter) / (n_m + n_o) if (n_m + n_o) else 0.0
    jaccard = inter / union if union else 0.0
    precision = inter / n_m if n_m else 0.0
    recall = inter / n_o if n_o else 0.0

    mcx, mcy, mang, mlw = m32._shape_metrics(mod_mask, tr)
    if np.isfinite(mcx) and np.isfinite(obs_cx):
        centroid_shift_m = float(math.hypot(mcx - obs_cx, mcy - obs_cy))
    else:
        centroid_shift_m = float("nan")
    if np.isfinite(mang) and np.isfinite(obs_ang):
        d_ang = abs(mang - obs_ang)
        axis_diff_deg = float(min(d_ang, 180.0 - d_ang))
    else:
        axis_diff_deg = float("nan")

    rho = float("nan")
    pval = float("nan")
    n_firms_used = 0
    if ts_arr is not None and firms_df is not None and len(firms_df) >= 3:
        rr = firms_df["row"].to_numpy()
        cc = firms_df["col"].to_numpy()
        t_mod = ts_arr[rr, cc]
        if T_min is not None:
            ok = np.isfinite(t_mod) & (t_mod <= T_min)
        else:
            ok = np.isfinite(t_mod)
        n_firms_used = int(np.sum(ok))
        if n_firms_used >= 5 and np.std(t_mod[ok]) > 0 and np.std(firms_df["t_obs_min"].to_numpy()[ok]) > 0:
            res = spearmanr(t_mod[ok], firms_df["t_obs_min"].to_numpy()[ok])
            rho = float(res.statistic)
            pval = float(res.pvalue)

    return {
        "area_mod_ha": area_mod_ha,
        "area_effis_ha": area_obs_ha,
        "area_ratio": area_ratio,
        "dice": dice,
        "jaccard": jaccard,
        "precision": precision,
        "recall": recall,
        "centroid_shift_m": centroid_shift_m,
        "axis_diff_deg": axis_diff_deg,
        "spearman_rho": rho,
        "spearman_p": pval,
        "n_firms_used": n_firms_used,
    }


def benchmark_masks(
    ctx: dict,
    ign_row: pd.Series,
    effis_area_m2: float,
    wind_from_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(a) 2:1 ruzgar yonlu elips ve (b) daire maskeleri + kaba siralama icin mesafe alanlari."""
    rows, cols = ctx["shape"]
    tr = ctx["transform"]
    x0, y0 = float(ign_row["x_5253"]), float(ign_row["y_5253"])

    cc_g, rr_g = np.meshgrid(np.arange(cols), np.arange(rows))
    xs = tr.c + (cc_g + 0.5) * tr.a
    ys = tr.f + (rr_g + 0.5) * tr.e
    dx = xs - x0
    dy = ys - y0

    # (b) Daire
    r_circ = math.sqrt(effis_area_m2 / math.pi)
    dist_circ = np.hypot(dx, dy)
    circ_mask = dist_circ <= r_circ

    # (a) 2:1 Elips (ruzgar yonunde, atesleme ruzgarustu odakta)
    # Ruzgar esis yonu (from_deg) -> yayilma yonu (to_deg = (from_deg + 180) % 360)
    dir_to_rad = math.radians((wind_from_deg + 180.0) % 360.0)
    ux, uy = math.sin(dir_to_rad), math.cos(dir_to_rad)  # birim vektor (dogu, kuzey)
    vx, vy = uy, -ux  # dik vektor

    b = math.sqrt(effis_area_m2 / (2.0 * math.pi))
    a = 2.0 * b
    c_foc = math.sqrt(a * a - b * b)
    # Elips merkezi: x0 + c_foc * u
    dx_e = xs - (x0 + c_foc * ux)
    dy_e = ys - (y0 + c_foc * uy)
    proj_u = dx_e * ux + dy_e * uy
    proj_v = dx_e * vx + dy_e * vy
    ell_norm = np.sqrt((proj_u / a) ** 2 + (proj_v / b) ** 2)
    ell_mask = ell_norm <= 1.0

    # Ateslemeden eliptik/dairesel mesafe (Spearman kaba siralamasi icin)
    return ell_mask, ell_norm, circ_mask, dist_circ


def run_event_baseline(
    event_label: str,
    event_key: str,
    effis_path: Path,
    firms_csv: Path,
    weather_csv: Path,
    fire_start_trt: str,
    T_hours_list: list[int],
    T_main_h: int,
    mr: pd.Series,
) -> list[dict]:
    ctx = load_ctx(event_key)
    tr, (rows, cols) = ctx["transform"], ctx["shape"]

    eff = gpd.read_file(effis_path).to_crs("EPSG:5253")
    eff_u = eff.geometry.union_all()
    obs_mask = ~geometry_mask([eff_u], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
    obs_cx, obs_cy, obs_ang, obs_lw = m32._shape_metrics(obs_mask, tr)
    effis_area_m2 = float(obs_mask.sum()) * 400.0

    w_mean, dir_from = m55d.vector_mean_wind(weather_csv, fire_start_trt[:16], 24)
    pts = pd.read_csv(OUT_TBL / f"dogrulama_cikis_noktalari_{event_key}.csv")
    firms_df = prepare_firms_points(firms_csv, fire_start_trt, tr, (rows, cols))

    print(f"\n=== {event_label} BASLANGIC KOSUSU (waf=1.00, k=1.5) ===")
    print(f"EFFIS grid alani={effis_area_m2/1e4:.1f} ha, ana_eksen={obs_ang:.1f} deg, L/W={obs_lw:.2f}, FIRMS={len(firms_df)} nokta")

    csr_g = m34.build_custom_graph(ctx, "dusuk", mr, w_mean, dir_from, 1.00, use_slope=True)
    ign_nodes = [int(r.row) * cols + int(r.col) for r in pts.itertuples(index=False)]
    t_all = dijkstra(csgraph=csr_g, directed=True, indices=ign_nodes, min_only=False)

    out_rows = []
    for i, r in pts.iterrows():
        t_k1 = t_all[i].reshape((rows, cols))
        ts = t_k1 / 1.5
        for Th in T_hours_list:
            T_min = Th * 60.0
            mod_m = np.isfinite(ts) & (ts <= T_min)
            m = compute_metrics(mod_m, obs_mask, tr, obs_cx, obs_cy, obs_ang, ts, firms_df, T_min)
            out_rows.append({"olay": event_label, "model": f"MTT_T{Th}h", "T_saat": Th, "waf": 1.00, "k": 1.5, "ign_id": r["id"], **m})

        # D5 Kiyas modelleri
        ell_m, ell_d, circ_m, circ_d = benchmark_masks(ctx, r, effis_area_m2, dir_from)
        m_ell = compute_metrics(ell_m, obs_mask, tr, obs_cx, obs_cy, obs_ang, ell_d, firms_df, None)
        out_rows.append({"olay": event_label, "model": "Kiyas_Elips_2_1", "T_saat": T_main_h, "waf": np.nan, "k": np.nan, "ign_id": r["id"], **m_ell})
        m_circ = compute_metrics(circ_m, obs_mask, tr, obs_cx, obs_cy, obs_ang, circ_d, firms_df, None)
        out_rows.append({"olay": event_label, "model": "Kiyas_Daire", "T_saat": T_main_h, "waf": np.nan, "k": np.nan, "ign_id": r["id"], **m_circ})

    return out_rows


def print_summary(df: pd.DataFrame) -> None:
    cols_m = ["area_ratio", "dice", "jaccard", "precision", "recall", "centroid_shift_m", "axis_diff_deg", "spearman_rho"]
    print("\n=== D3 & D5 OZET (MEDYAN [MIN - MAKS]) ===")
    for (olay, model), grp in df.groupby(["olay", "model"], sort=False):
        parts = [f"{olay} | {model} (n={len(grp)})"]
        for c in cols_m:
            v = grp[c].dropna()
            if len(v) == 0:
                parts.append(f"{c}=NaN")
            else:
                parts.append(f"{c}={v.median():.3f} [{v.min():.3f}-{v.max():.3f}]")
        print("  " + " | ".join(parts))


def main() -> None:
    v3 = pd.read_csv(OUT_TBL / "mtt_kosu_matrisi_v3.csv")
    mr = v3[(v3["mahalle"] == "Zafer") & (v3["period"] == "Gunduz") & (v3["moisture_level"] == "tipik")].iloc[0]

    rows = []
    rows.extend(run_event_baseline(
        "Buca 2025", "buca2025",
        OUT_GEO / "effis_buca2025.gpkg",
        OUT_TBL / "firms_buca2025.csv",
        OUT_TBL / "hava_buca2025.csv",
        "2025-07-03 16:00:00",
        [12, 24, 48, 72], 24, mr,
    ))
    rows.extend(run_event_baseline(
        "Menderes-Seferihisar 2025", "menderes2025",
        OUT_GEO / "effis_menderes_seferihisar2025.gpkg",
        OUT_TBL / "firms_menderes_seferihisar2025.csv",
        OUT_TBL / "hava_menderes2025.csv",
        "2025-06-29 13:00:00",
        [12, 24, 48, 72], 72, mr,
    ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_TBL / "dogrulama_baslangic_metrikleri.csv", index=False)
    print_summary(df)


if __name__ == "__main__":
    main()
