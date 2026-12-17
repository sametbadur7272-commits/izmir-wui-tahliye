"""4.9-Tanı (Parts 1-4): Yakaköy alan eşlemeli IoU, mekânsal tanı (PNG + şekil),
yakıt sınıfı dağılımı ve ROS çarpanı {1, 2, 3, 5} duyarlılığı.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.mtt import _build_directed_edges, compute_elliptical_spread
from src.rothermel import FUEL_MODELS

TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
VAL_DIR = ROOT / "data" / "processed" / "validation_2025"

_spec22 = importlib.util.spec_from_file_location("m22", ROOT / "scripts" / "22_mtt_kosu.py")
m22 = importlib.util.module_from_spec(_spec22)
assert _spec22.loader is not None
_spec22.loader.exec_module(m22)


def _shape_metrics(mask: np.ndarray, tr) -> tuple[float, float, float, float]:
    """Yanmış piksel maskesinden (cx, cy, ana_eksen_deg_0N, L_W_orani) döndürür."""
    rr, cc = np.where(mask)
    if len(rr) < 3:
        return float("nan"), float("nan"), float("nan"), float("nan")
    xs = tr.c + (cc + 0.5) * tr.a
    ys = tr.f + (rr + 0.5) * tr.e
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    cov = np.cov(np.vstack([xs - cx, ys - cy]))
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    l1, l2 = max(float(eigvals[idx[0]]), 1e-9), max(float(eigvals[idx[1]]), 1e-9)
    vx, vy = float(eigvecs[0, idx[0]]), float(eigvecs[1, idx[0]])
    ang_deg = (math.degrees(math.atan2(vx, vy))) % 180.0
    lw = math.sqrt(l1 / l2)
    return cx, cy, ang_deg, lw


def _iou_metrics(mod_m: np.ndarray, obs_m: np.ndarray) -> tuple[float, float, float, float]:
    inter = int(np.sum(mod_m & obs_m))
    union = int(np.sum(mod_m | obs_m))
    n_m, n_o = int(np.sum(mod_m)), int(np.sum(obs_m))
    iou = inter / union if union else 0.0
    dice = (2.0 * inter) / (n_m + n_o) if (n_m + n_o) else 0.0
    pod = inter / n_o if n_o else 0.0
    far = (n_m - inter) / n_m if n_m else 0.0
    return iou, dice, pod, far


def main() -> None:
    ctx = m22.prepare_area_context("bornova_yakakoy")
    tr, (rows, cols) = ctx["transform"], ctx["shape"]
    minx, miny, maxx, maxy = ctx["bounds"]
    bmask = ctx["burn_by_set"]["dusuk"]

    eff_gdf = gpd.read_file(VAL_DIR / "effis_yakakoy_2025.geojson")
    eff_union = eff_gdf.geometry.union_all()
    eff_mask = ~geometry_mask([eff_union], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
    eff_burn = eff_mask & bmask
    target_ha = float(eff_union.area) / 1e4  # 193.10 ha
    target_px = int(round(target_ha / 0.04))

    pts_df = pd.read_csv(VAL_DIR / "yakakoy_2025_aday_noktalar.csv")
    era_df = pd.read_csv(VAL_DIR / "era5_yakakoy_20250627.csv")
    win = era_df.iloc[9:18]
    spd_mean_kmh = float(win["u10_kmh"].mean())
    dir_mean_deg = (math.degrees(math.atan2(-float(win["u10"].mean()), -float(win["v10"].mean())))) % 360.0

    v3 = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_v3.csv")
    yk_moist = v3[(v3["mahalle"] == "Yakaköy") & (v3["period"] == "Gunduz")][
        ["moisture_level", "mc1_pct", "mc10_pct", "mc100_pct", "m_herb_pct", "m_wood_pct"]
    ].drop_duplicates().set_index("moisture_level")

    # 1) Alan eşlemeli IoU (20 MTT + 5 Dairesel)
    matched_rows = []
    yk_t_arrays: dict[str, np.ndarray] = {}  # yuksek_kuru t_arr per point for Part 2
    dt_t_arrays: dict[str, np.ndarray] = {}  # dusuk_tipik t_arr per point for Part 3 & 4

    for fset in ["dusuk", "yuksek"]:
        for mlvl in ["tipik", "kuru"]:
            mr = yk_moist.loc[mlvl]
            rcfg = {
                "fuel_set": fset, "u10_kmh": spd_mean_kmh, "wind_from_deg": dir_mean_deg,
                "mc1_pct": mr["mc1_pct"], "mc10_pct": mr["mc10_pct"], "mc100_pct": mr["mc100_pct"],
                "m_herb_pct": mr["m_herb_pct"], "m_wood_pct": mr["m_wood_pct"],
                "forest_waf": 0.15, "neighbors": 32, "wind_limit": "none",
            }
            csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)
            for pr in pts_df.itertuples(index=False):
                t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[int(pr.row) * cols + int(pr.col)], min_only=True).reshape((rows, cols))
                if fset == "yuksek" and mlvl == "kuru":
                    yk_t_arrays[pr.point_id] = t_arr
                if fset == "dusuk" and mlvl == "tipik":
                    dt_t_arrays[pr.point_id] = t_arr

                fin_t = np.sort(t_arr[np.isfinite(t_arr)])
                if len(fin_t) >= target_px:
                    t_match = float(fin_t[target_px - 1])
                    mod_m = np.isfinite(t_arr) & (t_arr <= t_match)
                    iou, dice, pod, far = _iou_metrics(mod_m, eff_burn)
                else:
                    t_match = float("nan")
                    iou = dice = pod = far = float("nan")
                matched_rows.append({
                    "model": f"MTT_{fset}_{mlvl}", "point_id": pr.point_id,
                    "T_match_dk": round(t_match, 1) if np.isfinite(t_match) else np.nan,
                    "IoU_match": round(iou, 3), "Dice_match": round(dice, 3),
                    "POD_match": round(pod, 3), "FAR_match": round(far, 3),
                })

    # Dairesel referans (U=0, S=0, dusuk/tipik)
    ros_circ = np.zeros((rows, cols), dtype=np.float64)
    th_zero = np.zeros((rows, cols), dtype=np.float64)
    ec_zero = np.zeros((rows, cols), dtype=np.float64)
    mr_t = yk_moist.loc["tipik"]
    for code, mname in m22.CODE_TO_MODEL.items():
        msk = (ctx["fuels"]["dusuk"] == code) & ctx["valid_dem"]
        if np.any(msk):
            ep0 = compute_elliptical_spread(
                FUEL_MODELS[mname], mr_t["mc1_pct"] / 100.0, mr_t["mc10_pct"] / 100.0, mr_t["mc100_pct"] / 100.0,
                mr_t["m_herb_pct"] / 100.0, mr_t["m_wood_pct"] / 100.0,
                midflame_wind_kmh=0.0, wind_from_deg=0.0, slope_tan=0.0, aspect_downslope_deg=0.0,
            )
            ros_circ[msk] = ep0.ros_head_mmin
    s_i, d_i, w_i = _build_directed_edges(ros_circ, th_zero, ec_zero, 20.0, 32)
    csr_circ = csr_matrix((w_i, (s_i, d_i)), shape=(rows * cols, rows * cols))
    for pr in pts_df.itertuples(index=False):
        t_arr = dijkstra(csgraph=csr_circ, directed=True, indices=[int(pr.row) * cols + int(pr.col)], min_only=True).reshape((rows, cols))
        fin_t = np.sort(t_arr[np.isfinite(t_arr)])
        if len(fin_t) >= target_px:
            t_match = float(fin_t[target_px - 1])
            mod_m = np.isfinite(t_arr) & (t_arr <= t_match)
            iou, dice, pod, far = _iou_metrics(mod_m, eff_burn)
        else:
            t_match = iou = dice = pod = far = float("nan")
        matched_rows.append({
            "model": "Ref_Dairesel_U0_S0", "point_id": pr.point_id,
            "T_match_dk": round(t_match, 1) if np.isfinite(t_match) else np.nan,
            "IoU_match": round(iou, 3), "Dice_match": round(dice, 3),
            "POD_match": round(pod, 3), "FAR_match": round(far, 3),
        })

    m_df = pd.DataFrame(matched_rows)
    m_df.to_csv(TAB_DIR / "yakakoy_2025_alan_eslemeli_iou_k.csv", index=False)
    print("=== 1) ALAN EŞLEMELİ IoU (HEDEF = 193.10 ha / 4828 piksel) ===")
    print(m_df.groupby("model")[["T_match_dk", "IoU_match", "Dice_match", "POD_match", "FAR_match"]].agg(["median", "min", "max"]).round(3).to_string())

    # 2) Mekânsal tanı: şekil metrikleri + 5 panelli izokron PNG (yuksek_kuru, T=240/480/720)
    eff_cx, eff_cy, eff_ang, eff_lw = _shape_metrics(eff_burn, tr)
    print(f"\n=== 2) MEKÂNSAL TANI (EFFIS vs yuksek_kuru T=720 dk) ===")
    print(f"  EFFIS: merkez=({eff_cx:.1f}, {eff_cy:.1f}), ana_eksen={eff_ang:.1f}°, L/W={eff_lw:.2f}")
    shp_rows = []
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 10.0), dpi=150)
    axes_flat = axes.flatten()
    for i, pr in enumerate(pts_df.itertuples(index=False)):
        t_arr = yk_t_arrays[pr.point_id]
        m720 = np.isfinite(t_arr) & (t_arr <= 720.0)
        mcx, mcy, mang, mlw = _shape_metrics(m720, tr)
        dist_c = math.hypot(mcx - eff_cx, mcy - eff_cy)
        shp_rows.append({
            "point_id": pr.point_id, "alan_720_ha": round(int(m720.sum()) * 0.04, 1),
            "merkez_fark_m": round(dist_c, 1), "ana_eksen_deg": round(mang, 1), "L_W": round(mlw, 2),
        })

        ax = axes_flat[i]
        arr_plot = np.where(np.isfinite(t_arr) & (t_arr <= 720.0), t_arr, np.nan)
        ax.imshow(arr_plot, extent=[minx, maxx, miny, maxy], origin="upper", cmap="YlOrRd_r", vmin=0, vmax=720, alpha=0.75)
        cs = ax.contour(np.flipud(arr_plot), levels=[240, 480, 720], extent=[minx, maxx, miny, maxy], colors=["#08519c", "#6a51a3", "#000000"], linewidths=[1.3, 1.3, 1.5])
        ax.clabel(cs, fmt="%d", fontsize=7.5, inline=True)
        eff_gdf.boundary.plot(ax=ax, color="#006d2c", linewidth=1.8, label="EFFIS (193 ha)")
        ax.scatter([pr.x_5253], [pr.y_5253], c="cyan", s=80, marker="*", edgecolor="black", zorder=9)
        ax.set_xlim(525500, 530500)
        ax.set_ylim(4259500, 4265500)
        ax.set_title(f"{pr.point_id}\nmerkez fark={dist_c:.0f}m, L/W={mlw:.2f}", fontsize=9.5, fontweight="bold")
        ax.tick_params(labelsize=7.5)
    axes_flat[5].axis("off")
    fig.suptitle("Yakaköy 27 Haziran 2025 — yuksek_kuru İzokronları (240/480/720 dk) vs EFFIS (yeşil)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_png = FIG_DIR / "yakakoy_2025_izokron_yuksek_kuru_k.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(pd.DataFrame(shp_rows).to_string(index=False))
    print(f"  Harita kaydedildi: {out_png}")

    # 3) Yakıt sınıfı tablosu (EFFIS içi vs model 720 dk yaktığı alan)
    print("\n=== 3) YAKIT SINIFI DAĞILIMI (EFFIS vs YK25_P1_kuzey_ucu T=720 dk) ===")
    m720_yk = np.isfinite(yk_t_arrays["YK25_P1_kuzey_ucu"]) & (yk_t_arrays["YK25_P1_kuzey_ucu"] <= 720.0)
    m720_dt = np.isfinite(dt_t_arrays["YK25_P1_kuzey_ucu"]) & (dt_t_arrays["YK25_P1_kuzey_ucu"] <= 720.0)
    fuel_names = {101: "GR1 Tarım/Ot", 102: "GR2 Ot/Zeytin", 145: "SH5 Maki", 147: "SH7 Yoğun Maki", 165: "TU5 Orman", 188: "TL8 İbreli", 91: "NB1 Yerleşim", 98: "NB8 Su/Sulak", 99: "NB9 Çıplak"}
    f_rows = []
    for fset, arr_f, m_mod in [("dusuk", ctx["fuels"]["dusuk"], m720_dt), ("yuksek", ctx["fuels"]["yuksek"], m720_yk)]:
        tot_eff = int(eff_mask.sum()) * 0.04
        tot_mod = int(m_mod.sum()) * 0.04
        for code in sorted(set(np.unique(arr_f[eff_mask])) | set(np.unique(arr_f[m_mod]))):
            c_i = int(code)
            e_ha = int(np.sum(eff_mask & (arr_f == c_i))) * 0.04
            m_ha = int(np.sum(m_mod & (arr_f == c_i))) * 0.04
            f_rows.append({
                "fuel_set": fset, "kod": c_i, "sinif": fuel_names.get(c_i, str(c_i)),
                "EFFIS_ha": round(e_ha, 2), "EFFIS_pct": round(100.0 * e_ha / tot_eff, 1) if tot_eff else 0.0,
                "Model720_ha": round(m_ha, 2), "Model720_pct": round(100.0 * m_ha / tot_mod, 1) if tot_mod else 0.0,
            })
    f_df = pd.DataFrame(f_rows)
    f_df.to_csv(TAB_DIR / "yakakoy_2025_yakit_dagilim_k.csv", index=False)
    print(f_df.to_string(index=False))

    # 4) ROS çarpanı {1, 2, 3, 5} duyarlılığı (T=240 ve 480 dk alan, alan eşlemeli IoU, max yayılma mesafesi)
    print("\n=== 4) ROS ÇARPANI {1, 2, 3, 5} DUYARLILIĞI (5 NOKTA MEDYAN) ===")
    mult_rows = []
    for fset, mlvl, t_dict in [("yuksek", "kuru", yk_t_arrays), ("dusuk", "tipik", dt_t_arrays)]:
        iou_m_list = m_df[m_df["model"] == f"MTT_{fset}_{mlvl}"]["IoU_match"].values
        iou_m_med = float(np.nanmedian(iou_m_list))
        for k in [1, 2, 3, 5]:
            a240, a480, d_modis_180, d_modis_240 = [], [], [], []
            for pr in pts_df.itertuples(index=False):
                t_scaled = t_dict[pr.point_id] / float(k)
                a240.append(int(np.sum(np.isfinite(t_scaled) & (t_scaled <= 240.0))) * 0.04)
                a480.append(int(np.sum(np.isfinite(t_scaled) & (t_scaled <= 480.0))) * 0.04)
                for T_m, lst in [(180.0, d_modis_180), (240.0, d_modis_240)]:
                    rr_m, cc_m = np.where(np.isfinite(t_scaled) & (t_scaled <= T_m))
                    if len(rr_m):
                        xs_m = tr.c + (cc_m + 0.5) * tr.a
                        ys_m = tr.f + (rr_m + 0.5) * tr.e
                        lst.append(float(np.max(np.hypot(xs_m - pr.x_5253, ys_m - pr.y_5253))) / 1000.0)
                    else:
                        lst.append(0.0)
            mult_rows.append({
                "kosul": f"{fset}_{mlvl}", "carpan_k": k,
                "T240_ha_med": round(float(np.median(a240)), 1),
                "T480_ha_med": round(float(np.median(a480)), 1),
                "alan_eslemeli_IoU_med": round(iou_m_med, 3),
                "T180_maks_mesafe_km": round(float(np.median(d_modis_180)), 2),
                "T240_maks_mesafe_km": round(float(np.median(d_modis_240)), 2),
            })
    mult_df = pd.DataFrame(mult_rows)
    mult_df.to_csv(TAB_DIR / "yakakoy_2025_ros_carpan_k.csv", index=False)
    print(mult_df.to_string(index=False))


if __name__ == "__main__":
    main()
