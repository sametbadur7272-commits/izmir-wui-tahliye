"""WUI 4.6c: Eşit mesafeli S5 (100±20 m ve 300±20 m, noktadan en yakın çekirdek pikseline 135-225°,
orman, >=500 m kenar, >=300 m ayrık, seed 42), 16 koşul MTT (_f), kontroller ve özetler."""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MTT_DIR = ROOT / "data" / "processed" / "mtt"
TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
RASTER_OUT_DIR = ROOT / "outputs" / "mtt_rasters" / "tam_f"

_spec_v2 = importlib.util.spec_from_file_location(
    "mtt_v2_mod", ROOT / "scripts" / "21_mtt_izgara_ve_atesleme_v2.py"
)
v2 = importlib.util.module_from_spec(_spec_v2)
assert _spec_v2.loader is not None
_spec_v2.loader.exec_module(v2)

_spec_22 = importlib.util.spec_from_file_location(
    "mtt_22_mod", ROOT / "scripts" / "22_mtt_kosu.py"
)
m22 = importlib.util.module_from_spec(_spec_22)
assert _spec_22.loader is not None
_spec_22.loader.exec_module(m22)

FOREST_DUSUK = 188  # TL8
FOREST_YUKSEK = 165  # TU5


def select_s5_equal_points() -> tuple[pd.DataFrame, pd.DataFrame]:
    """100±20 m ve 300±20 m bantlarında, noktadan en yakın çekirdek pikseline 135-225° yönlü S5 noktaları."""
    rng = np.random.default_rng(42)
    selected_rows = []
    diag_rows = []

    mah_prefix = {"Yakaköy": "YK", "Zafer": "ZF", "Yıldızlar": "YL", "Kaynaklar": "KY"}

    for area in ["bornova_yakakoy", "buca"]:
        with rasterio.open(MTT_DIR / f"fuel_dusuk_20m_{area}_v2.tif") as d_fd, \
             rasterio.open(MTT_DIR / f"fuel_yuksek_20m_{area}_v2.tif") as d_fy, \
             rasterio.open(MTT_DIR / f"slope_deg_20m_{area}_v2.tif") as d_sl, \
             rasterio.open(MTT_DIR / f"aspect_deg_20m_{area}_v2.tif") as d_as:
            arr_fd = d_fd.read(1)
            arr_fy = d_fy.read(1)
            arr_sl = d_sl.read(1)
            arr_as = d_as.read(1)
            tr = d_fd.transform
            rows, cols = arr_fd.shape
            minx, miny, maxx, maxy = d_fd.bounds

        valid_dem = (arr_sl != -9999.0) & (arr_as != -9999.0) & np.isfinite(arr_sl) & np.isfinite(arr_as)
        forest_both = (arr_fd == FOREST_DUSUK) & (arr_fy == FOREST_YUKSEK) & valid_dem

        fr, fc = np.where(forest_both)
        fx = tr.c + (fc + 0.5) * tr.a
        fy = tr.f + (fr + 0.5) * tr.e
        d_brd = np.minimum(np.minimum(fx - minx, maxx - fx), np.minimum(fy - miny, maxy - fy))
        edge_ok = d_brd >= 500.0
        fr, fc, fx, fy, d_brd = fr[edge_ok], fc[edge_ok], fx[edge_ok], fy[edge_ok], d_brd[edge_ok]

        cores_by_mah, _, _, _ = v2.build_cores_and_egress(area)
        for mah, cpoly in cores_by_mah.items():
            # Çekirdek pikselleri (20 m ızgarada poligonla temas eden pikseller)
            core_mask = ~geometry_mask([cpoly], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
            cr, cc = np.where(core_mask)
            cx_p = tr.c + (cc + 0.5) * tr.a
            cy_p = tr.f + (cr + 0.5) * tr.e

            # Her aday orman pikselinden en yakın çekirdek pikseline mesafe ve yön (cKDTree ile O(N log M))
            tree = cKDTree(np.column_stack([cx_p, cy_p]))
            d_min, idx_min = tree.query(np.column_stack([fx, fy]))
            dx_best = cx_p[idx_min] - fx
            dy_best = cy_p[idx_min] - fy
            az_to_core = (np.degrees(np.arctan2(dx_best, dy_best))) % 360.0
            dir_ok = (az_to_core >= 135.0) & (az_to_core <= 225.0)

            for band_name, d_lo, d_hi in [("100m", 80.0, 120.0), ("300m", 280.0, 320.0)]:
                cand_idx = np.where(dir_ok & (d_min >= d_lo) & (d_min <= d_hi))[0]
                n_cand = len(cand_idx)
                perm = rng.permutation(cand_idx) if n_cand > 0 else cand_idx

                picked = []
                for idx in perm:
                    px, py = float(fx[idx]), float(fy[idx])
                    if all(math.hypot(px - sx, py - sy) >= 300.0 for _, sx, sy in picked):
                        picked.append((idx, px, py))
                    if len(picked) == 3:
                        break

                diag_rows.append({
                    "area": area, "mahalle": mah, "mesafe_bant": band_name,
                    "aday_piksel": int(n_cand), "secilen_nokta": len(picked),
                    "eksik": 3 - len(picked),
                })

                pref = mah_prefix[mah]
                for k, (idx, px, py) in enumerate(picked, start=1):
                    selected_rows.append({
                        "point_id": f"{pref}_S5E_{band_name}_{k}",
                        "area": area,
                        "mahalle": mah,
                        "mesafe_bant": band_name,
                        "scenario": "S5",
                        "row": int(fr[idx]),
                        "col": int(fc[idx]),
                        "x_5253": round(px, 2),
                        "y_5253": round(py, 2),
                        "dist_core_px_m": round(float(d_min[idx]), 1),
                        "az_to_core_deg": round(float(az_to_core[idx]), 1),
                        "dist_border_m": round(float(d_brd[idx]), 1),
                        "fuel_dusuk": int(arr_fd[fr[idx], fc[idx]]),
                        "fuel_yuksek": int(arr_fy[fr[idx], fc[idx]]),
                    })

    return pd.DataFrame(selected_rows), pd.DataFrame(diag_rows)


def plot_ignition_map(ign_df: pd.DataFrame) -> Path:
    """Seçilen 100m / 300m S5 noktalarını mahalle bazlı alt panellerde haritalar."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.5), dpi=150)
    for ax, area, title in zip(
        axes,
        ["bornova_yakakoy", "buca"],
        ["Bornova (Yakaköy)", "Buca (Zafer, Yıldızlar, Kaynaklar)"],
    ):
        cores_by_mah, _, egress_gdf, mah_sub = v2.build_cores_and_egress(area)
        mah_sub.boundary.plot(ax=ax, color="#444444", linewidth=0.9, linestyle="--", label="Mahalle sınırı")
        egress_gdf.plot(ax=ax, color="#756bb1", linewidth=0.8, alpha=0.65, label="Çıkış rotaları")
        for mname, cpoly in cores_by_mah.items():
            gpd.GeoSeries([cpoly], crs=mah_sub.crs).boundary.plot(ax=ax, color="black", linewidth=1.5)

        sub = ign_df[ign_df["area"] == area]
        for band, clr, mrk in [("100m", "#e31a1c", "^"), ("300m", "#1f78b4", "o")]:
            bsub = sub[sub["mesafe_bant"] == band]
            if not bsub.empty:
                ax.scatter(bsub["x_5253"], bsub["y_5253"], c=clr, marker=mrk, s=65, edgecolor="black", zorder=8, label=f"S5 {band}")
                for _, r in bsub.iterrows():
                    ax.annotate(r["point_id"], (r["x_5253"], r["y_5253"]), fontsize=6.5, xytext=(4, 3), textcoords="offset points")

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Doğu (m, EPSG:5253)")
        ax.set_ylabel("Kuzey (m, EPSG:5253)")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle("WUI 4.6c — Eşit Mesafeli S5 Ateşleme Noktaları (100±20 m ve 300±20 m, Yön 135–225°)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    out_png = FIG_DIR / "atesleme_s5_esit_f.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_png


def build_16cond_matrix(ign_df: pd.DataFrame) -> pd.DataFrame:
    """mtt_kosu_matrisi_v3.csv'deki en yakın S5 noktasının aynı 16 koşulunu seçilen noktalara uygular."""
    v3 = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_v3.csv")
    ign_v3 = pd.read_csv(TAB_DIR / "atesleme_noktalari_v3.csv")
    s5_v3 = ign_v3[ign_v3["scenario"] == "S5"]
    cond_cols = [
        "period", "wind_source", "u10_kmh", "wind_from_deg",
        "fuel_set", "moisture_level", "mc1_pct", "mc10_pct", "mc100_pct",
        "m_herb_pct", "m_wood_pct", "forest_waf", "neighbors", "wind_limit",
    ]
    rows = []
    rid = 0
    for _, ip in ign_df.iterrows():
        mah = str(ip["mahalle"])
        cand_v3 = s5_v3[s5_v3["mahalle"] == mah]
        dists = np.hypot(cand_v3["x_5253"].values - float(ip["x_5253"]), cand_v3["y_5253"].values - float(ip["y_5253"]))
        ref_pid = str(cand_v3.iloc[int(np.argmin(dists))]["point_id"])
        conds = v3[v3["point_id"] == ref_pid][cond_cols].reset_index(drop=True)
        assert len(conds) == 16, f"{ref_pid} için 16 koşul beklenirken {len(conds)} bulundu"
        for _, cr in conds.iterrows():
            rid += 1
            rows.append({
                "run_id": f"F{rid:03d}",
                "sensitivity_case": f"s5_esit_{ip['mesafe_bant']}",
                "area": ip["area"],
                "mahalle": mah,
                "point_id": ip["point_id"],
                "scenario": "S5",
                **cr.to_dict(),
            })
    return pd.DataFrame(rows)


def run_checks_and_summaries(ign_df: pd.DataFrame) -> None:
    df = pd.read_csv(TAB_DIR / "mtt_ozet_f.csv")
    df = df.merge(ign_df[["point_id", "mesafe_bant", "dist_core_px_m", "az_to_core_deg"]], on="point_id", how="left")

    print("\n=== 2) MANTIK KONTROLLERİ (_f) ===")
    print("  ign_arrival_min == 0:", int((df["ign_arrival_min"] == 0).sum()), "/", len(df))
    print("  nonburn_reached_count == 0:", int((df["nonburn_reached_count"] == 0).sum()), "/", len(df))
    c_val = df.dropna(subset=["core_20m_dk", "core_30m_dk"])
    c_ok = c_val["core_30m_dk"] <= c_val["core_20m_dk"] + 1e-6
    print("  core 30<=20:", int(c_ok.sum()), "/", len(c_val))
    r_val = df.dropna(subset=["rota_20m_min_dk", "rota_30m_min_dk"])
    r_ok = r_val["rota_30m_min_dk"] <= r_val["rota_20m_min_dk"] + 1e-6
    print("  rota 30<=20:", int(r_ok.sum()), "/", len(r_val))

    k_ok = sum(
        grp[grp["moisture_level"] == "kuru"]["mean_head_ros_mmin"].iloc[0]
        >= grp[grp["moisture_level"] == "tipik"]["mean_head_ros_mmin"].iloc[0] - 1e-9
        for _, grp in df.groupby(["point_id", "period", "wind_source", "fuel_set"])
    )
    k_tot = df.groupby(["point_id", "period", "wind_source", "fuel_set"]).ngroups
    print(f"  Kuru >= Tipik ROS: {k_ok} / {k_tot}")

    l_ok = sum(
        grp[grp["wind_source"] == "LTBJ_P95"]["mean_head_ros_mmin"].iloc[0]
        >= grp[grp["wind_source"] == "ERA5_P95"]["mean_head_ros_mmin"].iloc[0] - 1e-9
        for _, grp in df.groupby(["point_id", "period", "fuel_set", "moisture_level"])
    )
    l_tot = df.groupby(["point_id", "period", "fuel_set", "moisture_level"]).ngroups
    print(f"  LTBJ >= ERA5 ROS: {l_ok} / {l_tot}")

    # 3a) Nokta bazında özet (mahalle x mesafe x dönem x point_id)
    pt_rows = []
    for (mah, band, per, pid), g in df.groupby(["mahalle", "mesafe_bant", "period", "point_id"], sort=False):
        c30 = g["core_30m_dk"].dropna()
        c20 = g["core_20m_dk"].dropna()
        r30 = g["rota_30m_min_dk"].dropna()
        r20 = g["rota_20m_min_dk"].dropna()
        r_nan = g[g["rota_30m_min_dk"].isna()]
        pt_rows.append({
            "mahalle": mah, "mesafe": band, "donem": per, "point_id": pid,
            "dist_core_px_m": g["dist_core_px_m"].iloc[0],
            "az_to_core_deg": g["az_to_core_deg"].iloc[0],
            "n": len(g),
            "c_ulasti": int((g["core_durum_30m"] == "ulasti").sum()),
            "c_ufuk": int((g["core_durum_30m"] == "ufukta_ulasmadi").sum()),
            "c_yanmaz": int((g["core_durum_30m"] == "yanmaz_erisilemez").sum()),
            "c30_med": round(float(c30.median()), 2) if len(c30) else np.nan,
            "c30_min": round(float(c30.min()), 2) if len(c30) else np.nan,
            "c30_maks": round(float(c30.max()), 2) if len(c30) else np.nan,
            "c20_med": round(float(c20.median()), 2) if len(c20) else np.nan,
            "r_ulasti": int(len(r30)),
            "r_ufuk": int((r_nan["rota_ufuk_ulasmadi_sayisi"] > 0).sum()),
            "r_yanmaz": int((r_nan["rota_ufuk_ulasmadi_sayisi"] == 0).sum()),
            "r30_med": round(float(r30.median()), 2) if len(r30) else np.nan,
            "r30_min": round(float(r30.min()), 2) if len(r30) else np.nan,
            "r30_maks": round(float(r30.max()), 2) if len(r30) else np.nan,
            "r20_med": round(float(r20.median()), 2) if len(r20) else np.nan,
        })
    pt_tbl = pd.DataFrame(pt_rows)
    pt_tbl.to_csv(TAB_DIR / "mtt_ozet_nokta_f.csv", index=False)
    print("\n=== 3a) NOKTA BAZINDA ÖZET (_f) ===")
    print(pt_tbl.to_string(index=False))

    # 3b) Mahalle x mesafe x dönem özeti (çekirdek + rota ayrı)
    c_rows, r_rows = [], []
    for (mah, band, per), g in df.groupby(["mahalle", "mesafe_bant", "period"], sort=False):
        c30 = g["core_30m_dk"].dropna()
        c20 = g["core_20m_dk"].dropna()
        c_rows.append({
            "mahalle": mah, "mesafe": band, "donem": per, "n": len(g),
            "ulasti": int((g["core_durum_30m"] == "ulasti").sum()),
            "ufuk": int((g["core_durum_30m"] == "ufukta_ulasmadi").sum()),
            "yanmaz": int((g["core_durum_30m"] == "yanmaz_erisilemez").sum()),
            "medyan_30m": round(float(c30.median()), 2) if len(c30) else np.nan,
            "min_30m": round(float(c30.min()), 2) if len(c30) else np.nan,
            "maks_30m": round(float(c30.max()), 2) if len(c30) else np.nan,
            "medyan_20m": round(float(c20.median()), 2) if len(c20) else np.nan,
        })
        r30 = g["rota_30m_min_dk"].dropna()
        r20 = g["rota_20m_min_dk"].dropna()
        r_nan = g[g["rota_30m_min_dk"].isna()]
        r_rows.append({
            "mahalle": mah, "mesafe": band, "donem": per, "n": len(g),
            "ulasti": int(len(r30)),
            "ufuk": int((r_nan["rota_ufuk_ulasmadi_sayisi"] > 0).sum()),
            "yanmaz": int((r_nan["rota_ufuk_ulasmadi_sayisi"] == 0).sum()),
            "medyan_30m": round(float(r30.median()), 2) if len(r30) else np.nan,
            "min_30m": round(float(r30.min()), 2) if len(r30) else np.nan,
            "maks_30m": round(float(r30.max()), 2) if len(r30) else np.nan,
            "medyan_20m": round(float(r20.median()), 2) if len(r20) else np.nan,
        })
    ctbl = pd.DataFrame(c_rows)
    rtbl = pd.DataFrame(r_rows)
    ctbl.to_csv(TAB_DIR / "mtt_ozet_cekirdek_f.csv", index=False)
    rtbl.to_csv(TAB_DIR / "mtt_ozet_rota_f.csv", index=False)
    print("\n=== 3b) ÇEKİRDEK ÖZETİ (MAHALLE x MESAFE x DÖNEM, _f) ===")
    print(ctbl.to_string(index=False))
    print("\n=== 3c) ROTA EN ERKEN VARIŞ ÖZETİ (MAHALLE x MESAFE x DÖNEM, _f) ===")
    print(rtbl.to_string(index=False))


def main() -> None:
    t0 = time.perf_counter()
    ign_df, diag_df = select_s5_equal_points()
    ign_df.to_csv(TAB_DIR / "atesleme_s5_esit_f.csv", index=False)
    diag_df.to_csv(TAB_DIR / "atesleme_s5_esit_tanilama_f.csv", index=False)
    print("=== 1) EŞİT MESAFELİ S5 SEÇİM TANILAMASI ===")
    print(diag_df.to_string(index=False))
    print(f"Toplam seçilen nokta: {len(ign_df)}")

    png_path = plot_ignition_map(ign_df)
    print(f"Harita kaydedildi: {png_path}")

    mat_f = build_16cond_matrix(ign_df)
    mat_f.to_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv", index=False)
    print(f"Koşu matrisi (_f): {len(mat_f)} koşu")

    m22.run_batch(
        mat_f, ign_df,
        TAB_DIR / "mtt_ozet_f.csv",
        TAB_DIR / "mtt_rota_varis_f.csv",
        RASTER_OUT_DIR,
        horizon_min=720.0,
    )
    run_checks_and_summaries(ign_df)
    print(f"\n4.6c TOPLAM SÜRE: {time.perf_counter() - t0:.2f} sn")


if __name__ == "__main__":
    main()
