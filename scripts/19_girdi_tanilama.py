"""4.4c: MTT girdi tanılaması (hizalama, 10 m vs 20 m, piksel bazlı U_E ve ROS). MTT KOŞMAZ."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.mtt import compute_elliptical_spread
from src.rothermel import FUEL_MODELS, FT_TO_M
from src.waf import LIVE_MOISTURE_PRESETS_PCT, u10_to_midflame

# Fuel code -> model name (91, 98, 99, 0 = yanmaz/NoData)
CODE_TO_MODEL: dict[int, str] = {
    101: "GR1",
    102: "GR2",
    145: "SH5",
    147: "SH7",
    165: "TU5",
    188: "TL8",
}
NONBURN_CODES = {0, 91, 98, 99}

# 4.3b'deki korunaklı orta varsayım (CC=0.6, CR=0.55, boy=8.5 m)
SHELTERED_MODELS = {"TL8", "TU5"}
SHELT_CC, SHELT_CR, SHELT_CH_FT = 0.60, 0.55, 8.5 / FT_TO_M

# 4.4b 500x500 (250k piksel) ölçümünden ölçekleme katsayıları
REF_PIX = 250_000.0
REF_TIME = {32: 4.123, 64: 10.361}
REF_MEM_MB = {32: 257.2, 64: 498.0}


def warp_to_grid(
    src_path: Path,
    dst_bounds: tuple[float, float, float, float],
    res_m: float,
    resampling: Resampling,
    dst_dtype: np.dtype,
    dst_nodata: float,
) -> tuple[np.ndarray, tuple[int, int]]:
    minx, miny, maxx, maxy = dst_bounds
    width = int(math.ceil((maxx - minx) / res_m))
    height = int(math.ceil((maxy - miny) / res_m))
    dst_transform = from_bounds(minx, miny, minx + width * res_m, miny + height * res_m, width, height)
    dst = np.full((height, width), dst_nodata, dtype=dst_dtype)
    with rasterio.open(src_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=dst_transform,
            dst_crs=src.crs,
            dst_nodata=dst_nodata,
            resampling=resampling,
        )
    return dst, (height, width)


def analyze_area(area: str, era5_p90_kmh: float, ltbj_p95_kmh: float, dead_p50: tuple[float, float, float], dead_p10: tuple[float, float, float]) -> None:
    print(f"\n================ {area.upper()} ================")
    f_dusuk = next((ROOT / "data" / "processed").rglob(f"fuel_dusuk_gr1_tl8_sh5_{area}.tif"))
    f_yuksek = next((ROOT / "data" / "processed").rglob(f"fuel_yuksek_gr2_tu5_sh7_{area}.tif"))
    f_slope = next((ROOT / "data" / "processed").rglob(f"slope_deg_{area}.tif"))
    f_aspect = next((ROOT / "data" / "processed").rglob(f"aspect_deg_{area}.tif"))

    with rasterio.open(f_dusuk) as ds:
        bounds = tuple(ds.bounds)
        native_arr = ds.read(1)
        native_shape = ds.shape
        native_res = ds.res[0]

    # 1-2. 10 m ve 20 m piksel sayısı, tahmini bellek/süre
    print(f"Native fuel: shape={native_shape}, res={native_res:.3f} m, bounds={[round(x,1) for x in bounds]}")
    for res_m in (10.0, 20.0):
        arr_f, shp = warp_to_grid(f_dusuk, bounds, res_m, Resampling.nearest, np.uint8, 0)
        n_pix = shp[0] * shp[1]
        scale = n_pix / REF_PIX
        print(
            f"  res={res_m:4.1f}m: shape={shp}, n_pix={n_pix:,} | "
            f"32-yön tahmini ~{REF_TIME[32]*scale:.1f}s / {REF_MEM_MB[32]*scale:.0f}MB | "
            f"64-yön tahmini ~{REF_TIME[64]*scale:.1f}s / {REF_MEM_MB[64]*scale:.0f}MB"
        )

    # 20 m vs native yakıt sınıfı payları ve yanmaz (91+98+99) pay/değişim
    arr_10, _ = warp_to_grid(f_dusuk, bounds, 10.0, Resampling.nearest, np.uint8, 0)
    arr_20, _ = warp_to_grid(f_dusuk, bounds, 20.0, Resampling.nearest, np.uint8, 0)
    print("  Yakıt sınıf payları (fuel_dusuk, NoData=0 hariç %):")
    codes = sorted(set(np.unique(native_arr)).union(np.unique(arr_20)) - {0})
    for c in codes:
        p_nat = 100.0 * np.mean(native_arr[native_arr != 0] == c)
        p_10 = 100.0 * np.mean(arr_10[arr_10 != 0] == c)
        p_20 = 100.0 * np.mean(arr_20[arr_20 != 0] == c)
        print(f"    kod {c:3d}: native={p_nat:5.2f}%, 10m={p_10:5.2f}%, 20m={p_20:5.2f}% (fark 20m-nat={p_20-p_nat:+.2f} puan)")

    # Yanmaz hatların (91: kentsel/yol, 98: su, 99: çıplak) 20 m blok içinde parçalanma oranı
    nb_nat = np.isin(native_arr, [91, 98, 99])
    nb_20 = np.isin(arr_20, [91, 98, 99])
    # 20m'de dar yanmaz koridorlar: native'de yanmaz piksel payı vs 20m'de yanmaz payı
    print(f"  Toplam yanmaz (91+98+99) payı: native={100*nb_nat.mean():.2f}%, 20m={100*nb_20.mean():.2f}% (fark={100*(nb_20.mean()-nb_nat.mean()):+.2f} puan)")

    # 3. 20 m ortak ızgarada piksel bazlı U_E ve ROS (iki yakıt rasterı x iki uç senaryo, Kuzey rüzgârı 0°)
    slope_20, _ = warp_to_grid(f_slope, bounds, 20.0, Resampling.bilinear, np.float32, -9999.0)
    aspect_20, _ = warp_to_grid(f_aspect, bounds, 20.0, Resampling.nearest, np.float32, -9999.0)
    valid_dem = (slope_20 != -9999.0) & (aspect_20 != -9999.0) & np.isfinite(slope_20) & np.isfinite(aspect_20)

    scenarios = [
        ("ERA5_P90+Tipik", era5_p90_kmh, dead_p50, LIVE_MOISTURE_PRESETS_PCT["tipik"]),
        ("LTBJ_P95+Kuru", ltbj_p95_kmh, dead_p10, LIVE_MOISTURE_PRESETS_PCT["kuru"]),
    ]
    fuel_rasters = [("dusuk_GR1_TL8_SH5", f_dusuk), ("yuksek_GR2_TU5_SH7", f_yuksek)]

    for f_label, f_path in fuel_rasters:
        f_20, _ = warp_to_grid(f_path, bounds, 20.0, Resampling.nearest, np.uint8, 0)
        for s_label, u10_kmh, (m1, m10, m100), live_d in scenarios:
            mh = live_d["m_herb_pct"] / 100.0
            mw = live_d["m_wood_pct"] / 100.0
            ue_all = []
            lb8_count = 0
            tot_burn = 0
            model_ros: dict[str, list[np.ndarray]] = {}

            for code, mname in CODE_TO_MODEL.items():
                mask = (f_20 == code) & valid_dem
                n_m = int(np.count_nonzero(mask))
                if n_m == 0:
                    continue
                fm = FUEL_MODELS[mname]
                if mname in SHELTERED_MODELS:
                    wc = u10_to_midflame(u10_kmh, fm.depth_ft, SHELT_CC, SHELT_CR, SHELT_CH_FT)
                else:
                    wc = u10_to_midflame(u10_kmh, fm.depth_ft)

                # Eğim (1° adımlı nicemleme) ve bakı (5° adımlı nicemleme) ile hızlı kesin Rothermel+vektör hesabı
                sl_deg = np.clip(np.round(slope_20[mask]), 0, 70).astype(np.int32)
                as_deg = (np.round(aspect_20[mask] / 5.0).astype(np.int32) * 5) % 360
                pairs, inv = np.unique(np.stack([sl_deg, as_deg], axis=1), axis=0, return_inverse=True)

                ue_lut = np.empty(len(pairs), dtype=np.float64)
                ros_lut = np.empty(len(pairs), dtype=np.float64)
                lb_lut = np.empty(len(pairs), dtype=np.float64)
                for idx, (sd, ad) in enumerate(pairs):
                    ep = compute_elliptical_spread(
                        fm, m1 / 100.0, m10 / 100.0, m100 / 100.0,
                        m_herb=mh, m_wood=mw,
                        midflame_wind_kmh=wc.midflame_wind_kmh,
                        wind_from_deg=0.0,
                        slope_tan=math.tan(math.radians(float(sd))),
                        aspect_downslope_deg=float(ad),
                    )
                    ue_lut[idx] = ep.effective_wind_mps
                    ros_lut[idx] = ep.ros_head_mmin
                    lb_lut[idx] = ep.lw_ratio

                ue_vec = ue_lut[inv]
                ros_vec = ros_lut[inv]
                lb_vec = lb_lut[inv]
                ue_all.append(ue_vec)
                lb8_count += int(np.count_nonzero(lb_vec >= 7.999))
                tot_burn += n_m
                model_ros[mname] = [ros_vec, wc.waf, wc.midflame_wind_kmh]

            ue_cat = np.concatenate(ue_all)
            p50, p90, p99, mx = np.percentile(ue_cat, [50, 90, 99, 100])
            lb8_pct = 100.0 * lb8_count / tot_burn
            print(
                f"  [{f_label} | {s_label} | U10={u10_kmh:.2f} km/sa] "
                f"U_E(m/s): P50={p50:.2f}, P90={p90:.2f}, P99={p99:.2f}, maks={mx:.2f} | LB=8 payı={lb8_pct:.2f}%"
            )
            for mname, (rvec, waf_v, umid_v) in model_ros.items():
                rp50, rp90 = np.percentile(rvec, [50, 90])
                print(f"      {mname} (WAF={waf_v:.4f}, U_mid={umid_v:.2f} km/sa): ROS P50={rp50:.2f}, P90={rp90:.2f} m/dk")


if __name__ == "__main__":
    analyze_area("bornova_yakakoy", era5_p90_kmh=15.86, ltbj_p95_kmh=37.04, dead_p50=(5.27, 8.58, 11.56), dead_p10=(4.05, 6.82, 9.41))
    analyze_area("buca", era5_p90_kmh=16.52, ltbj_p95_kmh=37.04, dead_p50=(4.93, 8.48, 11.66), dead_p10=(3.78, 6.68, 9.41))
