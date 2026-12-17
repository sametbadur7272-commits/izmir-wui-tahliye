"""4.5c-1: S5 azimut 270-90° düzeltmesi ile _v3 ateşleme noktaları, harita ve koşu matrisi.

Eski _v2 dosyalarını silmez. Koşul sağlanmazsa gevşetmez, bildirir.
"""

from __future__ import annotations

import csv
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
from shapely.geometry import Point
from shapely.ops import nearest_points, unary_union

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 21_mtt_izgara_ve_atesleme_v2 yardımcılarını içe aktar
_spec = importlib.util.spec_from_file_location(
    "mtt_v2_mod", ROOT / "scripts" / "21_mtt_izgara_ve_atesleme_v2.py"
)
v2 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(v2)

OUT_IGN_CSV_V3 = ROOT / "outputs" / "tables" / "atesleme_noktalari_v3.csv"
OUT_MAT_CSV_V3 = ROOT / "outputs" / "tables" / "mtt_kosu_matrisi_v3.csv"
OUT_SENS_CSV_V3 = ROOT / "outputs" / "tables" / "mtt_duyarlilik_matrisi_v3.csv"
OUT_FIG_V3 = ROOT / "outputs" / "figures" / "atesleme_noktalari_v3.png"


def _in_north_half(az_deg: float) -> bool:
    return az_deg >= 270.0 or az_deg <= 90.0


def select_ignitions_v3(
    area_key: str,
    paths: dict[str, Path],
    cores_by_mah: dict[str, object],
    core_all: object,
    rng: np.random.Generator,
    to_wgs84: Transformer,
) -> tuple[list[dict], np.ndarray, tuple[float, float, float, float], list[str]]:
    with rasterio.open(paths["fuel_dusuk"]) as d_fd, \
         rasterio.open(paths["fuel_yuksek"]) as d_fy, \
         rasterio.open(paths["slope"]) as d_sl:
        arr_fd = d_fd.read(1)
        arr_fy = d_fy.read(1)
        arr_sl = d_sl.read(1)
        tr = d_fd.transform
        bounds = tuple(d_fd.bounds)

    minx, miny, maxx, maxy = bounds
    rows, cols = arr_fd.shape
    valid_dem = (arr_sl != -9999.0) & np.isfinite(arr_sl)
    burn_both = np.isin(arr_fd, list(v2.BURNABLE_CODES)) & np.isin(arr_fy, list(v2.BURNABLE_CODES)) & valid_dem
    forest_both = (arr_fd == v2.FOREST_DUSUK) & (arr_fy == v2.FOREST_YUKSEK) & valid_dem
    dist_forest_m = distance_transform_edt(~forest_both) * v2.RES_M

    def rc_to_xy(r: int, c: int) -> tuple[float, float]:
        return float(tr.c + (c + 0.5) * tr.a), float(tr.f + (r + 0.5) * tr.e)

    ign_rows: list[dict] = []
    warnings: list[str] = []

    for mah_name, core_poly in cores_by_mah.items():
        pref = v2.MAHALLE_PREFIX[mah_name]
        other_cores = (
            unary_union([g for m, g in cores_by_mah.items() if m != mah_name])
            if len(cores_by_mah) > 1
            else None
        )
        cx, cy = core_poly.centroid.x, core_poly.centroid.y

        # --- S5: Aynı kural (çekirdek çeperi 5-60 m, orman komşusu <=29 m, >=300 m) + azimut 270-90° ---
        c_minx, c_miny, c_maxx, c_maxy = core_poly.bounds
        c0 = max(0, int((c_minx - 100.0 - tr.c) / tr.a))
        c1 = min(cols, int((c_maxx + 100.0 - tr.c) / tr.a) + 1)
        r0 = max(0, int((c_maxy + 100.0 - tr.f) / tr.e))
        r1 = min(rows, int((c_miny - 100.0 - tr.f) / tr.e) + 1)

        s5_cands = []
        sub_mask = burn_both[r0:r1, c0:c1] & (dist_forest_m[r0:r1, c0:c1] <= 29.0)
        sr_arr, sc_arr = np.where(sub_mask)
        for sr, sc in zip(sr_arr, sc_arr):
            r, c = int(r0 + sr), int(c0 + sc)
            x, y = rc_to_xy(r, c)
            pt = Point(x, y)
            if core_all.contains(pt):
                continue
            d_core = float(core_poly.distance(pt))
            if not (5.0 <= d_core <= 60.0):
                continue
            if other_cores is not None and float(other_cores.distance(pt)) < d_core:
                continue
            az_cent = math.degrees(math.atan2(x - cx, y - cy)) % 360.0
            if not _in_north_half(az_cent):
                continue
            d_brd = min(x - minx, maxx - x, y - miny, maxy - y)
            s5_cands.append((d_brd >= 500.0, float(dist_forest_m[r, c]), d_core, az_cent, r, c, x, y, d_brd))

        rng.shuffle(s5_cands)
        s5_cands.sort(key=lambda t: (not t[0], round(t[1], 1)))

        s5_sel = []
        for cand in s5_cands:
            _, df_m, dc_m, az_cent, r, c, x, y, d_brd = cand
            if all(math.hypot(x - ox, y - oy) >= 300.0 for _, _, _, _, _, _, ox, oy, _ in s5_sel):
                s5_sel.append(cand)
                if len(s5_sel) == 3:
                    break

        if len(s5_sel) < 3:
            msg = f"UYARI [{mah_name} S5]: azimut 270-90 kuralıyla yalnızca {len(s5_sel)}/3 nokta bulundu (toplam aday={len(s5_cands)}); gevşetilmedi!"
            print(msg)
            warnings.append(msg)

        for k, (_, df_m, dc_m, az_cent, r, c, x, y, d_brd) in enumerate(s5_sel, start=1):
            lon, lat = to_wgs84.transform(x, y)
            ign_rows.append({
                "area": area_key, "mahalle": mah_name, "scenario": "S5",
                "point_id": f"{pref}_S5_{k}",
                "row": r, "col": c, "x_5253": round(x, 1), "y_5253": round(y, 1),
                "lon": round(lon, 6), "lat": round(lat, 6),
                "fuel_dusuk": v2.CODE_NAME[int(arr_fd[r, c])],
                "fuel_yuksek": v2.CODE_NAME[int(arr_fy[r, c])],
                "dist_core_m": round(dc_m, 1),
                "dist_forest_m": round(df_m, 1),
                "az_from_core_deg": round(az_cent, 1),
                "dist_border_m": round(d_brd, 1),
                "border_ge500m": d_brd >= 500.0,
                "era5_cell": v2.assign_era5_cell(area_key, lat, lon),
            })

        # --- S1: Kuzey sektörü 315-45°, 300-1500 m, orman, >= 300 m ---
        sc0 = max(0, int((c_minx - 1600.0 - tr.c) / tr.a))
        sc1 = min(cols, int((c_maxx + 1600.0 - tr.c) / tr.a) + 1)
        sr0 = max(0, int((c_maxy + 1600.0 - tr.f) / tr.e))
        sr1 = min(rows, int((c_miny - 200.0 - tr.f) / tr.e) + 1)

        s1_cands = []
        fr_arr, fc_arr = np.where(forest_both[sr0:sr1, sc0:sc1])
        for sr, sc in zip(fr_arr, fc_arr):
            r, c = int(sr0 + sr), int(sc0 + sc)
            x, y = rc_to_xy(r, c)
            pt = Point(x, y)
            if core_all.distance(pt) < 60.0:
                continue
            dc_m = float(core_poly.distance(pt))
            if not (300.0 <= dc_m <= 1500.0):
                continue
            az_cent = math.degrees(math.atan2(x - cx, y - cy)) % 360.0
            if not v2._in_north_sector(az_cent):
                continue
            q_pt = nearest_points(core_poly, pt)[0]
            az_near = math.degrees(math.atan2(x - q_pt.x, y - q_pt.y)) % 360.0
            if not v2._in_north_sector(az_near):
                continue
            d_brd = min(x - minx, maxx - x, y - miny, maxy - y)
            s1_cands.append((d_brd >= 500.0, dc_m, az_cent, r, c, x, y, d_brd))

        rng.shuffle(s1_cands)
        s1_cands.sort(key=lambda t: (not t[0],))

        s1_sel = []
        for cand in s1_cands:
            _, dc_m, az_cent, r, c, x, y, d_brd = cand
            if all(math.hypot(x - ox, y - oy) >= 300.0 for _, _, _, _, _, ox, oy, _ in s1_sel):
                s1_sel.append(cand)
                if len(s1_sel) == 3:
                    break

        if len(s1_sel) < 3:
            msg = f"UYARI [{mah_name} S1]: yalnızca {len(s1_sel)}/3 nokta bulundu; gevşetilmedi!"
            print(msg)
            warnings.append(msg)

        for k, (_, dc_m, az_cent, r, c, x, y, d_brd) in enumerate(s1_sel, start=1):
            lon, lat = to_wgs84.transform(x, y)
            ign_rows.append({
                "area": area_key, "mahalle": mah_name, "scenario": "S1",
                "point_id": f"{pref}_S1_{k}",
                "row": r, "col": c, "x_5253": round(x, 1), "y_5253": round(y, 1),
                "lon": round(lon, 6), "lat": round(lat, 6),
                "fuel_dusuk": v2.CODE_NAME[int(arr_fd[r, c])],
                "fuel_yuksek": v2.CODE_NAME[int(arr_fy[r, c])],
                "dist_core_m": round(dc_m, 1),
                "dist_forest_m": 0.0,
                "az_from_core_deg": round(az_cent, 1),
                "dist_border_m": round(d_brd, 1),
                "border_ge500m": d_brd >= 500.0,
                "era5_cell": v2.assign_era5_cell(area_key, lat, lon),
            })

    return ign_rows, arr_fd, bounds, warnings


def main() -> None:
    rng = np.random.default_rng(v2.SEED)
    to_wgs84 = Transformer.from_crs(v2.CRS_PROJ, v2.CRS_GEO, always_xy=True)

    # v2 çıktı yollarını geçici olarak v3'e yönlendirerek ortak yazım/çizim işlevlerini kullan
    v2.OUT_IGN_CSV = OUT_IGN_CSV_V3
    v2.OUT_MAT_CSV = OUT_MAT_CSV_V3
    v2.OUT_SENS_CSV = OUT_SENS_CSV_V3
    v2.OUT_FIG = OUT_FIG_V3

    area_data = []
    all_warnings = []
    for area_key in ("bornova_yakakoy", "buca"):
        cores_by_mah, core_all, egress_gdf, mah_sub = v2.build_cores_and_egress(area_key)
        paths = {
            "fuel_dusuk": v2.MTT_DIR / f"fuel_dusuk_20m_{area_key}_v2.tif",
            "fuel_yuksek": v2.MTT_DIR / f"fuel_yuksek_20m_{area_key}_v2.tif",
            "slope": v2.MTT_DIR / f"slope_deg_20m_{area_key}_v2.tif",
            "aspect": v2.MTT_DIR / f"aspect_deg_20m_{area_key}_v2.tif",
        }
        ign_rows, arr_fd, bounds, warns = select_ignitions_v3(
            area_key, paths, cores_by_mah, core_all, rng, to_wgs84
        )
        all_warnings.extend(warns)
        area_data.append({
            "area": area_key,
            "bounds": bounds,
            "arr_fd": arr_fd,
            "cores_by_mah": cores_by_mah,
            "egress_gdf": egress_gdf,
            "mah_gdf": mah_sub,
            "ign_rows": ign_rows,
        })

    v2.plot_v2_map(area_data)
    v2.write_v2_tables_and_check_memory(area_data)

    print("\n=== SEÇİLEN ATEŞLEME NOKTALARI (_v3) ===")
    for d in area_data:
        for r in d["ign_rows"]:
            print(
                f"  {r['point_id']:8s} | {r['mahalle']:9s} | ({r['x_5253']:.1f}, {r['y_5253']:.1f}) | "
                f"{r['fuel_dusuk']}/{r['fuel_yuksek']} | d_core={r['dist_core_m']:6.1f}m | "
                f"d_for={r['dist_forest_m']:4.1f}m | az={r['az_from_core_deg']:5.1f}° | "
                f"d_brd={r['dist_border_m']:6.1f}m (ge500={r['border_ge500m']}) | {r['era5_cell']}"
            )
    if all_warnings:
        print("\nUYARI ÖZETİ:", all_warnings)


if __name__ == "__main__":
    main()
