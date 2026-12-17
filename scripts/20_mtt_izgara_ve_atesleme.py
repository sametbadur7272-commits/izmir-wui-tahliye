"""4.5a: 20 m ortak MTT ızgaraları, S1/S5 ateşleme noktaları (seed=42), harita ve koşu matrisi.

MTT yayılımı KOŞMAZ.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from shapely.geometry import Point
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MTT_DIR = ROOT / "data" / "processed" / "mtt"
OUT_IGN_CSV = ROOT / "outputs" / "tables" / "atesleme_noktalari.csv"
OUT_MAT_CSV = ROOT / "outputs" / "tables" / "mtt_kosu_matrisi.csv"
OUT_SENS_CSV = ROOT / "outputs" / "tables" / "mtt_duyarlilik_matrisi.csv"
OUT_FIG = ROOT / "outputs" / "figures" / "atesleme_noktalari.png"

RES_M = 20.0
BUFFER_M = 1500.0  # 1.5 km (VARSAYIM)
SEED = 42

CODE_NAME = {
    0: "NoData",
    91: "NB1",
    98: "NB8",
    99: "NB9",
    101: "GR1",
    102: "GR2",
    145: "SH5",
    147: "SH7",
    165: "TU5",
    188: "TL8",
}
BURNABLE_CODES = {101, 102, 145, 147, 165, 188}
FOREST_DUSUK = 188  # TL8
FOREST_YUKSEK = 165  # TU5

# Onaylı ERA5 hücre merkezleri (lat, lon) ve Eşik A P95 kuzey rüzgârı (km/sa) + NFDRS nem (%)
ERA5_CELLS = {
    "Yakakoy": {
        "lat": 38.5, "lon": 27.3,
        "ws_p95": {"Gunduz": 16.73, "Gece": 11.56},
        "nem_tipik": {"Gunduz": (5.27, 8.58, 11.56), "Gece": (9.07, 7.48, 11.44)},
        "nem_kuru": {"Gunduz": (4.05, 6.82, 9.41), "Gece": (7.13, 6.14, 9.38)},
    },
    "Kaynaklar": {
        "lat": 38.4, "lon": 27.3,
        "ws_p95": {"Gunduz": 17.03, "Gece": 12.20},
        "nem_tipik": {"Gunduz": (5.09, 8.44, 11.44), "Gece": (8.87, 7.32, 11.30)},
        "nem_kuru": {"Gunduz": (3.90, 6.71, 9.28), "Gece": (6.90, 6.02, 9.27)},
    },
    "Zafer_Yildizlar": {
        "lat": 38.3, "lon": 27.2,
        "ws_p95": {"Gunduz": 17.29, "Gece": 13.27},
        "nem_tipik": {"Gunduz": (4.93, 8.48, 11.66), "Gece": (8.68, 7.26, 11.45)},
        "nem_kuru": {"Gunduz": (3.78, 6.68, 9.41), "Gece": (6.81, 5.91, 9.36)},
    },
}
LTBJ_P95 = {"Gunduz": 37.04, "Gece": 35.19}  # Eşik A kuzey 315-45 P95

# 4.4b 500x500 (250k piksel) 32-komşuluk ölçümü: 4.123 sn
REF_PIX = 250_000.0
REF_TIME_32 = 4.123


def warp_and_write(
    src_path: Path,
    dst_path: Path,
    bounds: tuple[float, float, float, float],
    res_m: float,
    resampling: Resampling,
    dst_dtype: str,
    dst_nodata: float,
) -> tuple[np.ndarray, rasterio.Affine]:
    minx, miny, maxx, maxy = bounds
    width = int(round((maxx - minx) / res_m))
    height = int(round((maxy - miny) / res_m))
    dst_transform = from_bounds(minx, miny, maxx, maxy, width, height)
    dst = np.full((height, width), dst_nodata, dtype=np.dtype(dst_dtype))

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
        profile = src.profile.copy()

    profile.update(
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=dst_dtype,
        transform=dst_transform,
        nodata=dst_nodata,
        compress="lzw",
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dst_path, "w", **profile) as out:
        out.write(dst, 1)
    return dst, dst_transform


def build_cores(area: str):
    b_path = next((ROOT / "data").rglob(f"buildings_{area}.gpkg"))
    gdf = gpd.read_file(b_path, layer="buildings")
    res_gdf = gdf[gdf["is_residential"] == True]
    # 50 m tamponla birleşen >=20 konutluk yerleşik çekirdekler
    buffered = unary_union(res_gdf.geometry.buffer(50.0))
    polys = list(buffered.geoms) if hasattr(buffered, "geoms") else [buffered]
    core_polys = []
    for poly in polys:
        cnt = int(res_gdf.geometry.intersects(poly).sum())
        if cnt >= 20:
            core_polys.append(poly)
    core_union = unary_union(core_polys)
    return core_union, res_gdf


def assign_era5_cell(area: str, lat: float, lon: float) -> str:
    if area == "bornova_yakakoy":
        return "Yakakoy"
    # Buca: Kaynaklar (38.4, 27.3) vs Zafer_Yildizlar (38.3, 27.2) en yakın onaylı hücre
    d_k = math.hypot((lat - 38.4) * 111.0, (lon - 27.3) * 87.0)
    d_z = math.hypot((lat - 38.3) * 111.0, (lon - 27.2) * 87.0)
    return "Kaynaklar" if d_k <= d_z else "Zafer_Yildizlar"


def process_area(area: str, rng: np.random.Generator, to_wgs84: Transformer):
    f_dusuk_src = next((ROOT / "data" / "processed").rglob(f"fuel_dusuk_gr1_tl8_sh5_{area}.tif"))
    f_yuksek_src = next((ROOT / "data" / "processed").rglob(f"fuel_yuksek_gr2_tu5_sh7_{area}.tif"))
    f_slope_src = next((ROOT / "data" / "processed").rglob(f"slope_deg_{area}.tif"))
    f_aspect_src = next((ROOT / "data" / "processed").rglob(f"aspect_deg_{area}.tif"))

    core_union, res_gdf = build_cores(area)
    c_minx, c_miny, c_maxx, c_maxy = core_union.bounds

    with rasterio.open(f_dusuk_src) as ds:
        f_minx, f_miny, f_maxx, f_maxy = ds.bounds

    # Çekirdek + 1.5 km tampon, yakıt rasterı sınırları içinde 20 m katlarına oturtulmuş
    minx = max(f_minx, math.floor((c_minx - BUFFER_M) / RES_M) * RES_M)
    miny = max(f_miny, math.floor((c_miny - BUFFER_M) / RES_M) * RES_M)
    maxx = min(f_maxx, math.ceil((c_maxx + BUFFER_M) / RES_M) * RES_M)
    maxy = min(f_maxy, math.ceil((c_maxy + BUFFER_M) / RES_M) * RES_M)
    # 20 m tam katına hizala
    maxx = minx + math.floor((maxx - minx) / RES_M) * RES_M
    maxy = miny + math.floor((maxy - miny) / RES_M) * RES_M
    bounds = (minx, miny, maxx, maxy)

    out_paths = {
        "fuel_dusuk": MTT_DIR / f"fuel_dusuk_20m_{area}.tif",
        "fuel_yuksek": MTT_DIR / f"fuel_yuksek_20m_{area}.tif",
        "slope": MTT_DIR / f"slope_deg_20m_{area}.tif",
        "aspect": MTT_DIR / f"aspect_deg_20m_{area}.tif",
    }

    arr_fd, tr = warp_and_write(f_dusuk_src, out_paths["fuel_dusuk"], bounds, RES_M, Resampling.nearest, "uint8", 0)
    arr_fy, _ = warp_and_write(f_yuksek_src, out_paths["fuel_yuksek"], bounds, RES_M, Resampling.nearest, "uint8", 0)
    arr_sl, _ = warp_and_write(f_slope_src, out_paths["slope"], bounds, RES_M, Resampling.bilinear, "float32", -9999.0)
    arr_as, _ = warp_and_write(f_aspect_src, out_paths["aspect"], bounds, RES_M, Resampling.nearest, "float32", -9999.0)

    # Hizalama ve NoData testi
    metas = []
    for k, p in out_paths.items():
        with rasterio.open(p) as ds:
            metas.append((ds.crs, ds.transform, ds.shape))
    assert all(m == metas[0] for m in metas), f"Hizalama uyuşmazlığı: {area}"
    nd_fd = int(np.count_nonzero(arr_fd == 0))
    nd_sl = int(np.count_nonzero((arr_sl == -9999.0) | ~np.isfinite(arr_sl)))
    nd_as = int(np.count_nonzero((arr_as == -9999.0) | ~np.isfinite(arr_as)))
    print(f"[{area}] 20m MTT ızgara OK: shape={arr_fd.shape}, n_pix={arr_fd.size:,}, NoData(fuel={nd_fd}, slope={nd_sl}, aspect={nd_as})")

    rows, cols = arr_fd.shape
    valid_dem = (arr_sl != -9999.0) & (arr_as != -9999.0) & np.isfinite(arr_sl) & np.isfinite(arr_as)
    burn_both = np.isin(arr_fd, list(BURNABLE_CODES)) & np.isin(arr_fy, list(BURNABLE_CODES)) & valid_dem
    forest_both = (arr_fd == FOREST_DUSUK) & (arr_fy == FOREST_YUKSEK) & valid_dem

    def rc_to_xy(r: int, c: int) -> tuple[float, float]:
        x = tr.c + (c + 0.5) * tr.a
        y = tr.f + (r + 0.5) * tr.e
        return float(x), float(y)

    # --- S5: Çekirdek çeperinde ormana en yakın, birbirinden >= 300 m, 3 nokta ---
    # Orman piksellerine mesafe (scipy.ndimage.distance_transform_edt)
    from scipy.ndimage import distance_transform_edt
    dist_forest_m = distance_transform_edt(~forest_both) * RES_M

    # Çekirdek çeperi bandı (çekirdeğe 20..120 m mesafede yanabilir piksel)
    s5_cands = []
    rr_b, cc_b = np.where(burn_both & (dist_forest_m <= 60.0))
    for r, c in zip(rr_b, cc_b):
        x, y = rc_to_xy(int(r), int(c))
        pt = Point(x, y)
        d_core = core_union.distance(pt)
        if 15.0 <= d_core <= 120.0:
            s5_cands.append((float(dist_forest_m[r, c]), float(d_core), int(r), int(c), x, y))

    # Deterministik sıralama (orman mesafesi, çekirdek mesafesi, seed=42 karıştırma)
    rng.shuffle(s5_cands)
    s5_cands.sort(key=lambda t: (round(t[0], 1), round(t[1], 1)))

    s5_selected = []
    for cand in s5_cands:
        _, d_core, r, c, x, y = cand
        if all(math.hypot(x - ox, y - oy) >= 300.0 for _, _, _, _, ox, oy in s5_selected):
            s5_selected.append(cand)
            if len(s5_selected) == 3:
                break
    assert len(s5_selected) == 3, f"S5 için 3 nokta bulunamadı: {area}"

    # --- S1: Çekirdeklerin kuzeyinde orman yamaları, 500 m ızgaradan 3 nokta ---
    core_cy = core_union.centroid.y
    s1_cands = []
    x0 = math.ceil((minx + 250.0) / 500.0) * 500.0
    y0 = math.ceil((core_cy + 300.0) / 500.0) * 500.0
    for gx in np.arange(x0, maxx - 250.0, 500.0):
        for gy in np.arange(y0, maxy - 250.0, 500.0):
            c_idx = int((gx - tr.c) / tr.a)
            r_idx = int((gy - tr.f) / tr.e)
            if 0 <= r_idx < rows and 0 <= c_idx < cols and forest_both[r_idx, c_idx]:
                x, y = rc_to_xy(r_idx, c_idx)
                d_core = core_union.distance(Point(x, y))
                if d_core >= 200.0:
                    s1_cands.append((r_idx, c_idx, x, y, float(d_core)))

    # Seed=42 ile 500 m ızgara adaylarından 3 nokta seç (birbirinden >= 500 m)
    perm = rng.permutation(len(s1_cands))
    s1_selected = []
    for idx in perm:
        cand = s1_cands[int(idx)]
        _, _, x, y, _ = cand
        if all(math.hypot(x - ox, y - oy) >= 500.0 for _, _, ox, oy, _ in s1_selected):
            s1_selected.append(cand)
            if len(s1_selected) == 3:
                break
    assert len(s1_selected) == 3, f"S1 için 3 nokta bulunamadı: {area} (aday={len(s1_cands)})"

    prefix = "BY" if area == "bornova_yakakoy" else "BC"
    ign_rows = []
    for k, (_, d_core, r, c, x, y) in enumerate(s5_selected, start=1):
        lon, lat = to_wgs84.transform(x, y)
        d_border = min(x - minx, maxx - x, y - miny, maxy - y)
        ign_rows.append({
            "area": area, "scenario": "S5", "point_id": f"{prefix}_S5_{k}",
            "row": r, "col": c, "x_5253": round(x, 1), "y_5253": round(y, 1),
            "lon": round(lon, 6), "lat": round(lat, 6),
            "fuel_dusuk": CODE_NAME[int(arr_fd[r, c])],
            "fuel_yuksek": CODE_NAME[int(arr_fy[r, c])],
            "dist_core_m": round(d_core, 1), "dist_border_m": round(d_border, 1),
            "era5_cell": assign_era5_cell(area, lat, lon),
        })
    for k, (r, c, x, y, d_core) in enumerate(s1_selected, start=1):
        lon, lat = to_wgs84.transform(x, y)
        d_border = min(x - minx, maxx - x, y - miny, maxy - y)
        ign_rows.append({
            "area": area, "scenario": "S1", "point_id": f"{prefix}_S1_{k}",
            "row": r, "col": c, "x_5253": round(x, 1), "y_5253": round(y, 1),
            "lon": round(lon, 6), "lat": round(lat, 6),
            "fuel_dusuk": CODE_NAME[int(arr_fd[r, c])],
            "fuel_yuksek": CODE_NAME[int(arr_fy[r, c])],
            "dist_core_m": round(d_core, 1), "dist_border_m": round(d_border, 1),
            "era5_cell": assign_era5_cell(area, lat, lon),
        })

    return {
        "area": area, "arr_fd": arr_fd, "bounds": bounds,
        "core_union": core_union, "ign_rows": ign_rows, "n_pix": arr_fd.size,
    }


def plot_map(results: list[dict]) -> None:
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), dpi=150)
    # 0:NoData, 91:NB1, 98:NB8, 99:NB9, 101:GR1, 102:GR2, 145:SH5, 188:TL8
    code_map = {0: 0, 91: 1, 98: 2, 99: 3, 101: 4, 102: 5, 145: 6, 188: 7}
    cmap = ListedColormap(["#ffffff", "#bdbdbd", "#6baed6", "#e0d6c3", "#f7fcb9", "#addd8e", "#fd8d3c", "#238443"])

    for ax, res in zip(axes, results):
        arr = res["arr_fd"]
        idx_img = np.zeros_like(arr, dtype=np.uint8)
        for k, v in code_map.items():
            idx_img[arr == k] = v
        minx, miny, maxx, maxy = res["bounds"]
        ax.imshow(idx_img, cmap=cmap, vmin=0, vmax=7, extent=[minx, maxx, miny, maxy], origin="upper")
        gpd.GeoSeries([res["core_union"]]).boundary.plot(ax=ax, color="black", linewidth=1.2, label="Yerleşik çekirdek")

        s5 = [r for r in res["ign_rows"] if r["scenario"] == "S5"]
        s1 = [r for r in res["ign_rows"] if r["scenario"] == "S1"]
        ax.scatter([r["x_5253"] for r in s5], [r["y_5253"] for r in s5], c="red", s=60, marker="^", edgecolor="black", zorder=5, label="S5 (çeper)")
        ax.scatter([r["x_5253"] for r in s1], [r["y_5253"] for r in s1], c="blue", s=60, marker="o", edgecolor="white", zorder=5, label="S1 (kuzey orman)")
        for r in res["ign_rows"]:
            ax.annotate(r["point_id"], (r["x_5253"], r["y_5253"]), xytext=(4, 4), textcoords="offset points", fontsize=7, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.75, lw=0.4))
        ax.set_title(f"{res['area']} (20 m ortak ızgara)", fontsize=10)
        ax.set_xlabel("EPSG:5253 Doğu (m)", fontsize=8)
        ax.set_ylabel("EPSG:5253 Kuzey (m)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(loc="lower right", fontsize=7)

    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=150)
    plt.close(fig)


def write_matrices(results: list[dict]) -> None:
    OUT_IGN_CSV.parent.mkdir(parents=True, exist_ok=True)
    all_ign = [r for res in results for r in res["ign_rows"]]
    with OUT_IGN_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_ign[0].keys()))
        w.writeheader()
        w.writerows(all_ign)

    pix_by_area = {res["area"]: res["n_pix"] for res in results}
    # Ana koşu matrisi: alan x ateşleme (12) x gündüz/gece (2) x rüzgâr (ERA5_P95, LTBJ_P95) x yakıt (dusuk, yuksek) x nem (tipik, kuru)
    main_rows = []
    run_id = 0
    total_est_s = 0.0
    for ign in all_ign:
        cell = ign["era5_cell"]
        est_s = REF_TIME_32 * (pix_by_area[ign["area"]] / REF_PIX)
        for period in ("Gunduz", "Gece"):
            for w_src in ("ERA5_P95", "LTBJ_P95"):
                ws = ERA5_CELLS[cell]["ws_p95"][period] if w_src == "ERA5_P95" else LTBJ_P95[period]
                for fuel_set in ("dusuk", "yuksek"):
                    for moist_lvl in ("tipik", "kuru"):
                        run_id += 1
                        m1, m10, m100 = ERA5_CELLS[cell][f"nem_{moist_lvl}"][period]
                        mh, mw = (60.0, 90.0) if moist_lvl == "tipik" else (30.0, 60.0)
                        total_est_s += est_s
                        main_rows.append({
                            "run_id": f"M{run_id:03d}",
                            "area": ign["area"],
                            "point_id": ign["point_id"],
                            "scenario": ign["scenario"],
                            "period": period,
                            "wind_source": w_src,
                            "u10_kmh": ws,
                            "wind_from_deg": 0.0,
                            "fuel_set": fuel_set,
                            "moisture_level": moist_lvl,
                            "mc1_pct": m1, "mc10_pct": m10, "mc100_pct": m100,
                            "m_herb_pct": mh, "m_wood_pct": mw,
                            "forest_waf": 0.15,
                            "neighbors": 32,
                            "wind_limit": "none",
                            "est_sec": round(est_s, 2),
                        })

    with OUT_MAT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(main_rows[0].keys()))
        w.writeheader()
        w.writerows(main_rows)

    # Duyarlılık koşuları (ayrı liste): her alandan 1 S5 + 1 S1 (4 nokta), Gündüz + LTBJ_P95 + yüksek yakıt + kuru nem bazında
    sens_rows = []
    s_id = 0
    sens_points = [r for r in all_ign if r["point_id"].endswith("_1")]
    sens_specs = [
        ("komşuluk_16", {"neighbors": 16, "forest_waf": 0.15, "wind_from_deg": 0.0, "wind_limit": "none"}),
        ("komşuluk_64", {"neighbors": 64, "forest_waf": 0.15, "wind_from_deg": 0.0, "wind_limit": "none"}),
        ("orman_waf_0.11", {"neighbors": 32, "forest_waf": 0.11, "wind_from_deg": 0.0, "wind_limit": "none"}),
        ("orman_waf_0.24", {"neighbors": 32, "forest_waf": 0.24, "wind_from_deg": 0.0, "wind_limit": "none"}),
        ("ruzgar_315_KB", {"neighbors": 32, "forest_waf": 0.15, "wind_from_deg": 315.0, "wind_limit": "none"}),
        ("ruzgar_45_KD", {"neighbors": 32, "forest_waf": 0.15, "wind_from_deg": 45.0, "wind_limit": "none"}),
        ("wind_limit_andrews2013", {"neighbors": 32, "forest_waf": 0.15, "wind_from_deg": 0.0, "wind_limit": "andrews2013"}),
    ]
    for ign in sens_points:
        for s_name, params in sens_specs:
            s_id += 1
            sens_rows.append({
                "sens_id": f"D{s_id:02d}",
                "area": ign["area"],
                "point_id": ign["point_id"],
                "sensitivity_case": s_name,
                **params,
            })

    with OUT_SENS_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        w.writeheader()
        w.writerows(sens_rows)

    print(f"MAIN_MATRIX: {len(main_rows)} runs, est_total={total_est_s:.1f} s ({total_est_s/60.0:.1f} dk)")
    print(f"SENS_MATRIX: {len(sens_rows)} runs")


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    to_wgs84 = Transformer.from_crs("EPSG:5253", "EPSG:4326", always_xy=True)
    res_list = [process_area(a, rng, to_wgs84) for a in ("bornova_yakakoy", "buca")]
    plot_map(res_list)
    write_matrices(res_list)
    for res in res_list:
        for r in res["ign_rows"]:
            print("IGN:", r["point_id"], r["x_5253"], r["y_5253"], r["fuel_dusuk"], r["fuel_yuksek"], f"d_core={r['dist_core_m']}m", f"d_brd={r['dist_border_m']}m", r["era5_cell"])
