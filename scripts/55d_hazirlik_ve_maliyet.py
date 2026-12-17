"""GOREV 55 (2. kisim) - D0, D1, D2:
- Buca 2025 ve Menderes-Seferihisar 2025 icin 20 m EPSG:5253 yakit (dusuk_gr1_tl8_sh5),
  egim (slope_deg) ve baki (aspect_deg) izgaralarini olusturur (mevcut dosyalara dokunmadan).
- Ilk 24 saatlik Open-Meteo vektorel ortalama ruzgarini hesaplar.
- D2 cikis noktalarini secer (Menderes: 1 + 8 = 9; Buca: 25).
- D0: Birer kosunun suresini olcer ve toplam D3+D6+D7 maliyetini raporlar.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject
from scipy.sparse.csgraph import dijkstra
import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
OUT_GEO = ROOT / "data" / "processed" / "dogrulama_2025"
MTT_OUT = OUT_GEO / "mtt"
TILE_DIR = OUT_GEO / "raw_tiles"
OUT_TBL = ROOT / "outputs" / "tables"
MTT_OUT.mkdir(parents=True, exist_ok=True)
TILE_DIR.mkdir(parents=True, exist_ok=True)

_spec22 = importlib.util.spec_from_file_location("m22", ROOT / "scripts" / "22_mtt_kosu.py")
m22 = importlib.util.module_from_spec(_spec22)
assert _spec22.loader is not None
_spec22.loader.exec_module(m22)

_spec34 = importlib.util.spec_from_file_location("m34", ROOT / "scripts" / "34_yakakoy_sekil_ve_47_stres.py")
m34 = importlib.util.module_from_spec(_spec34)
assert _spec34.loader is not None
_spec34.loader.exec_module(m34)

BURNABLE_CODES = {101, 102, 145, 147, 165, 188}


def ensure_e026_tiles() -> tuple[Path, Path]:
    dem_e026 = TILE_DIR / "Copernicus_DSM_COG_10_N38_00_E026_00_DEM.tif"
    wc_e024 = TILE_DIR / "ESA_WorldCover_10m_2021_v200_N36E024_Map.tif"
    urls = {
        dem_e026: "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N38_00_E026_00_DEM/Copernicus_DSM_COG_10_N38_00_E026_00_DEM.tif",
        wc_e024: "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N36E024_Map.tif",
    }
    for path, url in urls.items():
        if not path.exists():
            print(f"Downloading {path.name} ...")
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        f.write(chunk)
    return dem_e026, wc_e024


def build_event_grid(
    event_key: str,
    effis_path: Path,
    dem_paths: list[Path],
    wc_paths: list[Path],
    buf_m: float = 4000.0,
) -> dict:
    eff_5253 = gpd.read_file(effis_path).to_crs("EPSG:5253")
    minx, miny, maxx, maxy = eff_5253.total_bounds
    res = 20.0
    minx = math.floor((minx - buf_m) / res) * res
    miny = math.floor((miny - buf_m) / res) * res
    maxx = math.ceil((maxx + buf_m) / res) * res
    maxy = math.ceil((maxy + buf_m) / res) * res
    cols = int(round((maxx - minx) / res))
    rows = int(round((maxy - miny) / res))
    tr = rasterio.transform.from_origin(minx, maxy, res, res)
    crs = "EPSG:5253"

    # 1. DEM -> 20m EPSG:5253
    dem_srcs = [rasterio.open(p) for p in dem_paths]
    eff_4326 = eff_5253.buffer(buf_m + 500.0).to_crs("EPSG:4326").total_bounds
    dem_mos, dem_mos_tr = merge(dem_srcs, bounds=tuple(eff_4326))
    dem_crs = dem_srcs[0].crs
    for s in dem_srcs:
        s.close()

    dem_20 = np.full((rows, cols), np.nan, dtype=np.float32)
    reproject(
        source=dem_mos[0],
        destination=dem_20,
        src_transform=dem_mos_tr,
        src_crs=dem_crs,
        dst_transform=tr,
        dst_crs=crs,
        resampling=Resampling.bilinear,
        src_nodata=None,
        dst_nodata=np.nan,
    )

    # Horn gradient -> slope_deg & aspect_deg (0=N, clockwise)
    dz_dy, dz_dx = np.gradient(dem_20.astype(np.float64), res, res)
    # gradient axis 0 is +row = -north (since y decreases downward), so dz/dnorth = -dz_dy
    dz_dn = -dz_dy
    dz_de = dz_dx
    slope_deg = np.degrees(np.arctan(np.hypot(dz_de, dz_dn))).astype(np.float32)
    # Aspect: direction of steepest descent (downhill): (-dz_de, -dz_dn)
    aspect_deg = (np.degrees(np.arctan2(-dz_de, -dz_dn)) % 360.0).astype(np.float32)
    valid_dem = np.isfinite(dem_20) & np.isfinite(slope_deg) & np.isfinite(aspect_deg)

    # 2. WorldCover -> fuel_dusuk (config.yaml)
    wc_srcs = [rasterio.open(p) for p in wc_paths]
    wc_mos, wc_mos_tr = merge(wc_srcs, bounds=tuple(eff_4326))
    wc_crs = wc_srcs[0].crs
    for s in wc_srcs:
        s.close()

    wc_20 = np.zeros((rows, cols), dtype=np.uint8)
    reproject(
        source=wc_mos[0],
        destination=wc_20,
        src_transform=wc_mos_tr,
        src_crs=wc_crs,
        dst_transform=tr,
        dst_crs=crs,
        resampling=Resampling.nearest,
        src_nodata=0,
        dst_nodata=0,
    )

    base_map = {int(k): int(v) for k, v in CFG["fire_hazard"]["fuel_map_base"].items()}
    fmap = {**base_map, 40: 101, 10: 188, 20: 145, 90: 101, 95: 98, 100: 99}
    fuel = np.zeros((rows, cols), dtype=np.uint8)
    for wc_c, f_c in fmap.items():
        fuel[wc_20 == wc_c] = f_c

    # Save rasters
    for name, arr, dtype, nd in [
        (f"fuel_dusuk_20m_{event_key}.tif", fuel, "uint8", 0),
        (f"slope_deg_20m_{event_key}.tif", slope_deg, "float32", np.nan),
        (f"aspect_deg_20m_{event_key}.tif", aspect_deg, "float32", np.nan),
    ]:
        with rasterio.open(
            MTT_OUT / name, "w", driver="GTiff", height=rows, width=cols, count=1,
            dtype=dtype, crs=crs, transform=tr, nodata=nd, compress="deflate"
        ) as dst:
            dst.write(arr, 1)

    burn_mask = np.isin(fuel, list(BURNABLE_CODES)) & valid_dem
    print(f"[{event_key}] grid={rows}x{cols} ({rows*cols:,} px), valid_dem={100*valid_dem.mean():.1f}%, burnable={100*burn_mask.mean():.1f}%")
    return {
        "shape": (rows, cols),
        "transform": tr,
        "fuels": {"dusuk": fuel},
        "slope": slope_deg,
        "aspect": aspect_deg,
        "valid_dem": valid_dem,
        "burn_mask": burn_mask,
    }


def vector_mean_wind(csv_path: Path, t_start: str, n_hours: int = 24) -> tuple[float, float]:
    df = pd.read_csv(csv_path)
    df["dt"] = pd.to_datetime(df["time"])
    w = df[df["dt"] >= pd.Timestamp(t_start)].head(n_hours)
    spd = w["wind_speed_10m"].to_numpy(dtype=float)
    d_rad = np.radians(w["wind_direction_10m"].to_numpy(dtype=float))
    # wind_direction_10m is meteorological "from" direction (0=N, 90=E)
    # u = -spd * sin(dir), v = -spd * cos(dir)
    u_mean = float(np.mean(-spd * np.sin(d_rad)))
    v_mean = float(np.mean(-spd * np.cos(d_rad)))
    w_mean = math.hypot(u_mean, v_mean)
    dir_from = (math.degrees(math.atan2(-u_mean, -v_mean))) % 360.0
    return w_mean, dir_from


def sample_ignition_points(
    event_key: str,
    ctx: dict,
    center_lat: float,
    center_lon: float,
    radius_m: float,
    n_extra: int,
    include_nearest: bool,
    seed: int = 42,
) -> pd.DataFrame:
    tr = ctx["transform"]
    rows, cols = ctx["shape"]
    bmask = ctx["burn_mask"]
    pt_5253 = gpd.GeoSeries([gpd.points_from_xy([center_lon], [center_lat])[0]], crs="EPSG:4326").to_crs("EPSG:5253").iloc[0]
    cx, cy = pt_5253.x, pt_5253.y

    rr, cc = np.where(bmask)
    xs = tr.c + (cc + 0.5) * tr.a
    ys = tr.f + (rr + 0.5) * tr.e
    dists = np.hypot(xs - cx, ys - cy)

    pts_rows = []
    used_idx = set()
    if include_nearest:
        i0 = int(np.argmin(dists))
        used_idx.add(i0)
        pts_rows.append({"id": f"{event_key}_ign_0", "row": int(rr[i0]), "col": int(cc[i0]), "x_5253": float(xs[i0]), "y_5253": float(ys[i0]), "dist_to_ref_m": float(dists[i0])})

    cand = np.where(dists <= radius_m)[0]
    cand = np.array([i for i in cand if i not in used_idx], dtype=int)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(cand, size=min(n_extra, len(cand)), replace=False)
    for k_i, idx in enumerate(chosen, start=1 if include_nearest else 0):
        pts_rows.append({"id": f"{event_key}_ign_{k_i}", "row": int(rr[idx]), "col": int(cc[idx]), "x_5253": float(xs[idx]), "y_5253": float(ys[idx]), "dist_to_ref_m": float(dists[idx])})

    df = pd.DataFrame(pts_rows)
    df.to_csv(OUT_TBL / f"dogrulama_cikis_noktalari_{event_key}.csv", index=False)
    print(f"[{event_key}] {len(df)} cikis noktasi secildi (merkez=({center_lat:.4f},{center_lon:.4f}), yaricap={radius_m} m)")
    return df


def main() -> None:
    dem_e026, wc_e024 = ensure_e026_tiles()
    dem_e027 = ROOT / "data/raw/Copernicus_DSM_COG_10_N38_00_E027_00_DEM.tif"
    wc_e027 = ROOT / "data/raw/ESA_WorldCover_10m_2021_v200_N36E027_Map.tif"

    ctx_buca = build_event_grid("buca2025", OUT_GEO / "effis_buca2025.gpkg", [dem_e027], [wc_e027])
    ctx_mend = build_event_grid("menderes2025", OUT_GEO / "effis_menderes_seferihisar2025.gpkg", [dem_e026, dem_e027], [wc_e024, wc_e027])

    wb, db = vector_mean_wind(OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00", 24)
    wm, dm = vector_mean_wind(OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00", 24)
    print(f"\n=== D1: ILK 24 SAAT VEKTOREL ORTALAMA RUZGAR ===")
    print(f"  Buca (07-03 16:00 +24h): {wb:.2f} km/h, {db:.1f} deg")
    print(f"  Menderes-Seferihisar (06-29 13:00 +24h): {wm:.2f} km/h, {dm:.1f} deg")

    # D2: Menderes ilk in-EFFIS FIRMS (38.1757, 26.9643) -> en yakin + 8 nokta (500 m)
    pts_mend = sample_ignition_points("menderes2025", ctx_mend, 38.1757, 26.9643, 500.0, 8, include_nearest=True, seed=42)

    # D2: Buca Olduruk koordinati haberlerde yok -> EFFIS poligonunun kuzeydoğu (ruzgarustu) ucu cevresi 1 km'den 25 nokta
    eff_b = gpd.read_file(OUT_GEO / "effis_buca2025.gpkg").to_crs("EPSG:4326")
    # Kuzeydogu ucu: en yuksek (lat + lon) veya EFFIS kuzey sinirindaki nokta
    geom_b = eff_b.geometry.iloc[0]
    if geom_b.geom_type == "MultiPolygon":
        geom_b = max(geom_b.geoms, key=lambda g: g.area)
    coords = np.array(geom_b.exterior.coords)
    # Ruzgar ~14 deg'den (KKD) esiyor -> ruzgarustu uc: max(lat) civari
    ne_idx = int(np.argmax(coords[:, 1] + 0.5 * coords[:, 0]))
    buca_ne_lon, buca_ne_lat = float(coords[ne_idx, 0]), float(coords[ne_idx, 1])
    pts_buca = sample_ignition_points("buca2025", ctx_buca, buca_ne_lat, buca_ne_lon, 1000.0, 25, include_nearest=False, seed=42)

    # D0: Zamanlama olcumu (1 graph + 1 dijkstra per event)
    v3 = pd.read_csv(OUT_TBL / "mtt_kosu_matrisi_v3.csv")
    mr = v3[(v3["mahalle"] == "Zafer") & (v3["period"] == "Gunduz") & (v3["moisture_level"] == "tipik")].iloc[0]

    print("\n=== D0: MALIYET / SURE OLCUMU ===")
    for lbl, ctx, u, d, pts in [
        ("Buca", ctx_buca, wb, db, pts_buca),
        ("Menderes", ctx_mend, wm, dm, pts_mend),
    ]:
        t0 = time.perf_counter()
        g = m34.build_custom_graph(ctx, "dusuk", mr, u, d, 1.00, use_slope=True)
        tg = time.perf_counter() - t0
        t1 = time.perf_counter()
        ign = int(pts.iloc[0]["row"]) * ctx["shape"][1] + int(pts.iloc[0]["col"])
        _ = dijkstra(csgraph=g, directed=True, indices=[ign], min_only=True)
        td = time.perf_counter() - t1
        # 6 waf degeri icin graf + len(pts) dijkstra (k sadece bolme)
        est_s = 6 * (tg + len(pts) * td)
        print(f"  {lbl}: build_graph={tg:.2f}s, 1_dijkstra={td:.2f}s, 6 waf x {len(pts)} nokta (30 waf-k hucresi) tahmini={est_s:.1f}s ({est_s/60:.2f} dk)")


if __name__ == "__main__":
    main()
