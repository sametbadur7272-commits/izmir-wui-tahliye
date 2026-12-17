"""ERA5-Land hourly time-series indirme ve doğrulama betiği.
- 5 nokta: (38.5, 27.3) Yakaköy; (38.4, 27.3), (38.3, 27.3), (38.4, 27.2), (38.3, 27.2) Buca.
- Tüm 2010-2025 serisi kalite kontrolü, aylık grid dosyalarıyla karşılaştırma,
  ve 4 Buca hücresinin Haz-Ağu (UTC+3) gündüz/gece meteoroloji + mahalle mesafe karşılaştırması.
"""

from __future__ import annotations

import shutil
import time
import zipfile
from pathlib import Path

import cdsapi
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Geod
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parent.parent
TS_DIR = ROOT / "data" / "raw" / "era5_ts"
GRID_DIR = ROOT / "data" / "raw" / "era5"
STUDY_GPKG = ROOT / "data" / "processed" / "study_areas.gpkg"

POINTS = [
    ("Yakakoy", 38.5, 27.3),
    ("Buca_NE", 38.4, 27.3),
    ("Buca_SE", 38.3, 27.3),
    ("Buca_NW", 38.4, 27.2),
    ("Buca_SW", 38.3, 27.2),
]

BUCA_POINTS = [p for p in POINTS if p[0].startswith("Buca_")]
VARS = ["u10", "v10", "t2m", "d2m"]


def _merge_zip_to_nc(zip_path: Path, out_nc: Path) -> None:
    tmp_dir = TS_DIR / f"_tmp_{out_nc.stem}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_dir)
    nc_files = sorted(tmp_dir.glob("*.nc"))
    if not nc_files:
        raise RuntimeError(f"Zip içinde .nc bulunamadı: {zip_path.name}")
    datasets = [xr.open_dataset(f) for f in nc_files]
    merged = xr.merge(datasets, compat="override")
    merged.to_netcdf(out_nc)
    merged.close()
    for ds in datasets:
        ds.close()
    shutil.rmtree(tmp_dir)


def ensure_point_downloaded(label: str, lat: float, lon: float, client: cdsapi.Client) -> tuple[Path, float | None]:
    out_nc = TS_DIR / f"era5_ts_{lat:.1f}_{lon:.1f}.nc"
    if out_nc.exists() and out_nc.stat().st_size > 0:
        print(f"Mevcut: {out_nc.name} ({out_nc.stat().st_size} B)", flush=True)
        return out_nc, None

    # Eğer (38.4, 27.3) için önceki zip varsa onu dönüştür
    legacy_zip = TS_DIR / f"era5_land_ts_buca_{lat:.1f}_{lon:.1f}_2010_2025.zip"
    if legacy_zip.exists():
        _merge_zip_to_nc(legacy_zip, out_nc)
        print(f"Önceki arşivden birleştirildi: {out_nc.name} ({out_nc.stat().st_size} B)", flush=True)
        return out_nc, None

    tmp_zip = TS_DIR / f"_dl_{lat:.1f}_{lon:.1f}.zip"
    if tmp_zip.exists():
        tmp_zip.unlink()

    print(f"İndiriliyor ({label}): lat={lat}, lon={lon} ...", flush=True)
    t0 = time.time()
    client.retrieve(
        "reanalysis-era5-land-timeseries",
        {
            "variable": [
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
                "2m_temperature",
                "2m_dewpoint_temperature",
            ],
            "location": {"longitude": lon, "latitude": lat},
            "date": ["2010-01-01/2025-12-31"],
            "data_format": "netcdf",
        },
        str(tmp_zip),
    )
    elapsed = round(time.time() - t0, 2)
    if zipfile.is_zipfile(tmp_zip):
        _merge_zip_to_nc(tmp_zip, out_nc)
        tmp_zip.unlink()
    else:
        tmp_zip.rename(out_nc)
    print(f"Tamamlandı ({label}): {out_nc.name} | {out_nc.stat().st_size} B | {elapsed} sn", flush=True)
    return out_nc, elapsed


def check_series_quality(nc_path: Path, label: str, lat: float, lon: float) -> dict:
    ds = xr.open_dataset(nc_path)
    tcol = "valid_time" if "valid_time" in ds.coords else "time"
    times = pd.to_datetime(ds[tcol].values)
    expected = pd.date_range("2010-01-01 00:00:00", "2025-12-31 23:00:00", freq="1h")
    n_actual = len(times)
    n_dup = int(times.duplicated().sum())
    missing = len(expected.difference(times))
    actual_lat = float(ds["latitude"].values.flat[0])
    actual_lon = float(ds["longitude"].values.flat[0])

    nan_counts = {}
    for v in VARS:
        nan_counts[v] = int(np.isnan(ds[v].values).sum()) if v in ds else -1

    ds.close()
    return {
        "label": label,
        "req_lat": lat,
        "req_lon": lon,
        "actual_lat": round(actual_lat, 5),
        "actual_lon": round(actual_lon, 5),
        "size_bytes": nc_path.stat().st_size,
        "n_hours": n_actual,
        "expected_hours": len(expected),
        "missing_hours": missing,
        "dup_hours": n_dup,
        **{f"nan_{v}": nan_counts[v] for v in VARS},
    }


def compare_with_monthly_grids(nc_paths: dict[tuple[float, float], Path]) -> list[dict]:
    grid_files = sorted(GRID_DIR.glob("era5_land_izmir_*.nc"))
    rows = []
    if not grid_files:
        return rows

    grid_datasets = [xr.open_dataset(gf) for gf in grid_files]
    for label, lat, lon in POINTS:
        ds_ts = xr.open_dataset(nc_paths[(lat, lon)])
        tcol = "valid_time" if "valid_time" in ds_ts.coords else "time"

        matched_total = 0
        max_diffs = {v: 0.0 for v in VARS}
        valid_months = 0

        for ds_g in grid_datasets:
            g_pt = ds_g.sel(latitude=lat, longitude=lon, method="nearest")
            g_times = g_pt[tcol].values
            sub_ts = ds_ts.sel({tcol: g_times})
            if all(int(g_pt[v].notnull().sum()) == 0 for v in VARS):
                continue
            valid_months += 1
            for v in VARS:
                mask = sub_ts[v].notnull().values.squeeze() & g_pt[v].notnull().values.squeeze()
                if v == VARS[0]:
                    matched_total += int(mask.sum())
                if mask.any():
                    diff = float(np.max(np.abs(sub_ts[v].values.squeeze()[mask] - g_pt[v].values.squeeze()[mask])))
                    if diff > max_diffs[v]:
                        max_diffs[v] = diff

        ds_ts.close()
        rows.append(
            {
                "label": label,
                "lat": lat,
                "lon": lon,
                "months": valid_months,
                "matched_hours": matched_total,
                **{f"max_diff_{v}": max_diffs[v] for v in VARS},
            }
        )

    for ds_g in grid_datasets:
        ds_g.close()
    return rows


def analyze_buca_summer(nc_paths: dict[tuple[float, float], Path]) -> list[dict]:
    rows = []
    for label, lat, lon in BUCA_POINTS:
        ds = xr.open_dataset(nc_paths[(lat, lon)])
        tcol = "valid_time" if "valid_time" in ds.coords else "time"
        df = pd.DataFrame(
            {
                "utc": pd.to_datetime(ds[tcol].values),
                "u10": ds["u10"].values.squeeze(),
                "v10": ds["v10"].values.squeeze(),
                "t2m_c": ds["t2m"].values.squeeze() - 273.15,
                "d2m_c": ds["d2m"].values.squeeze() - 273.15,
            }
        )
        ds.close()

        # Yerel saat UTC+3
        df["local"] = df["utc"] + pd.Timedelta(hours=3)
        df = df[df["local"].dt.month.isin([6, 7, 8])].copy()
        df["hour"] = df["local"].dt.hour
        df["ws_ms"] = np.hypot(df["u10"], df["v10"])
        df["ws_kmh"] = df["ws_ms"] * 3.6
        # Meteorolojik rüzgar yönü ("nereden" esiyor: 0=K, 90=D, 180=G, 270=B)
        df["wdir"] = (np.degrees(np.arctan2(-df["u10"], -df["v10"])) + 360.0) % 360.0
        df["is_north"] = (df["wdir"] >= 315.0) | (df["wdir"] <= 45.0)
        # Bağıl nem (%) - Alduchov & Eskridge (1996) Magnus formülü
        df["rh"] = 100.0 * np.exp((17.625 * df["d2m_c"]) / (243.04 + df["d2m_c"])) / np.exp(
            (17.625 * df["t2m_c"]) / (243.04 + df["t2m_c"])
        )

        subsets = {
            "Gunduz_10_18": df[(df["hour"] >= 10) & (df["hour"] <= 18)],
            "Gece_22_06": df[(df["hour"] >= 22) | (df["hour"] <= 6)],
        }
        for period, sub in subsets.items():
            rows.append(
                {
                    "label": label,
                    "lat": lat,
                    "lon": lon,
                    "period": period,
                    "n_hours": len(sub),
                    "ws_p50_ms": round(float(np.nanpercentile(sub["ws_ms"], 50)), 2),
                    "ws_p90_ms": round(float(np.nanpercentile(sub["ws_ms"], 90)), 2),
                    "ws_p95_ms": round(float(np.nanpercentile(sub["ws_ms"], 95)), 2),
                    "ws_p50_kmh": round(float(np.nanpercentile(sub["ws_kmh"], 50)), 2),
                    "ws_p90_kmh": round(float(np.nanpercentile(sub["ws_kmh"], 90)), 2),
                    "ws_p95_kmh": round(float(np.nanpercentile(sub["ws_kmh"], 95)), 2),
                    "north_pct": round(float(sub["is_north"].mean() * 100.0), 1),
                    "t2m_med_c": round(float(np.nanmedian(sub["t2m_c"])), 2),
                    "rh_med_pct": round(float(np.nanmedian(sub["rh"])), 1),
                }
            )
    return rows


def compute_buca_mahalle_distances() -> list[dict]:
    mah = gpd.read_file(STUDY_GPKG, layer="mahalleler")
    buca_mah = mah[mah["study_area"] == "buca"].copy()
    buca_wgs = buca_mah.to_crs(4326)
    geod = Geod(ellps="WGS84")

    rows = []
    for label, lat, lon in BUCA_POINTS:
        pt_proj = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(buca_mah.crs).iloc[0]
        row_data = {"label": label, "lat": lat, "lon": lon}
        for _, mrow in buca_mah.iterrows():
            mname = mrow["name"]
            poly_dist_km = round(float(mrow["geometry"].distance(pt_proj)) / 1000.0, 2)
            mwgs = buca_wgs.loc[buca_wgs["name"] == mname, "geometry"].iloc[0]
            cent = mwgs.centroid
            cent_dist_km = round(geod.inv(lon, lat, cent.x, cent.y)[2] / 1000.0, 2)
            row_data[f"{mname}_sinir_km"] = poly_dist_km
            row_data[f"{mname}_merkez_km"] = cent_dist_km
        rows.append(row_data)
    return rows


def main() -> None:
    TS_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client(quiet=True)

    nc_paths: dict[tuple[float, float], Path] = {}
    for label, lat, lon in POINTS:
        try:
            p, _ = ensure_point_downloaded(label, lat, lon, client)
            nc_paths[(lat, lon)] = p
        except Exception as exc:
            print(f"HATA ({label} {lat},{lon}): {type(exc).__name__}: {exc}", flush=True)

    print("\n=== 1. SERİ KALİTE KONTROLÜ (2010-2025) ===")
    q_rows = [check_series_quality(nc_paths[(lat, lon)], label, lat, lon) for label, lat, lon in POINTS if (lat, lon) in nc_paths]
    print(pd.DataFrame(q_rows).to_string(index=False))

    print("\n=== 2. AYLIK GRID DOSYALARIYLA KARŞILAŞTIRMA ===")
    c_rows = compare_with_monthly_grids(nc_paths)
    print(pd.DataFrame(c_rows).to_string(index=False))

    print("\n=== 3. BUCA 4 HÜCRE HAZ-AĞU (UTC+3) GÜNDÜZ/GECE ===")
    s_rows = analyze_buca_summer(nc_paths)
    print(pd.DataFrame(s_rows).to_string(index=False))

    print("\n=== 4. BUCA 4 HÜCRE -> 3 MAHALLE UZAKLIKLARI (km) ===")
    d_rows = compute_buca_mahalle_distances()
    print(pd.DataFrame(d_rows).to_string(index=False))


if __name__ == "__main__":
    main()
