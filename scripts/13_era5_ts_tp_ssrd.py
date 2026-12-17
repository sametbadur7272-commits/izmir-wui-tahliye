"""Aşama 4.1b-2: 5 nokta için total_precipitation ve surface_solar_radiation_downwards indirme ve de-accumulated kontrolü."""

from __future__ import annotations

import shutil
import time
import zipfile
from pathlib import Path

import cdsapi
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
TS_DIR = ROOT / "data" / "raw" / "era5_ts"
GRID_DIR = ROOT / "data" / "raw" / "era5"

POINTS = [
    ("Yakakoy", 38.5, 27.3),
    ("Buca_NE", 38.4, 27.3),
    ("Buca_SE", 38.3, 27.3),
    ("Buca_NW", 38.4, 27.2),
    ("Buca_SW", 38.3, 27.2),
]


def _extract_to_nc(dl_path: Path, out_nc: Path) -> None:
    if zipfile.is_zipfile(dl_path):
        tmp_dir = TS_DIR / f"_tmp_{out_nc.stem}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dl_path, "r") as zf:
            zf.extractall(tmp_dir)
        nc_files = sorted(tmp_dir.glob("*.nc"))
        datasets = [xr.open_dataset(f) for f in nc_files]
        merged = xr.merge(datasets, compat="override")
        merged.to_netcdf(out_nc)
        merged.close()
        for ds in datasets:
            ds.close()
        shutil.rmtree(tmp_dir)
        dl_path.unlink()
    else:
        dl_path.rename(out_nc)


def main() -> None:
    TS_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client(quiet=True)

    check_rows = []
    for label, lat, lon in POINTS:
        out_nc = TS_DIR / f"era5_ts_tp_ssrd_{lat:.1f}_{lon:.1f}.nc"
        if not (out_nc.exists() and out_nc.stat().st_size > 0):
            tmp_dl = TS_DIR / f"_dl_tp_ssrd_{lat:.1f}_{lon:.1f}.zip"
            if tmp_dl.exists():
                tmp_dl.unlink()
            t0 = time.time()
            client.retrieve(
                "reanalysis-era5-land-timeseries",
                {
                    "variable": [
                        "total_precipitation",
                        "surface_solar_radiation_downwards",
                    ],
                    "location": {"longitude": lon, "latitude": lat},
                    "date": ["2010-01-01/2025-12-31"],
                    "data_format": "netcdf",
                },
                str(tmp_dl),
            )
            _extract_to_nc(tmp_dl, out_nc)
            print(f"İndirildi ({label}): {out_nc.name} | {out_nc.stat().st_size} B | {round(time.time()-t0, 2)} sn", flush=True)
        else:
            print(f"Mevcut ({label}): {out_nc.name}", flush=True)

        ds = xr.open_dataset(out_nc)
        tcol = "valid_time" if "valid_time" in ds.coords else "time"
        times = pd.to_datetime(ds[tcol].values) + pd.Timedelta(hours=3)  # UTC+3
        hours = times.hour
        tp = ds["tp"].values.squeeze()
        ssrd = ds["ssrd"].values.squeeze()
        tp_unit = ds["tp"].attrs.get("units", "?")
        ssrd_unit = ds["ssrd"].attrs.get("units", "?")
        night_mask = (hours >= 22) | (hours <= 4)
        check_rows.append(
            {
                "label": label,
                "lat": lat,
                "lon": lon,
                "n_hours": len(times),
                "tp_unit": tp_unit,
                "tp_nan": int(np.isnan(tp).sum()),
                "tp_neg": int((tp < 0).sum()),
                "tp_min": float(np.nanmin(tp)),
                "tp_max": float(np.nanmax(tp)),
                "ssrd_unit": ssrd_unit,
                "ssrd_nan": int(np.isnan(ssrd).sum()),
                "ssrd_neg": int((ssrd < 0).sum()),
                "ssrd_min": float(np.nanmin(ssrd)),
                "ssrd_max": float(np.nanmax(ssrd)),
                "ssrd_night_max": float(np.nanmax(ssrd[night_mask])),
                "ssrd_night_p99": float(np.nanpercentile(ssrd[night_mask], 99)),
            }
        )
        ds.close()

    print("\n=== YAĞIŞ & RADYASYON KONTROL ===")
    print(pd.DataFrame(check_rows).to_string(index=False))

    # 2010-06 (38.4, 27.3) de-accumulated kontrolü: günlük toplamlar ve saatlik profil
    ds_p = xr.open_dataset(TS_DIR / "era5_ts_tp_ssrd_38.4_27.3.nc")
    tcol = "valid_time" if "valid_time" in ds_p.coords else "time"
    df_p = pd.DataFrame(
        {
            "utc": pd.to_datetime(ds_p[tcol].values),
            "tp_mm": ds_p["tp"].values.squeeze() * 1000.0,
            "ssrd_jm2": ds_p["ssrd"].values.squeeze(),
        }
    )
    ds_p.close()
    sub_1006 = df_p[(df_p["utc"] >= "2010-06-01") & (df_p["utc"] < "2010-07-01")].copy()
    sub_1006["utc_date"] = sub_1006["utc"].dt.date
    sub_1006["utc_hour"] = sub_1006["utc"].dt.hour
    daily_1006 = sub_1006.groupby("utc_date").agg(
        tp_gunluk_toplam_mm=("tp_mm", "sum"),
        ssrd_gunluk_toplam_MJm2=("ssrd_jm2", lambda x: x.sum() / 1e6),
        ssrd_h00_jm2=("ssrd_jm2", lambda x: x.iloc[0]),
        ssrd_h12_jm2=("ssrd_jm2", lambda x: x.iloc[12]),
        ssrd_h23_jm2=("ssrd_jm2", lambda x: x.iloc[23]),
    ).reset_index()
    print("\n=== 2010-06 (38.4, 27.3) GÜNLÜK TOPLAMLAR (İLK 10 GÜN, UTC) ===")
    print(daily_1006.head(10).to_string(index=False))
    print(f"2010-06 toplam yağış (mm): {daily_1006['tp_gunluk_toplam_mm'].sum():.2f}, maks günlük MJ/m2: {daily_1006['ssrd_gunluk_toplam_MJm2'].max():.2f}")


if __name__ == "__main__":
    main()
