"""Task 3a & 3d: Buca 2-4 Temmuz 2025 FIRMS zaman serisi ve ERA5 saatlik rüzgâr incelemesi (KOŞU YOK)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
VAL_DIR = ROOT / "data" / "processed" / "validation_2025"

# 3a) FIRMS Buca 2025-07-02..05 (MODIS + VIIRS SNPP; j1/j2 404)
eff_b = gpd.read_file(VAL_DIR / "effis_buca_2025.geojson").to_crs("EPSG:4326")
eff_u = eff_b.geometry.union_all()
minx, miny, maxx, maxy = eff_b.total_bounds

print("=== 3a) BUCA FIRMS TESPİTLERİ (EFFIS POLİGONU İÇİ / BBOX) ===")
all_det = []
for prod in ["modis", "viirs-snpp", "viirs-j1", "viirs-j2"]:
    u = f"https://firms.modaps.eosdis.nasa.gov/data/country/zips/{prod}_2025_Turkey.csv"
    try:
        df = pd.read_csv(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=20))
        sub = df[
            (df["latitude"] >= miny - 0.01) & (df["latitude"] <= maxy + 0.01)
            & (df["longitude"] >= minx - 0.01) & (df["longitude"] <= maxx + 0.01)
            & (df["acq_date"].isin(["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"]))
        ].copy()
        if not sub.empty:
            pts = gpd.GeoSeries.from_xy(sub["longitude"], sub["latitude"], crs="EPSG:4326")
            sub["in_effis"] = pts.within(eff_u).values
            sub["product"] = prod
            all_det.append(sub[["product", "acq_date", "acq_time", "satellite", "latitude", "longitude", "frp", "in_effis"]])
        print(f"  {prod}: bbox={len(sub)}, in_effis={int(sub['in_effis'].sum()) if len(sub) else 0}")
    except Exception as e:
        print(f"  {prod}: ERR ({e})")

if all_det:
    det_df = pd.concat(all_det, ignore_index=True).sort_values(["acq_date", "acq_time"])
    det_df["trt"] = pd.to_datetime(det_df["acq_date"] + " " + det_df["acq_time"].astype(str).str.zfill(4), format="%Y-%m-%d %H%M") + pd.Timedelta(hours=3)
    det_df.to_csv(VAL_DIR / "firms_buca_2025.csv", index=False)
    print("\n  Geçiş zamanları (UTC -> TRT):")
    grp = det_df.groupby(["product", "satellite", "acq_date", "acq_time", "trt"], as_index=False).agg(
        n_bbox=("in_effis", "count"), n_effis=("in_effis", "sum"), max_frp=("frp", "max")
    )
    print(grp.to_string(index=False))

# 3d) Buca ERA5 2025-07-03 12:00 - 2025-07-04 12:00 TRT (09:00 UTC 3 Jul - 09:00 UTC 4 Jul)
print("\n=== 3d) BUCA ERA5 SAATLİK RÜZGÂR (2025-07-03 12:00 - 2025-07-04 12:00 TRT) ===")
ds = xr.open_dataset(ROOT / "data/raw/era5_ts/era5_ts_38.4_27.2.nc")
t_col = "valid_time" if "valid_time" in ds else "time"
sub = ds.sel({t_col: slice("2025-07-03T09:00:00", "2025-07-04T09:00:00")})
edf = sub[["u10", "v10"]].to_dataframe().reset_index()
edf["trt"] = (pd.to_datetime(edf[t_col]) + pd.Timedelta(hours=3)).dt.strftime("%m-%d %H:%M")
edf["u10_kmh"] = np.hypot(edf["u10"], edf["v10"]) * 3.6
edf["wind_from_deg"] = (np.degrees(np.arctan2(-edf["u10"], -edf["v10"]))) % 360.0
edf.to_csv(VAL_DIR / "era5_buca_20250703_04.csv", index=False)
print(edf[["trt", "u10_kmh", "wind_from_deg"]].round(1).to_string(index=False))
ds.close()
