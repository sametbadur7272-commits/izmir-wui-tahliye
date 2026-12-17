"""Aşama 4.1c: LTBJ gözlemi ile ERA5-Land rüzgâr/hava karşılaştırması.
- (38.3, 27.2) Ana hücre + (38.3, 27.1) Duyarlılık hücresi.
- VRB hızda kalır, yön dağılımından çıkar; hamle boş=0 sayılmaz.
- Düzeltme katsayısı uygulanmaz.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import cdsapi
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
TS_DIR = ROOT / "data" / "raw" / "era5_ts"
LTBJ_RAW = ROOT / "data" / "raw" / "ltbj" / "ltbj_asos_2010_2025_raw.csv"
OUT_DIR = ROOT / "outputs" / "tables"

ERA5_CELLS = [
    ("Ana_38.3_27.2", 38.3, 27.2),
    ("Duyarlilik_38.3_27.1", 38.3, 27.1),
]

SECTORS_8 = [
    ("N", 337.5, 22.5),
    ("NE", 22.5, 67.5),
    ("E", 67.5, 112.5),
    ("SE", 112.5, 157.5),
    ("S", 157.5, 202.5),
    ("SW", 202.5, 247.5),
    ("W", 247.5, 292.5),
    ("NW", 292.5, 337.5),
]


def dir_to_8sector(deg: np.ndarray) -> np.ndarray:
    out = np.full(len(deg), None, dtype=object)
    valid = ~np.isnan(deg)
    d = deg[valid]
    s = np.empty(len(d), dtype=object)
    s[(d >= 337.5) | (d < 22.5)] = "N"
    for name, lo, hi in SECTORS_8[1:]:
        s[(d >= lo) & (d < hi)] = name
    out[valid] = s
    return out


def ensure_era5_point(lat: float, lon: float) -> Path:
    out_nc = TS_DIR / f"era5_ts_{lat:.1f}_{lon:.1f}.nc"
    if out_nc.exists() and out_nc.stat().st_size > 0:
        return out_nc
    TS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dl = TS_DIR / f"_dl_{lat:.1f}_{lon:.1f}.zip"
    if tmp_dl.exists():
        tmp_dl.unlink()
    client = cdsapi.Client(quiet=True)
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
        str(tmp_dl),
    )
    tmp_dir = TS_DIR / f"_tmp_{out_nc.stem}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(tmp_dl, "r") as zf:
        zf.extractall(tmp_dir)
    nc_files = sorted(tmp_dir.glob("*.nc"))
    datasets = [xr.open_dataset(f) for f in nc_files]
    merged = xr.merge(datasets, compat="override")
    merged.to_netcdf(out_nc)
    merged.close()
    for ds in datasets:
        ds.close()
    shutil.rmtree(tmp_dir)
    tmp_dl.unlink()
    return out_nc


def check_era5_quality(nc_path: Path, lat: float, lon: float) -> dict:
    ds = xr.open_dataset(nc_path)
    tcol = "valid_time" if "valid_time" in ds.coords else "time"
    times = pd.to_datetime(ds[tcol].values)
    res = {
        "file": nc_path.name,
        "lat": float(ds["latitude"].values.flat[0]),
        "lon": float(ds["longitude"].values.flat[0]),
        "size_bytes": nc_path.stat().st_size,
        "n_hours": len(times),
        "nan_u10": int(np.isnan(ds["u10"].values).sum()),
        "nan_v10": int(np.isnan(ds["v10"].values).sum()),
        "nan_t2m": int(np.isnan(ds["t2m"].values).sum()),
        "nan_d2m": int(np.isnan(ds["d2m"].values).sum()),
    }
    ds.close()
    return res


def load_era5_df(nc_path: Path) -> pd.DataFrame:
    ds = xr.open_dataset(nc_path)
    tcol = "valid_time" if "valid_time" in ds.coords else "time"
    df = pd.DataFrame(
        {
            "utc": pd.to_datetime(ds[tcol].values),
            "u10": ds["u10"].values.squeeze(),
            "v10": ds["v10"].values.squeeze(),
            "t_era5": ds["t2m"].values.squeeze() - 273.15,
            "td_era5": ds["d2m"].values.squeeze() - 273.15,
        }
    )
    ds.close()
    df["ws_era5"] = np.hypot(df["u10"], df["v10"]) * 3.6
    df["wdir_era5"] = (np.degrees(np.arctan2(-df["u10"], -df["v10"])) + 360.0) % 360.0
    df["rh_era5"] = 100.0 * np.exp((17.625 * df["td_era5"]) / (243.04 + df["td_era5"])) / np.exp(
        (17.625 * df["t_era5"]) / (243.04 + df["t_era5"])
    )
    return df


def match_ltbj_to_hours(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Her tam UTC saate en yakın (+-20 dk) LTBJ raporunu eşler."""
    df = raw_df.copy()
    df["utc"] = pd.to_datetime(df["valid"])
    df = df.sort_values("utc").reset_index(drop=True)
    df["target_utc"] = df["utc"].dt.round("1h")
    df["abs_diff_s"] = (df["utc"] - df["target_utc"]).abs().dt.total_seconds()
    df = df[df["abs_diff_s"] <= 1200].copy()  # +-20 dk
    df = df.sort_values(["target_utc", "abs_diff_s"]).drop_duplicates("target_utc", keep="first")

    df["ws_obs"] = pd.to_numeric(df["sknt"], errors="coerce") * 1.852
    df["gust_obs"] = pd.to_numeric(df["gust"], errors="coerce") * 1.852
    df["wdir_obs"] = pd.to_numeric(df["drct"], errors="coerce")
    df["t_obs"] = pd.to_numeric(df["tmpc"], errors="coerce")
    df["td_obs"] = pd.to_numeric(df["dwpc"], errors="coerce")
    df["rh_obs"] = 100.0 * np.exp((17.625 * df["td_obs"]) / (243.04 + df["td_obs"])) / np.exp(
        (17.625 * df["t_obs"]) / (243.04 + df["t_obs"])
    )
    df["is_calm_obs"] = df["ws_obs"] == 0.0
    # Yön dağılımı için: wdir_obs dolu VE sakin değil (sknt > 0)
    df["valid_dir_obs"] = df["wdir_obs"].notna() & (~df["is_calm_obs"])
    return df[
        [
            "target_utc",
            "utc",
            "abs_diff_s",
            "ws_obs",
            "gust_obs",
            "wdir_obs",
            "t_obs",
            "rh_obs",
            "is_calm_obs",
            "valid_dir_obs",
        ]
    ].rename(columns={"target_utc": "utc_hour", "utc": "obs_utc"})


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(LTBJ_RAW, low_memory=False)
    raw["utc"] = pd.to_datetime(raw["valid"])
    jja_raw = raw[raw["utc"].dt.month.isin([6, 7, 8])].copy()

    # VRB ayrımı (rüzgâr grubu)
    m_vrb_wind = jja_raw["metar"].astype(str).str.contains(r"\bVRB\d{2}(?:G\d{2})?KT\b", regex=True)
    m_ddd_v_ddd = jja_raw["metar"].astype(str).str.contains(r"\b\d{3}V\d{3}\b", regex=True)
    print("=== VRB AYRIMI (LTBJ JJA HAM RAPORLAR, n={}) ===".format(len(jja_raw)))
    print(f"VRBffKT (rüzgâr grubu): {int(m_vrb_wind.sum())}")
    print(f"dddVddd (değişken yön aralığı): {int(m_ddd_v_ddd.sum())}")
    print(f"Her ikisi de olmayan ama drct boş: {int((~m_vrb_wind & jja_raw['drct'].isna()).sum())}")
    print("\n--- 5 ÖRNEK VRBffKT METAR ---")
    for s in jja_raw.loc[m_vrb_wind, "metar"].head(5):
        print(" ", s)
    print("--- 5 ÖRNEK dddVddd METAR ---")
    for s in jja_raw.loc[m_ddd_v_ddd, "metar"].head(5):
        print(" ", s)

    # (38.3, 27.1) indir ve kontrol et
    p271 = ensure_era5_point(38.3, 27.1)
    q271 = check_era5_quality(p271, 38.3, 27.1)
    print("\n=== YENİ HÜCRE (38.3, 27.1) KALİTE KONTROLÜ ===")
    print(q271)

    obs_matched = match_ltbj_to_hours(raw)

    comp_rows = []
    dir8_rows = []
    yearly_rows = []
    event_frames = []

    for cell_name, lat, lon in ERA5_CELLS:
        era5_df = load_era5_df(TS_DIR / f"era5_ts_{lat:.1f}_{lon:.1f}.nc")
        m = pd.merge(obs_matched, era5_df, left_on="utc_hour", right_on="utc", how="inner")
        m["local"] = m["utc_hour"] + pd.Timedelta(hours=3)
        m = m[m["local"].dt.month.isin([6, 7, 8])].copy()
        m["year"] = m["local"].dt.year
        m["date"] = m["local"].dt.date
        m["hour"] = m["local"].dt.hour

        for period, mask in [
            ("Gunduz_10_18", (m["hour"] >= 10) & (m["hour"] <= 18)),
            ("Gece_22_06", (m["hour"] >= 22) | (m["hour"] <= 6)),
        ]:
            sub = m[mask].copy()
            valid_ws = sub.dropna(subset=["ws_obs", "ws_era5"])
            valid_trh = sub.dropna(subset=["t_obs", "t_era5", "rh_obs", "rh_era5"])
            valid_dir = sub[sub["valid_dir_obs"]].copy()

            n_calm = int(sub["is_calm_obs"].sum())
            n_drct_na = int(sub["wdir_obs"].isna().sum())

            n_era5 = ((valid_dir["wdir_era5"] >= 315) | (valid_dir["wdir_era5"] <= 45)).mean() * 100.0
            n_obs = ((valid_dir["wdir_obs"] >= 315) | (valid_dir["wdir_obs"] <= 45)).mean() * 100.0

            diff_ws = valid_ws["ws_era5"] - valid_ws["ws_obs"]
            comp_rows.append(
                {
                    "cell": cell_name,
                    "period": period,
                    "n_eslesen": len(sub),
                    "n_ws_gecerli": len(valid_ws),
                    "n_sakin_0kt": n_calm,
                    "n_yon_bos": n_drct_na,
                    "n_yon_gecerli": len(valid_dir),
                    "era5_p50_kmh": round(float(np.percentile(valid_ws["ws_era5"], 50)), 2),
                    "era5_p90_kmh": round(float(np.percentile(valid_ws["ws_era5"], 90)), 2),
                    "era5_p95_kmh": round(float(np.percentile(valid_ws["ws_era5"], 95)), 2),
                    "obs_p50_kmh": round(float(np.percentile(valid_ws["ws_obs"], 50)), 2),
                    "obs_p90_kmh": round(float(np.percentile(valid_ws["ws_obs"], 90)), 2),
                    "obs_p95_kmh": round(float(np.percentile(valid_ws["ws_obs"], 95)), 2),
                    "ws_yanlilik_kmh": round(float(diff_ws.mean()), 2),
                    "ws_mae_kmh": round(float(diff_ws.abs().mean()), 2),
                    "ws_korelasyon": round(float(valid_ws["ws_era5"].corr(valid_ws["ws_obs"])), 3),
                    "kuzey_era5_pct": round(float(n_era5), 1),
                    "kuzey_obs_pct": round(float(n_obs), 1),
                    "t_yanlilik_c": round(float((valid_trh["t_era5"] - valid_trh["t_obs"]).mean()), 2),
                    "rh_yanlilik_pct": round(float((valid_trh["rh_era5"] - valid_trh["rh_obs"]).mean()), 1),
                }
            )

            s_era5 = pd.Series(dir_to_8sector(valid_dir["wdir_era5"].values)).value_counts()
            s_obs = pd.Series(dir_to_8sector(valid_dir["wdir_obs"].values)).value_counts()
            for src, vc in [("ERA5", s_era5), ("LTBJ", s_obs)]:
                row_d = {
                    "cell": cell_name,
                    "period": period,
                    "kaynak": src,
                    "n_yon_gecerli": len(valid_dir),
                    "n_sakin_0kt": n_calm,
                    "n_yon_bos": n_drct_na,
                }
                for sn, _, _ in SECTORS_8:
                    row_d[f"{sn}_pct"] = round(vc.get(sn, 0) / len(valid_dir) * 100.0, 1)
                dir8_rows.append(row_d)

            # Yıl bazında yanlılık ve P95
            for y, ysub in valid_ws.groupby("year"):
                yearly_rows.append(
                    {
                        "cell": cell_name,
                        "period": period,
                        "year": int(y),
                        "n": len(ysub),
                        "n_sakin": int(ysub["is_calm_obs"].sum()),
                        "n_yon_bos": int(ysub["wdir_obs"].isna().sum()),
                        "obs_p95_kmh": round(float(np.percentile(ysub["ws_obs"], 95)), 2),
                        "era5_p95_kmh": round(float(np.percentile(ysub["ws_era5"], 95)), 2),
                        "yanlilik_kmh": round(float((ysub["ws_era5"] - ysub["ws_obs"]).mean()), 2),
                    }
                )

        # 5. Olay günleri
        ev_dates = [pd.to_datetime(d).date() for d in ["2025-06-27", "2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"]]
        ev = m[m["date"].isin(ev_dates)].sort_values("local").copy()
        ev["cell"] = cell_name
        ev_out = ev[
            [
                "cell",
                "local",
                "ws_obs",
                "gust_obs",
                "wdir_obs",
                "t_obs",
                "rh_obs",
                "ws_era5",
                "wdir_era5",
                "t_era5",
                "rh_era5",
            ]
        ].copy()
        for c in ["ws_obs", "gust_obs", "t_obs", "ws_era5", "t_era5"]:
            ev_out[c] = ev_out[c].round(2)
        for c in ["rh_obs", "rh_era5", "wdir_era5"]:
            ev_out[c] = ev_out[c].round(1)
        event_frames.append(ev_out)

    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "ltbj_era5_ozet_karsilastirma.csv", index=False)
    pd.DataFrame(dir8_rows).to_csv(OUT_DIR / "ltbj_era5_yon8.csv", index=False)
    pd.DataFrame(yearly_rows).to_csv(OUT_DIR / "ltbj_era5_yillik_yanlilik_p95.csv", index=False)
    pd.concat(event_frames, ignore_index=True).to_csv(OUT_DIR / "ltbj_olay_gunleri_saatlik.csv", index=False)

    print("\n=== 4. KARŞILAŞTIRMA ÖZETİ ===")
    print(pd.DataFrame(comp_rows).to_string(index=False))
    print("\n=== 4B. 8 YÖNLÜ DAĞILIM (%) ===")
    print(pd.DataFrame(dir8_rows).to_string(index=False))


if __name__ == "__main__":
    main()
