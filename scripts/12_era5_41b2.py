"""Aşama 4.1b-2: Günlük dağılım yüzdelikleri, Duyarlılık Eşiği C ve günlük yüksek tehlike sayımı.
- Yalnızca istatistik (yangın simülasyonu ve yakıt nemi hesabı YOK).
- Eski tablolar silinmez; yeni CSV'ler outputs/tables/ altına yazılır.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
TS_DIR = ROOT / "data" / "raw" / "era5_ts"
OUT_DIR = ROOT / "outputs" / "tables"

CELLS = [
    ("Yakakoy", "Ana_Yakakoy", 38.5, 27.3),
    ("Buca_NE_Kaynaklar", "Ana_Kaynaklar", 38.4, 27.3),
    ("Buca_SW_Zafer_Yildizlar", "Ana_Zafer_Yildizlar", 38.3, 27.2),
    ("Buca_SE", "Duyarlilik_Buca", 38.3, 27.3),
    ("Buca_NW", "Duyarlilik_Buca", 38.4, 27.2),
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
    out = np.empty(len(deg), dtype=object)
    out[(deg >= 337.5) | (deg < 22.5)] = "N"
    for name, lo, hi in SECTORS_8[1:]:
        out[(deg >= lo) & (deg < hi)] = name
    return out


def load_full_series(lat: float, lon: float) -> pd.DataFrame:
    ds = xr.open_dataset(TS_DIR / f"era5_ts_{lat:.1f}_{lon:.1f}.nc")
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
    df["local"] = df["utc"] + pd.Timedelta(hours=3)
    df["month"] = df["local"].dt.month
    df["year"] = df["local"].dt.year
    df["date"] = df["local"].dt.date
    df["hour"] = df["local"].dt.hour
    df["ws_kmh"] = np.hypot(df["u10"], df["v10"]) * 3.6
    df["wdir"] = (np.degrees(np.arctan2(-df["u10"], -df["v10"])) + 360.0) % 360.0
    df["sector8"] = dir_to_8sector(df["wdir"].values)
    df["rh"] = 100.0 * np.exp((17.625 * df["d2m_c"]) / (243.04 + df["d2m_c"])) / np.exp(
        (17.625 * df["t2m_c"]) / (243.04 + df["t2m_c"])
    )
    df["north_main"] = (df["wdir"] >= 315.0) | (df["wdir"] <= 45.0)
    df["north_sens"] = (df["wdir"] >= 292.5) | (df["wdir"] <= 67.5)
    return df


def build_daily_windows(df: pd.DataFrame) -> pd.DataFrame:
    """2010-2025 Haz-Ağu için tam 9 saatlik gündüz (D 10-18) ve D gecesi (D 22:00 - D+1 06:00) pencereleri."""
    jja = df[df["month"].isin([6, 7, 8])].copy()
    # Gündüz: D 10..18
    day_sub = jja[(jja["hour"] >= 10) & (jja["hour"] <= 18)]
    g_day = (
        day_sub.groupby("date")
        .agg(
            n_hours=("hour", "count"),
            max_ws=("ws_kmh", "max"),
            min_rh=("rh", "min"),
            max_t=("t2m_c", "max"),
        )
        .reset_index()
    )
    g_day["period"] = "Gunduz_10_18"
    g_day = g_day[g_day["n_hours"] == 9].copy()

    # D gecesi: D 22:00 - D+1 06:00 -> (local - 22h) tarihine göre grupla, ilk 9 saat (0..8)
    df_night = df.copy()
    df_night["night_shift"] = df_night["local"] - pd.Timedelta(hours=22)
    df_night["night_date"] = df_night["night_shift"].dt.date
    df_night["night_hr"] = df_night["night_shift"].dt.hour
    # D tarihi Haz-Ağu içinde olmalı, saatler 22..23 (D) ve 00..06 (D+1) -> night_hr 0..8
    n_sub = df_night[
        (pd.to_datetime(df_night["night_date"]).dt.month.isin([6, 7, 8]))
        & (df_night["night_hr"] <= 8)
    ]
    g_night = (
        n_sub.groupby("night_date")
        .agg(
            n_hours=("hour", "count"),
            max_ws=("ws_kmh", "max"),
            min_rh=("rh", "min"),
            max_t=("t2m_c", "max"),
        )
        .reset_index()
        .rename(columns={"night_date": "date"})
    )
    g_night["period"] = "Gece_D22_D1_06"
    g_night = g_night[g_night["n_hours"] == 9].copy()

    out = pd.concat([g_day, g_night], ignore_index=True)
    out["year"] = pd.to_datetime(out["date"]).dt.year
    return out


def wind_stats(sub: pd.DataFrame) -> dict:
    n = len(sub)
    if n == 0:
        return {"n": 0, "p50": np.nan, "p90": np.nan, "p95": np.nan}
    return {
        "n": n,
        "p50": round(float(np.percentile(sub["ws_kmh"], 50)), 2),
        "p90": round(float(np.percentile(sub["ws_kmh"], 90)), 2),
        "p95": round(float(np.percentile(sub["ws_kmh"], 95)), 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    event_specs = {
        (38.5, 27.3): ["2025-06-27"],
        (38.4, 27.3): ["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"],
        (38.3, 27.2): ["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"],
        (38.3, 27.3): ["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"],
        (38.4, 27.2): ["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"],
    }

    ev_daily_rows = []
    c_thresh_rows = []
    c_wind_rows = []
    c_dir8_rows = []
    daily_count_rows = []
    daily_yearly_rows = []

    for cell_id, role, lat, lon in CELLS:
        df = load_full_series(lat, lon)
        win = build_daily_windows(df)

        # 1. Olay günü günlük dağılım yüzdelikleri
        for d_str in event_specs[(lat, lon)]:
            d_obj = pd.to_datetime(d_str).date()
            for period in ["Gunduz_10_18", "Gece_D22_D1_06"]:
                ref = win[win["period"] == period]
                row = ref[ref["date"] == d_obj]
                if row.empty:
                    continue
                r = row.iloc[0]
                ev_daily_rows.append(
                    {
                        "cell_id": cell_id,
                        "role": role,
                        "date": d_str,
                        "period": period,
                        "n_gunluk_dagilim": int(len(ref)),
                        "max_ws_kmh": round(float(r["max_ws"]), 2),
                        "max_ws_gunluk_yuzdelik": round(float((ref["max_ws"] <= r["max_ws"]).mean() * 100.0), 1),
                        "min_rh_pct": round(float(r["min_rh"]), 1),
                        "min_rh_gunluk_yuzdelik": round(float((ref["min_rh"] <= r["min_rh"]).mean() * 100.0), 1),
                        "max_t_c": round(float(r["max_t"]), 2),
                        "max_t_gunluk_yuzdelik": round(float((ref["max_t"] <= r["max_t"]).mean() * 100.0), 1),
                    }
                )

        # 3. Günlük sayım: max_ws >= P90 ve min_rh <= P25
        for period in ["Gunduz_10_18", "Gece_D22_D1_06"]:
            ref = win[win["period"] == period]
            ws_p90 = float(np.percentile(ref["max_ws"], 90))
            rh_p25 = float(np.percentile(ref["min_rh"], 25))
            hit = ref[(ref["max_ws"] >= ws_p90) & (ref["min_rh"] <= rh_p25)]
            daily_count_rows.append(
                {
                    "cell_id": cell_id,
                    "role": role,
                    "period": period,
                    "n_toplam_gun": int(len(ref)),
                    "ws_max_p90_kmh": round(ws_p90, 2),
                    "rh_min_p25_pct": round(rh_p25, 1),
                    "n_eslesen_gun": int(len(hit)),
                    "pay_pct": round(len(hit) / len(ref) * 100.0, 2),
                    "n_yil": int(hit["year"].nunique()),
                    "hit_max_t_min": round(float(hit["max_t"].min()), 2) if len(hit) else np.nan,
                    "hit_max_t_p25": round(float(np.percentile(hit["max_t"], 25)), 2) if len(hit) else np.nan,
                    "hit_max_t_p50": round(float(np.percentile(hit["max_t"], 50)), 2) if len(hit) else np.nan,
                    "hit_max_t_p75": round(float(np.percentile(hit["max_t"], 75)), 2) if len(hit) else np.nan,
                    "hit_max_t_max": round(float(hit["max_t"].max()), 2) if len(hit) else np.nan,
                }
            )
            yc = hit.groupby("year").size().to_dict()
            y_row = {"cell_id": cell_id, "role": role, "period": period, "toplam": int(len(hit))}
            for y in range(2010, 2026):
                y_row[str(y)] = int(yc.get(y, 0))
            daily_yearly_rows.append(y_row)

        # 2. Duyarlılık eşiği C: yalnızca RH <= P25 (saatlik JJA)
        jja = df[df["month"].isin([6, 7, 8])]
        for period, mask in [
            ("Gunduz_10_18", (jja["hour"] >= 10) & (jja["hour"] <= 18)),
            ("Gece_22_06", (jja["hour"] >= 22) | (jja["hour"] <= 6)),
        ]:
            sub = jja[mask]
            rh_p25 = float(np.percentile(sub["rh"], 25))
            csub = sub[sub["rh"] <= rh_p25]
            c_thresh_rows.append(
                {
                    "cell_id": cell_id,
                    "role": role,
                    "lat": lat,
                    "lon": lon,
                    "period": period,
                    "esik": "Esik_C_RH_P25",
                    "rh_esik_pct": round(rh_p25, 1),
                    "n_saat": int(len(csub)),
                    "toplam_saat": int(len(sub)),
                    "pay_pct": round(len(csub) / len(sub) * 100.0, 2),
                    "n_gun": int(csub["date"].nunique()),
                    "n_yil": int(csub["year"].nunique()),
                }
            )
            st_all = wind_stats(csub)
            st_nm = wind_stats(csub[csub["north_main"]])
            st_ns = wind_stats(csub[csub["north_sens"]])
            c_wind_rows.append(
                {
                    "cell_id": cell_id,
                    "role": role,
                    "period": period,
                    "esik": "Esik_C_RH_P25",
                    "n_tum": st_all["n"],
                    "ws_tum_p50_kmh": st_all["p50"],
                    "ws_tum_p90_kmh": st_all["p90"],
                    "ws_tum_p95_kmh": st_all["p95"],
                    "n_kuzey_315_45": st_nm["n"],
                    "pay_kuzey_315_45_pct": round(st_nm["n"] / st_all["n"] * 100.0, 1),
                    "ws_k315_45_p50_kmh": st_nm["p50"],
                    "ws_k315_45_p90_kmh": st_nm["p90"],
                    "ws_k315_45_p95_kmh": st_nm["p95"],
                    "n_kuzey_292_67": st_ns["n"],
                    "pay_kuzey_292_67_pct": round(st_ns["n"] / st_all["n"] * 100.0, 1),
                    "ws_k292_67_p50_kmh": st_ns["p50"],
                    "ws_k292_67_p90_kmh": st_ns["p90"],
                    "ws_k292_67_p95_kmh": st_ns["p95"],
                }
            )
            vc = csub["sector8"].value_counts()
            d_row = {"cell_id": cell_id, "role": role, "period": period, "esik": "Esik_C_RH_P25", "n_saat": int(len(csub))}
            for sname, _, _ in SECTORS_8:
                d_row[f"{sname}_pct"] = round(vc.get(sname, 0) / len(csub) * 100.0, 1)
            c_dir8_rows.append(d_row)

    pd.DataFrame(ev_daily_rows).to_csv(OUT_DIR / "era5_olay_gunleri_gunluk_dagilim.csv", index=False)
    pd.DataFrame(c_thresh_rows).to_csv(OUT_DIR / "era5_esik_c_ozet.csv", index=False)
    pd.DataFrame(c_wind_rows).to_csv(OUT_DIR / "era5_esik_c_ruzgar_kuzey.csv", index=False)
    pd.DataFrame(c_dir8_rows).to_csv(OUT_DIR / "era5_esik_c_yon8.csv", index=False)
    pd.DataFrame(daily_count_rows).to_csv(OUT_DIR / "era5_gunluk_esik_sayim.csv", index=False)
    pd.DataFrame(daily_yearly_rows).to_csv(OUT_DIR / "era5_gunluk_esik_yillik.csv", index=False)

    print("=== 1. OLAY GÜNLERİ GÜNLÜK DAĞILIM YÜZDELİKLERİ (ANA HÜCRELER) ===")
    ev_df = pd.DataFrame(ev_daily_rows)
    print(ev_df[ev_df["role"].str.startswith("Ana_")].to_string(index=False))

    print("\n=== 2. EŞİK C (RH<=P25) ÖZET VE RÜZGAR ===")
    print(pd.DataFrame(c_thresh_rows).to_string(index=False))
    print(pd.DataFrame(c_wind_rows).to_string(index=False))

    print("\n=== 3. GÜNLÜK SAYIM (max_ws>=P90 & min_rh<=P25) ===")
    print(pd.DataFrame(daily_count_rows).to_string(index=False))
    print("\n--- YILLARA DAĞILIM ---")
    print(pd.DataFrame(daily_yearly_rows).to_string(index=False))


if __name__ == "__main__":
    main()
