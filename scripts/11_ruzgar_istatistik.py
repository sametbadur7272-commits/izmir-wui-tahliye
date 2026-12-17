"""Aşama 4.1b: ERA5-Land time-series rüzgâr ve hava istatistikleri (2010-2025 Haz-Ağu, UTC+3).
- Yalnızca rüzgâr/hava istatistiği (yangın simülasyonu ve yakıt nemi hesabı YOK).
- Çıktılar outputs/tables/ altına CSV olarak yazılır.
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


def load_cell_jja(lat: float, lon: float) -> pd.DataFrame:
    nc_path = TS_DIR / f"era5_ts_{lat:.1f}_{lon:.1f}.nc"
    ds = xr.open_dataset(nc_path)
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
    df = df[df["local"].dt.month.isin([6, 7, 8])].copy()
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


def period_mask(df: pd.DataFrame, period: str) -> pd.Series:
    if period == "Gunduz_10_18":
        return (df["hour"] >= 10) & (df["hour"] <= 18)
    return (df["hour"] >= 22) | (df["hour"] <= 6)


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

    thresh_rows = []
    wind_rows = []
    dir8_rows = []
    event_hourly_rows = []
    event_daily_rows = []

    cell_dfs: dict[tuple[float, float], pd.DataFrame] = {}
    for cell_id, role, lat, lon in CELLS:
        df = load_cell_jja(lat, lon)
        cell_dfs[(lat, lon)] = df

        for period in ["Gunduz_10_18", "Gece_22_06"]:
            sub = df[period_mask(df, period)].copy()
            t_p75 = float(np.percentile(sub["t2m_c"], 75))
            rh_p25 = float(np.percentile(sub["rh"], 25))
            t_p90 = float(np.percentile(sub["t2m_c"], 90))
            rh_p10 = float(np.percentile(sub["rh"], 10))

            cond_map = {
                "Tum_Saatler": pd.Series(True, index=sub.index),
                "Esik_A_P75_P25": (sub["t2m_c"] >= t_p75) & (sub["rh"] <= rh_p25),
                "Esik_B_P90_P10": (sub["t2m_c"] >= t_p90) & (sub["rh"] <= rh_p10),
            }

            for cname in ["Esik_A_P75_P25", "Esik_B_P90_P10"]:
                csub = sub[cond_map[cname]]
                thresh_rows.append(
                    {
                        "cell_id": cell_id,
                        "role": role,
                        "lat": lat,
                        "lon": lon,
                        "period": period,
                        "esik": cname,
                        "t_esik_c": round(t_p75 if cname == "Esik_A_P75_P25" else t_p90, 2),
                        "rh_esik_pct": round(rh_p25 if cname == "Esik_A_P75_P25" else rh_p10, 1),
                        "n_saat": int(len(csub)),
                        "toplam_saat": int(len(sub)),
                        "pay_pct": round(len(csub) / len(sub) * 100.0, 2),
                        "n_gun": int(csub["date"].nunique()),
                        "n_yil": int(csub["year"].nunique()),
                        "az_ornek_n30": len(csub) < 30,
                    }
                )

            for cname, mask in cond_map.items():
                csub = sub[mask]
                st_all = wind_stats(csub)
                st_nm = wind_stats(csub[csub["north_main"]])
                st_ns = wind_stats(csub[csub["north_sens"]])
                wind_rows.append(
                    {
                        "cell_id": cell_id,
                        "role": role,
                        "lat": lat,
                        "lon": lon,
                        "period": period,
                        "esik": cname,
                        "n_tum": st_all["n"],
                        "ws_tum_p50_kmh": st_all["p50"],
                        "ws_tum_p90_kmh": st_all["p90"],
                        "ws_tum_p95_kmh": st_all["p95"],
                        "n_kuzey_315_45": st_nm["n"],
                        "pay_kuzey_315_45_pct": round(st_nm["n"] / st_all["n"] * 100.0, 1) if st_all["n"] else np.nan,
                        "ws_k315_45_p50_kmh": st_nm["p50"],
                        "ws_k315_45_p90_kmh": st_nm["p90"],
                        "ws_k315_45_p95_kmh": st_nm["p95"],
                        "az_ornek_k315_45": st_nm["n"] < 30,
                        "n_kuzey_292_67": st_ns["n"],
                        "pay_kuzey_292_67_pct": round(st_ns["n"] / st_all["n"] * 100.0, 1) if st_all["n"] else np.nan,
                        "ws_k292_67_p50_kmh": st_ns["p50"],
                        "ws_k292_67_p90_kmh": st_ns["p90"],
                        "ws_k292_67_p95_kmh": st_ns["p95"],
                        "az_ornek_k292_67": st_ns["n"] < 30,
                    }
                )

                vc = csub["sector8"].value_counts()
                d_row = {
                    "cell_id": cell_id,
                    "role": role,
                    "lat": lat,
                    "lon": lon,
                    "period": period,
                    "esik": cname,
                    "n_saat": int(len(csub)),
                }
                for sname, _, _ in SECTORS_8:
                    d_row[f"{sname}_pct"] = round(vc.get(sname, 0) / len(csub) * 100.0, 1) if len(csub) else np.nan
                dir8_rows.append(d_row)

    # 3. Olay günleri
    event_specs = [
        ("Yakakoy", "Ana_Yakakoy", 38.5, 27.3, ["2025-06-27"]),
        ("Buca_NE_Kaynaklar", "Ana_Kaynaklar", 38.4, 27.3, ["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"]),
        ("Buca_SW_Zafer_Yildizlar", "Ana_Zafer_Yildizlar", 38.3, 27.2, ["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"]),
        ("Buca_SE", "Duyarlilik_Buca", 38.3, 27.3, ["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"]),
        ("Buca_NW", "Duyarlilik_Buca", 38.4, 27.2, ["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"]),
    ]

    for cell_id, role, lat, lon, dates in event_specs:
        df = cell_dfs[(lat, lon)]
        for d_str in dates:
            d_obj = pd.to_datetime(d_str).date()
            day_df = df[df["date"] == d_obj].sort_values("hour")
            for _, r in day_df.iterrows():
                event_hourly_rows.append(
                    {
                        "cell_id": cell_id,
                        "role": role,
                        "lat": lat,
                        "lon": lon,
                        "local_time": r["local"].strftime("%Y-%m-%d %H:%M"),
                        "hour": int(r["hour"]),
                        "t2m_c": round(float(r["t2m_c"]), 2),
                        "rh_pct": round(float(r["rh"]), 1),
                        "ws_kmh": round(float(r["ws_kmh"]), 2),
                        "wdir_deg": round(float(r["wdir"]), 1),
                        "sector8": r["sector8"],
                    }
                )

            for period in ["Gunduz_10_18", "Gece_22_06"]:
                ref = df[period_mask(df, period)]
                t_p75 = float(np.percentile(ref["t2m_c"], 75))
                rh_p25 = float(np.percentile(ref["rh"], 25))
                t_p90 = float(np.percentile(ref["t2m_c"], 90))
                rh_p10 = float(np.percentile(ref["rh"], 10))

                dsub = day_df[period_mask(day_df, period)]
                max_ws = float(dsub["ws_kmh"].max())
                min_rh = float(dsub["rh"].min())
                max_t = float(dsub["t2m_c"].max())

                ws_pct = float((ref["ws_kmh"] <= max_ws).mean() * 100.0)
                rh_pct = float((ref["rh"] <= min_rh).mean() * 100.0)
                t_pct = float((ref["t2m_c"] <= max_t).mean() * 100.0)

                n_a = int(((dsub["t2m_c"] >= t_p75) & (dsub["rh"] <= rh_p25)).sum())
                n_b = int(((dsub["t2m_c"] >= t_p90) & (dsub["rh"] <= rh_p10)).sum())

                event_daily_rows.append(
                    {
                        "cell_id": cell_id,
                        "role": role,
                        "date": d_str,
                        "period": period,
                        "max_ws_kmh": round(max_ws, 2),
                        "max_ws_yuzdelik": round(ws_pct, 1),
                        "min_rh_pct": round(min_rh, 1),
                        "min_rh_yuzdelik": round(rh_pct, 1),
                        "max_t_c": round(max_t, 2),
                        "max_t_yuzdelik": round(t_pct, 1),
                        "saat_esik_A": n_a,
                        "saat_esik_B": n_b,
                    }
                )

    pd.DataFrame(thresh_rows).to_csv(OUT_DIR / "era5_yuksek_tehlike_esikleri.csv", index=False)
    pd.DataFrame(wind_rows).to_csv(OUT_DIR / "era5_ruzgar_hiz_kuzey.csv", index=False)
    pd.DataFrame(dir8_rows).to_csv(OUT_DIR / "era5_yon_dagilimi_8yon.csv", index=False)
    pd.DataFrame(event_hourly_rows).to_csv(OUT_DIR / "era5_olay_gunleri_saatlik.csv", index=False)
    pd.DataFrame(event_daily_rows).to_csv(OUT_DIR / "era5_olay_gunleri_ozet.csv", index=False)

    print("=== 1. YÜKSEK TEHLİKE EŞİKLERİ ===")
    print(pd.DataFrame(thresh_rows).to_string(index=False))
    print("\n=== 2. RÜZGAR HIZI & KUZEY SEKTÖRÜ ===")
    print(pd.DataFrame(wind_rows).to_string(index=False))
    print("\n=== 3. 8 YÖNLÜ DAĞILIM (%) ===")
    print(pd.DataFrame(dir8_rows).to_string(index=False))
    print("\n=== 4. OLAY GÜNLERİ ÖZET (ANA HÜCRELER) ===")
    ev_df = pd.DataFrame(event_daily_rows)
    print(ev_df[ev_df["role"].str.startswith("Ana_")].to_string(index=False))


if __name__ == "__main__":
    main()
