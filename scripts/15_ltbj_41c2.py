"""Aşama 4.1c-2: LTBJ gözlem bölümü VRB ayrımı, LTBJ A/B/C eşikleri,
LTBJ günlük dağılım yüzdelikleri ve Kuzey sektöründe LTBJ/ERA5(38.3,27.2) oranı.
- Simülasyon ve düzeltme katsayısı YOK.
- Eski tablolar silinmez.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
LTBJ_RAW = ROOT / "data" / "raw" / "ltbj" / "ltbj_asos_2010_2025_raw.csv"
ERA5_NC = ROOT / "data" / "raw" / "era5_ts" / "era5_ts_38.3_27.2.nc"
OUT_DIR = ROOT / "outputs" / "tables"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(LTBJ_RAW, low_memory=False)
    raw["utc"] = pd.to_datetime(raw["valid"])

    # 1. Yalnız gözlem bölümü (BECMG / TEMPO / NOSIG / RMK öncesi)
    jja_raw = raw[raw["utc"].dt.month.isin([6, 7, 8])].copy()
    obs_part = jja_raw["metar"].astype(str).str.split(r"\b(?:BECMG|TEMPO|NOSIG|RMK)\b", n=1).str[0]
    m_vrb_obs = obs_part.str.contains(r"\bVRB\d{2}(?:G\d{2})?KT\b", regex=True)
    m_ddd_obs = obs_part.str.contains(r"\b\d{3}V\d{3}\b", regex=True)
    m_calm_obs = obs_part.str.contains(r"\b00000KT\b", regex=True)

    print(f"=== 1. YALNIZ GÖZLEM BÖLÜMÜ VRB/dddVddd (n={len(jja_raw)}) ===")
    print(f"VRBffKT (gözlem bölümü): {int(m_vrb_obs.sum())}")
    print(f"dddVddd (gözlem bölümü): {int(m_ddd_obs.sum())}")
    print(f"00000KT (sakin, gözlem bölümü): {int(m_calm_obs.sum())}")
    print(f"drct sütunu NaN toplamı: {int(jja_raw['drct'].isna().sum())}")
    print(f"drct NaN olup VRBffKT veya 00000KT olmayan: {int((jja_raw['drct'].isna() & ~m_vrb_obs & ~m_calm_obs).sum())}")
    print(f"drct==0 sayısı: {int((jja_raw['drct'] == 0).sum())}")

    # Saat eşleştirme (+-20 dk) - tüm seri (gece penceresi için 31 Mayıs / 1 Eylül sınırları dahil)
    df = raw.sort_values("utc").reset_index(drop=True)
    df["target_utc"] = df["utc"].dt.round("1h")
    df["abs_diff_s"] = (df["utc"] - df["target_utc"]).abs().dt.total_seconds()
    df = df[df["abs_diff_s"] <= 1200].copy()
    df = df.sort_values(["target_utc", "abs_diff_s"]).drop_duplicates("target_utc", keep="first")

    df["ws_obs"] = pd.to_numeric(df["sknt"], errors="coerce") * 1.852
    df["wdir_obs"] = pd.to_numeric(df["drct"], errors="coerce")
    df["t_obs"] = pd.to_numeric(df["tmpc"], errors="coerce")
    df["td_obs"] = pd.to_numeric(df["dwpc"], errors="coerce")
    df["rh_obs"] = 100.0 * np.exp((17.625 * df["td_obs"]) / (243.04 + df["td_obs"])) / np.exp(
        (17.625 * df["t_obs"]) / (243.04 + df["t_obs"])
    )
    df["is_calm"] = df["ws_obs"] == 0.0
    df["valid_dir"] = df["wdir_obs"].notna() & (~df["is_calm"])
    df["north_obs"] = df["valid_dir"] & ((df["wdir_obs"] >= 315.0) | (df["wdir_obs"] <= 45.0))
    df["local"] = df["target_utc"] + pd.Timedelta(hours=3)
    df["month"] = df["local"].dt.month
    df["year"] = df["local"].dt.year
    df["date"] = df["local"].dt.date
    df["hour"] = df["local"].dt.hour

    jja = df[df["month"].isin([6, 7, 8])].copy()

    # 2. LTBJ eşikleri A, B, C
    ltbj_rows = []
    for period, mask in [
        ("Gunduz_10_18", (jja["hour"] >= 10) & (jja["hour"] <= 18)),
        ("Gece_22_06", (jja["hour"] >= 22) | (jja["hour"] <= 6)),
    ]:
        sub = jja[mask].dropna(subset=["ws_obs", "t_obs", "rh_obs"]).copy()
        t_p75 = float(np.percentile(sub["t_obs"], 75))
        rh_p25 = float(np.percentile(sub["rh_obs"], 25))
        t_p90 = float(np.percentile(sub["t_obs"], 90))
        rh_p10 = float(np.percentile(sub["rh_obs"], 10))

        conds = [
            ("Tum_Saatler", pd.Series(True, index=sub.index)),
            ("Esik_A_P75_P25", (sub["t_obs"] >= t_p75) & (sub["rh_obs"] <= rh_p25)),
            ("Esik_B_P90_P10", (sub["t_obs"] >= t_p90) & (sub["rh_obs"] <= rh_p10)),
            ("Esik_C_RH_P25", sub["rh_obs"] <= rh_p25),
        ]
        for cname, cmask in conds:
            csub = sub[cmask]
            vdir = csub[csub["valid_dir"]]
            nsub = csub[csub["north_obs"]]
            ltbj_rows.append(
                {
                    "period": period,
                    "esik": cname,
                    "t_esik_c": round(t_p75, 2) if "A" in cname else (round(t_p90, 2) if "B" in cname else np.nan),
                    "rh_esik_pct": round(rh_p10, 1) if "B" in cname else (round(rh_p25, 1) if ("A" in cname or "C" in cname) else np.nan),
                    "n_saat": len(csub),
                    "n_gun": int(csub["date"].nunique()),
                    "n_sakin_0kt": int(csub["is_calm"].sum()),
                    "n_yon_bos": int(csub["wdir_obs"].isna().sum()),
                    "n_yon_gecerli": len(vdir),
                    "ws_p50_kmh": round(float(np.percentile(csub["ws_obs"], 50)), 2),
                    "ws_p90_kmh": round(float(np.percentile(csub["ws_obs"], 90)), 2),
                    "ws_p95_kmh": round(float(np.percentile(csub["ws_obs"], 95)), 2),
                    "n_kuzey_315_45": len(nsub),
                    "kuzey_pay_pct": round(len(nsub) / len(vdir) * 100.0, 1) if len(vdir) else np.nan,
                    "kuzey_p90_kmh": round(float(np.percentile(nsub["ws_obs"], 90)), 2) if len(nsub) else np.nan,
                    "kuzey_p95_kmh": round(float(np.percentile(nsub["ws_obs"], 95)), 2) if len(nsub) else np.nan,
                }
            )

    pd.DataFrame(ltbj_rows).to_csv(OUT_DIR / "ltbj_esik_abc_ozet.csv", index=False)
    print("\n=== 2. LTBJ EŞİKLER A, B, C (2010-2025 HAZ-AĞU, UTC+3) ===")
    print(pd.DataFrame(ltbj_rows).to_string(index=False))

    # 3. Olay günleri LTBJ günlük dağılım yüzdelikleri (tam 9 saatlik pencereler)
    day_sub = jja[(jja["hour"] >= 10) & (jja["hour"] <= 18)].dropna(subset=["ws_obs", "t_obs", "rh_obs"])
    g_day = (
        day_sub.groupby("date")
        .agg(n_hr=("hour", "count"), max_ws=("ws_obs", "max"), min_rh=("rh_obs", "min"), max_t=("t_obs", "max"))
        .reset_index()
    )
    g_day = g_day[g_day["n_hr"] == 9].copy()
    g_day["period"] = "Gunduz_10_18"

    dfn = df.dropna(subset=["ws_obs", "t_obs", "rh_obs"]).copy()
    dfn["night_shift"] = dfn["local"] - pd.Timedelta(hours=22)
    dfn["night_date"] = dfn["night_shift"].dt.date
    dfn["night_hr"] = dfn["night_shift"].dt.hour
    n_sub = dfn[(pd.to_datetime(dfn["night_date"]).dt.month.isin([6, 7, 8])) & (dfn["night_hr"] <= 8)]
    g_night = (
        n_sub.groupby("night_date")
        .agg(n_hr=("hour", "count"), max_ws=("ws_obs", "max"), min_rh=("rh_obs", "min"), max_t=("t_obs", "max"))
        .reset_index()
        .rename(columns={"night_date": "date"})
    )
    g_night = g_night[g_night["n_hr"] == 9].copy()
    g_night["period"] = "Gece_D22_D1_06"

    win = pd.concat([g_day, g_night], ignore_index=True)
    ev_dates = ["2025-06-27", "2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"]
    ev_rows = []
    for d_str in ev_dates:
        d_obj = pd.to_datetime(d_str).date()
        for period in ["Gunduz_10_18", "Gece_D22_D1_06"]:
            ref = win[win["period"] == period]
            r = ref[ref["date"] == d_obj]
            if r.empty:
                continue
            r0 = r.iloc[0]
            ev_rows.append(
                {
                    "date": d_str,
                    "period": period,
                    "n_gunluk_dagilim": len(ref),
                    "max_ws_kmh": round(float(r0["max_ws"]), 2),
                    "max_ws_yuzdelik": round(float((ref["max_ws"] <= r0["max_ws"]).mean() * 100.0), 1),
                    "min_rh_pct": round(float(r0["min_rh"]), 1),
                    "min_rh_yuzdelik": round(float((ref["min_rh"] <= r0["min_rh"]).mean() * 100.0), 1),
                    "max_t_c": round(float(r0["max_t"]), 2),
                    "max_t_yuzdelik": round(float((ref["max_t"] <= r0["max_t"]).mean() * 100.0), 1),
                }
            )
    pd.DataFrame(ev_rows).to_csv(OUT_DIR / "ltbj_olay_gunleri_gunluk_dagilim.csv", index=False)
    print("\n=== 3. OLAY GÜNLERİ LTBJ GÜNLÜK DAĞILIM YÜZDELİKLERİ ===")
    print(pd.DataFrame(ev_rows).to_string(index=False))

    # 4. Kuzey sektöründe LTBJ / ERA5(38.3, 27.2) oranı
    ds = xr.open_dataset(ERA5_NC)
    tcol = "valid_time" if "valid_time" in ds.coords else "time"
    e_df = pd.DataFrame(
        {
            "utc": pd.to_datetime(ds[tcol].values),
            "u10": ds["u10"].values.squeeze(),
            "v10": ds["v10"].values.squeeze(),
        }
    )
    ds.close()
    e_df["ws_era5"] = np.hypot(e_df["u10"], e_df["v10"]) * 3.6
    e_df["wdir_era5"] = (np.degrees(np.arctan2(-e_df["u10"], -e_df["v10"])) + 360.0) % 360.0
    e_df["north_era5"] = (e_df["wdir_era5"] >= 315.0) | (e_df["wdir_era5"] <= 45.0)

    m = pd.merge(jja, e_df, left_on="target_utc", right_on="utc", how="inner")
    ratio_rows = []
    for period, mask in [
        ("Gunduz_10_18", (m["hour"] >= 10) & (m["hour"] <= 18)),
        ("Gece_22_06", (m["hour"] >= 22) | (m["hour"] <= 6)),
    ]:
        sub = m[mask]
        # İkisi de kuzey sektöründe ve hız > 0
        both_n = sub[sub["north_obs"] & sub["north_era5"] & (sub["ws_obs"] > 0) & (sub["ws_era5"] > 0)].copy()
        both_n["ratio"] = both_n["ws_obs"] / both_n["ws_era5"]

        # Her birinin kendi kuzey sektöründeki P50/P90/P95 oranı
        obs_n = sub[sub["north_obs"]]
        era_n = sub[sub["north_era5"]]

        ratio_rows.append(
            {
                "period": period,
                "n_ikisi_kuzey": len(both_n),
                "saatlik_oran_p50": round(float(np.percentile(both_n["ratio"], 50)), 3),
                "saatlik_oran_p90": round(float(np.percentile(both_n["ratio"], 90)), 3),
                "saatlik_oran_p95": round(float(np.percentile(both_n["ratio"], 95)), 3),
                "yuzdelik_oran_p50": round(float(np.percentile(obs_n["ws_obs"], 50) / np.percentile(era_n["ws_era5"], 50)), 3),
                "yuzdelik_oran_p90": round(float(np.percentile(obs_n["ws_obs"], 90) / np.percentile(era_n["ws_era5"], 90)), 3),
                "yuzdelik_oran_p95": round(float(np.percentile(obs_n["ws_obs"], 95) / np.percentile(era_n["ws_era5"], 95)), 3),
            }
        )
    pd.DataFrame(ratio_rows).to_csv(OUT_DIR / "ltbj_era5_kuzey_orani.csv", index=False)
    print("\n=== 4. KUZEY SEKTÖRÜNDE LTBJ / ERA5(38.3, 27.2) ORANI ===")
    print(pd.DataFrame(ratio_rows).to_string(index=False))


if __name__ == "__main__":
    main()
