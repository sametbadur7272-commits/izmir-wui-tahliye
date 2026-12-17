"""Aşama 4.2d: .venv_nfdrs ile 3 hücrede kesintisiz 2010-2025 ölü yakıt nemi koşusu.
- Yangın simülasyonu YOK.
- 2010 ısınma yılı olarak koşulur, raporlama 2011-2025 Haz-Ağu (UTC+3) içindir.
- Çıktılar % nem birimindedir.
"""

from __future__ import annotations

from pathlib import Path
import netCDF4
import numpy as np
import pandas as pd
import nfdrs4py

ROOT = Path(__file__).resolve().parent.parent
TS_DIR = ROOT / "data" / "raw" / "era5_ts"
OUT_DIR = ROOT / "outputs" / "tables"
PROC_DIR = ROOT / "data" / "processed"

CELLS = [
    ("Kaynaklar", 38.4, 27.3),
    ("Zafer_Yildizlar", 38.3, 27.2),
    ("Yakakoy", 38.5, 27.3),
]


def simard_emc(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    tf = t_c * 1.8 + 32.0
    h = rh
    out = np.empty_like(h, dtype=float)
    m1 = h < 10.0
    m2 = (h >= 10.0) & (h < 50.0)
    m3 = h >= 50.0
    out[m1] = 0.03229 + 0.281073 * h[m1] - 0.000578 * h[m1] * tf[m1]
    out[m2] = 2.22749 + 0.160107 * h[m2] - 0.014784 * tf[m2]
    out[m3] = 21.0606 - 0.483199 * h[m3] + 0.005565 * (h[m3] ** 2) - 0.00035 * h[m3] * tf[m3]
    return out


def load_inputs(lat: float, lon: float) -> pd.DataFrame:
    ds_w = netCDF4.Dataset(TS_DIR / f"era5_ts_{lat:.1f}_{lon:.1f}.nc")
    ds_p = netCDF4.Dataset(TS_DIR / f"era5_ts_tp_ssrd_{lat:.1f}_{lon:.1f}.nc")
    t_num = ds_w.variables["valid_time"][:]
    t_units = ds_w.variables["valid_time"].units
    utc_dt = pd.to_datetime(netCDF4.num2date(t_num, units=t_units, only_use_cftime_datetimes=False))
    local_dt = utc_dt + pd.Timedelta(hours=3)

    t_c = np.asarray(ds_w.variables["t2m"][:]).squeeze() - 273.15
    td_c = np.asarray(ds_w.variables["d2m"][:]).squeeze() - 273.15
    u10 = np.asarray(ds_w.variables["u10"][:]).squeeze()
    v10 = np.asarray(ds_w.variables["v10"][:]).squeeze()
    tp_cm = np.maximum(np.asarray(ds_p.variables["tp"][:]).squeeze() * 100.0, 0.0)
    srad = np.maximum(np.asarray(ds_p.variables["ssrd"][:]).squeeze() / 3600.0, 0.0)
    ds_w.close()
    ds_p.close()

    ws_kmh = np.hypot(u10, v10) * 3.6
    rh_raw = 100.0 * np.exp((17.625 * td_c) / (243.04 + td_c)) / np.exp((17.625 * t_c) / (243.04 + t_c))
    rh = np.clip(rh_raw, 0.0, 100.0)

    return pd.DataFrame(
        {
            "local": local_dt,
            "year": local_dt.year,
            "month": local_dt.month,
            "day": local_dt.day,
            "hour": local_dt.hour,
            "date": local_dt.date,
            "t_c": t_c,
            "rh": rh,
            "tp_cm": tp_cm,
            "srad": srad,
            "ws_kmh": ws_kmh,
        }
    )


def run_nfdrs_cell(df: pd.DataFrame, lat: float) -> pd.DataFrame:
    m = nfdrs4py.NFDRS4py(
        Lat=lat,
        FuelModel="W",
        SlopeClass=1,
        AvgAnnPrecip=30.0,
        MCInit1hr=0.20,
        MCInit10hr=0.20,
        MCInit100hr=0.20,
        MCInit1000hr=0.20,
    )
    n = len(df)
    mc1 = np.empty(n, dtype=float)
    mc10 = np.empty(n, dtype=float)
    mc100 = np.empty(n, dtype=float)

    years = df["year"].to_numpy()
    months = df["month"].to_numpy()
    days = df["day"].to_numpy()
    hours = df["hour"].to_numpy()
    tc = df["t_c"].to_numpy()
    rh = df["rh"].to_numpy()
    tp = df["tp_cm"].to_numpy()
    sr = df["srad"].to_numpy()
    ws = df["ws_kmh"].to_numpy()

    for i in range(n):
        m.update_weather_metric(years[i], months[i], days[i], hours[i], tc[i], rh[i], tp[i], sr[i], WS_km_hr=ws[i])
        mc1[i] = m.nfdrs4.MC1
        mc10[i] = m.nfdrs4.MC10
        mc100[i] = m.nfdrs4.MC100

    out = df.copy()
    out["mc1_pct"] = mc1
    out["mc10_pct"] = mc10
    out["mc100_pct"] = mc100
    out["emc_simard_pct"] = simard_emc(tc, rh)
    out["diff_1h_emc"] = out["mc1_pct"] - out["emc_simard_pct"]
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    esik_a_rows = []
    simard_rows = []
    event_rows = []
    jja_frames = []

    event_specs = {
        "Yakakoy": ["2025-06-27"],
        "Kaynaklar": ["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"],
        "Zafer_Yildizlar": ["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05"],
    }

    for cell_id, lat, lon in CELLS:
        df_in = load_inputs(lat, lon)
        res = run_nfdrs_cell(df_in, lat)
        print(f"Tamamlandı ({cell_id}): {len(res)} saat", flush=True)

        # Mevcut Eşik A tanımı: 2010-2025 Haz-Ağu dönem yüzdelikleri (gündüz/gece ayrı)
        jja_all = res[res["month"].isin([6, 7, 8])]
        jja_11_25 = jja_all[jja_all["year"] >= 2011].copy()
        jja_11_25.insert(0, "cell_id", cell_id)
        jja_frames.append(jja_11_25[["cell_id", "local", "t_c", "rh", "ws_kmh", "mc1_pct", "mc10_pct", "mc100_pct", "emc_simard_pct"]])

        for period, mask_fn in [
            ("Gunduz_10_18", lambda d: (d["hour"] >= 10) & (d["hour"] <= 18)),
            ("Gece_22_06", lambda d: (d["hour"] >= 22) | (d["hour"] <= 6)),
        ]:
            ref_all = jja_all[mask_fn(jja_all)]
            t_p75 = float(np.percentile(ref_all["t_c"], 75))
            rh_p25 = float(np.percentile(ref_all["rh"], 25))

            ref_11_25 = jja_11_25[mask_fn(jja_11_25)]
            sub_a = ref_11_25[(ref_11_25["t_c"] >= t_p75) & (ref_11_25["rh"] <= rh_p25)]

            row_a = {
                "cell_id": cell_id,
                "period": period,
                "t_p75_c": round(t_p75, 2),
                "rh_p25_pct": round(rh_p25, 1),
                "n_esik_a": len(sub_a),
            }
            for col, lbl in [("mc1_pct", "mc1"), ("mc10_pct", "mc10"), ("mc100_pct", "mc100")]:
                row_a[f"{lbl}_p10"] = round(float(np.percentile(sub_a[col], 10)), 2)
                row_a[f"{lbl}_p50"] = round(float(np.percentile(sub_a[col], 50)), 2)
                row_a[f"{lbl}_p90"] = round(float(np.percentile(sub_a[col], 90)), 2)
            esik_a_rows.append(row_a)

            simard_rows.append(
                {
                    "cell_id": cell_id,
                    "period": period,
                    "n_esik_a": len(sub_a),
                    "emc_p50": round(float(np.percentile(sub_a["emc_simard_pct"], 50)), 2),
                    "fark_1h_minus_emc_p10": round(float(np.percentile(sub_a["diff_1h_emc"], 10)), 2),
                    "fark_1h_minus_emc_p50": round(float(np.percentile(sub_a["diff_1h_emc"], 50)), 2),
                    "fark_1h_minus_emc_p90": round(float(np.percentile(sub_a["diff_1h_emc"], 90)), 2),
                }
            )

        # 5. Olay günleri: gündüz (D 10-18) min ve gece (D 22:00 - D+1 06:00) min
        res["night_shift"] = res["local"] - pd.Timedelta(hours=22)
        res["night_date"] = res["night_shift"].dt.date
        res["night_hr"] = res["night_shift"].dt.hour

        for d_str in event_specs[cell_id]:
            d_obj = pd.to_datetime(d_str).date()
            d_day = res[(res["date"] == d_obj) & (res["hour"] >= 10) & (res["hour"] <= 18)]
            d_night = res[(res["night_date"] == d_obj) & (res["night_hr"] <= 8)]
            for per, sub_ev in [("Gunduz_10_18", d_day), ("Gece_D22_D1_06", d_night)]:
                event_rows.append(
                    {
                        "cell_id": cell_id,
                        "date": d_str,
                        "period": per,
                        "n_hr": len(sub_ev),
                        "mc1_min_pct": round(float(sub_ev["mc1_pct"].min()), 2),
                        "mc10_min_pct": round(float(sub_ev["mc10_pct"].min()), 2),
                        "mc100_min_pct": round(float(sub_ev["mc100_pct"].min()), 2),
                        "emc_min_pct": round(float(sub_ev["emc_simard_pct"].min()), 2),
                    }
                )

    pd.DataFrame(esik_a_rows).to_csv(OUT_DIR / "nfdrs_esik_a_nem_ozet.csv", index=False)
    pd.DataFrame(simard_rows).to_csv(OUT_DIR / "nfdrs_simard_fark_ozet.csv", index=False)
    pd.DataFrame(event_rows).to_csv(OUT_DIR / "nfdrs_olay_gunleri_min.csv", index=False)
    pd.concat(jja_frames, ignore_index=True).to_csv(PROC_DIR / "nfdrs_nem_3hucre_2011_2025_jja.csv", index=False)

    print("\n=== 3. 2011-2025 HAZ-AĞU EŞİK A NEM ÖZETİ (%) ===")
    print(pd.DataFrame(esik_a_rows).to_string(index=False))
    print("\n=== 4. SIMARD EMC İLE 1 SA FARKI (NFDRS 1sa - Simard EMC, YÜZDE PUAN) ===")
    print(pd.DataFrame(simard_rows).to_string(index=False))
    print("\n=== 5. OLAY GÜNLERİ GÜNDÜZ/GECE MİNİMUM NEM (%) ===")
    print(pd.DataFrame(event_rows).to_string(index=False))


if __name__ == "__main__":
    main()
