"""Aşama 4.2c: .venv_nfdrs ile (38.4, 27.3) noktasında NFDRS4py doğrulama testleri.
- Yangın simülasyonu YOK.
- Kesir (0-1) ve yüzde (0-100) birimleri ayrı ve açık yazılır.
"""

from __future__ import annotations

from pathlib import Path
import netCDF4
import numpy as np
import pandas as pd
import nfdrs4py

ROOT = Path(__file__).resolve().parent.parent
TS_DIR = ROOT / "data" / "raw" / "era5_ts"


def run_constant_weather(
    hours: int,
    temp_c: float,
    rh_pct: float,
    ppt_cm: float,
    srad_wm2: float,
    ws_kmh: float,
    init_frac: float,
) -> pd.DataFrame:
    m = nfdrs4py.NFDRS4py(
        Lat=38.4,
        FuelModel="W",
        MCInit1hr=init_frac,
        MCInit10hr=init_frac,
        MCInit100hr=init_frac,
        MCInit1000hr=init_frac,
    )
    rows = []
    start = pd.Timestamp("2025-07-01 00:00:00")
    for h in range(hours):
        ts = start + pd.Timedelta(hours=h)
        m.update_weather_metric(ts.year, ts.month, ts.day, ts.hour, temp_c, rh_pct, ppt_cm, srad_wm2, WS_km_hr=ws_kmh)
        mc = m.get_current_fuel_moisture()
        rows.append((h + 1, mc["dmc_1_hr"], mc["dmc_10_hr"], mc["dmc_100_hr"]))
    return pd.DataFrame(rows, columns=["hour", "mc1_pct", "mc10_pct", "mc100_pct"])


def main() -> None:
    # 1. Rüzgâr etkisi testi (WS=0 vs WS=30 km/sa, 24 saat sabit sıcak-kuru)
    w0 = run_constant_weather(24, 35.0, 20.0, 0.0, 800.0, 0.0, 0.20)
    w30 = run_constant_weather(24, 35.0, 20.0, 0.0, 800.0, 30.0, 0.20)
    print("=== 1. RÜZGAR ETKİSİ (WS=0 vs WS=30 km/sa, 24 sa, yüzde puan) ===")
    for col in ["mc1_pct", "mc10_pct", "mc100_pct"]:
        print(f"  {col}: WS=0 -> {w0[col].iloc[-1]:.4f}%, WS=30 -> {w30[col].iloc[-1]:.4f}%, maks_fark={np.max(np.abs(w0[col]-w30[col])):.6f}")

    # 3A. Sentetik sıcak-kuru (30 gün = 720 saat)
    dry = run_constant_weather(720, 35.0, 20.0, 0.0, 800.0, 15.0, 0.20)
    print("\n=== 3A. SENTETİK SICAK-KURU (35°C, RH=%20, başlangıç=%20) ===")
    print(dry[dry["hour"].isin([1, 6, 12, 24, 72, 240, 720])].to_string(index=False))

    # 3B. Sentetik 10 mm yağış (1.0 cm/sa, 15°C, RH=%95, başlangıç=%5)
    wet = run_constant_weather(24, 15.0, 95.0, 1.0, 0.0, 5.0, 0.05)
    print("\n=== 3B. SENTETİK 10 mm/sa YAĞIŞ (15°C, RH=%95, başlangıç=%5) ===")
    print(wet[wet["hour"].isin([1, 2, 6, 12, 24])].to_string(index=False))

    # 3C. Üç başlangıç (0.05, 0.20, 0.35) farkının <0.5 yüzde puan altına iniş saati (2000 saate kadar)
    s05 = run_constant_weather(2000, 35.0, 20.0, 0.0, 800.0, 15.0, 0.05)
    s20 = run_constant_weather(2000, 35.0, 20.0, 0.0, 800.0, 15.0, 0.20)
    s35 = run_constant_weather(2000, 35.0, 20.0, 0.0, 800.0, 15.0, 0.35)
    print("\n=== 3C. BAŞLANGIÇ (0.05/0.20/0.35) FARKI < 0.5 YÜZDE PUAN SAATİ ===")
    for col in ["mc1_pct", "mc10_pct", "mc100_pct"]:
        spread = np.maximum.reduce([s05[col], s20[col], s35[col]]) - np.minimum.reduce([s05[col], s20[col], s35[col]])
        idx = np.where(spread < 0.5)[0]
        hr_str = f"{int(idx[0] + 1)} saat" if len(idx) else f">2000 saat (2000. sa fark={spread[-1]:.3f})"
        print(f"  {col}: {hr_str} | 720. sa fark={spread[719]:.4f}")

    # 2 & 4. Gerçek (38.4, 27.3) ERA5 verisi: 2010-2011
    ds_w = netCDF4.Dataset(TS_DIR / "era5_ts_38.4_27.3.nc")
    ds_p = netCDF4.Dataset(TS_DIR / "era5_ts_tp_ssrd_38.4_27.3.nc")
    t_num = ds_w.variables["valid_time"][:]
    t_units = ds_w.variables["valid_time"].units
    utc_dt = pd.to_datetime(netCDF4.num2date(t_num, units=t_units, only_use_cftime_datetimes=False))
    local_dt = utc_dt + pd.Timedelta(hours=3)

    t2m_c = np.asarray(ds_w.variables["t2m"][:]).squeeze() - 273.15
    d2m_c = np.asarray(ds_w.variables["d2m"][:]).squeeze() - 273.15
    u10 = np.asarray(ds_w.variables["u10"][:]).squeeze()
    v10 = np.asarray(ds_w.variables["v10"][:]).squeeze()
    tp_cm_raw = np.asarray(ds_p.variables["tp"][:]).squeeze() * 100.0
    ssrd_wm2_raw = np.asarray(ds_p.variables["ssrd"][:]).squeeze() / 3600.0
    ds_w.close()
    ds_p.close()

    n_tp_neg_all = int((tp_cm_raw < 0).sum())
    n_ssrd_neg_all = int((ssrd_wm2_raw < 0).sum())
    tp_cm = np.maximum(tp_cm_raw, 0.0)
    ssrd_wm2 = np.maximum(ssrd_wm2_raw, 0.0)
    ws_kmh = np.hypot(u10, v10) * 3.6
    rh_pct = 100.0 * np.exp((17.625 * d2m_c) / (243.04 + d2m_c)) / np.exp((17.625 * t2m_c) / (243.04 + t2m_c))

    df = pd.DataFrame(
        {
            "local": local_dt,
            "t_c": t2m_c,
            "rh": rh_pct,
            "tp_cm": tp_cm,
            "srad": ssrd_wm2,
            "ws_kmh": ws_kmh,
        }
    )
    sub = df[(df["local"] >= "2010-01-01") & (df["local"] < "2012-01-01")].reset_index(drop=True)
    n_tp_neg_1011 = int((tp_cm_raw[: len(sub)] < 0).sum())
    n_ssrd_neg_1011 = int((ssrd_wm2_raw[: len(sub)] < 0).sum())
    print(f"\n=== 2. NEGATİF KIRPMA SAYILARI (38.4, 27.3) ===")
    print(f"  2010-2025 tümü (n={len(df)}): tp_neg={n_tp_neg_all}, ssrd_neg={n_ssrd_neg_all}")
    print(f"  2010-2011 (n={len(sub)}): tp_neg={n_tp_neg_1011}, ssrd_neg={n_ssrd_neg_1011}")

    # Üç başlangıç (0.05, 0.20, 0.35) gerçek seri
    runs = {}
    for init_f in [0.05, 0.20, 0.35]:
        m = nfdrs4py.NFDRS4py(
            Lat=38.4,
            FuelModel="W",
            MCInit1hr=init_f,
            MCInit10hr=init_f,
            MCInit100hr=init_f,
            MCInit1000hr=init_f,
        )
        out = np.zeros((len(sub), 3))
        for i, r in sub.iterrows():
            lt = r["local"]
            m.update_weather_metric(lt.year, lt.month, lt.day, lt.hour, r["t_c"], r["rh"], r["tp_cm"], r["srad"], WS_km_hr=r["ws_kmh"])
            mc = m.get_current_fuel_moisture()
            out[i] = [mc["dmc_1_hr"], mc["dmc_10_hr"], mc["dmc_100_hr"]]
        runs[init_f] = out

    jja11 = (sub["local"] >= "2011-06-01") & (sub["local"] < "2011-09-01")
    print("\n=== 4A. 2011 HAZ-AĞU MAKS. FARK (0.05 / 0.20 / 0.35 BAŞLANGIÇ, YÜZDE PUAN) ===")
    for idx, cname in enumerate(["1 sa", "10 sa", "100 sa"]):
        arr05 = runs[0.05][jja11, idx]
        arr20 = runs[0.20][jja11, idx]
        arr35 = runs[0.35][jja11, idx]
        max_diff = float(np.max(np.maximum.reduce([arr05, arr20, arr35]) - np.minimum.reduce([arr05, arr20, arr35])))
        print(f"  {cname}: maks_fark = {max_diff:.6f} yüzde puan | medyan (0.20) = {np.median(arr20):.2f}%")

    # 4B. Metrik arayüz vs elle birim çevrilmiş ana arayüz
    m_us = nfdrs4py.NFDRS4py(Lat=38.4, FuelModel="W", MCInit1hr=0.20, MCInit10hr=0.20, MCInit100hr=0.20, MCInit1000hr=0.20)
    out_us = np.zeros((len(sub), 3))
    for i, r in sub.iterrows():
        lt = r["local"]
        m_us.update_weather(
            lt.year,
            lt.month,
            lt.day,
            lt.hour,
            r["t_c"] * 1.8 + 32.0,
            r["rh"],
            r["tp_cm"] / 2.54,
            r["srad"],
            r["ws_kmh"] / 1.609344,
            False,
        )
        mc = m_us.get_current_fuel_moisture()
        out_us[i] = [mc["dmc_1_hr"], mc["dmc_10_hr"], mc["dmc_100_hr"]]

    diff_api = np.max(np.abs(runs[0.20] - out_us), axis=0)
    print("\n=== 4B. METRİK vs ELLE ÇEVRİLMİŞ ANA ARAYÜZ MAKS. FARK (YÜZDE PUAN) ===")
    print(f"  1 sa: {diff_api[0]:.12f} | 10 sa: {diff_api[1]:.12f} | 100 sa: {diff_api[2]:.12f}")


if __name__ == "__main__":
    main()
