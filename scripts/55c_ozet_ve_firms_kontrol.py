"""GOREV 55 (1. kisim) - FIRMS Buca/Menderes temiz yeniden filtre + V4/V5 ozet kontrol."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT_TBL = ROOT / "outputs" / "tables"
OUT_GEO = ROOT / "data" / "processed" / "dogrulama_2025"


def refilter_firms(effis_path: Path, dates: list[str], out_csv: Path, label: str, start_trt: str) -> dict:
    eff = gpd.read_file(effis_path).to_crs("EPSG:4326")
    minx, miny, maxx, maxy = eff.total_bounds
    poly_u = eff.geometry.union_all()
    buf = 0.02

    parts = []
    for prod in ["modis", "viirs-snpp"]:
        u = f"https://firms.modaps.eosdis.nasa.gov/data/country/zips/{prod}_2025_Turkey.csv"
        r = requests.get(u, headers={"User-Agent": "Mozilla/5.0"}, timeout=45)
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text))
        df["product"] = prod
        sub = df[
            (df["acq_date"].isin(dates))
            & (df["latitude"] >= miny - buf)
            & (df["latitude"] <= maxy + buf)
            & (df["longitude"] >= minx - buf)
            & (df["longitude"] <= maxx + buf)
        ].copy()
        if not sub.empty:
            pts = gpd.GeoSeries.from_xy(sub["longitude"], sub["latitude"], crs="EPSG:4326")
            sub["in_effis"] = pts.within(poly_u).values
            parts.append(sub)

    res = pd.concat(parts, ignore_index=True)
    res["acq_time_str"] = res["acq_time"].astype(str).str.zfill(4)
    res["datetime_utc"] = pd.to_datetime(res["acq_date"] + " " + res["acq_time_str"], format="%Y-%m-%d %H%M")
    res["datetime_trt"] = res["datetime_utc"] + pd.Timedelta(hours=3)
    res = res[res["datetime_trt"] >= pd.Timestamp(start_trt)].sort_values("datetime_utc").reset_index(drop=True)
    keep = [c for c in ["product", "satellite", "instrument", "acq_date", "acq_time_str", "datetime_utc", "datetime_trt", "latitude", "longitude", "frp", "confidence", "daynight", "in_effis"] if c in res.columns]
    res = res[keep]
    res.to_csv(out_csv, index=False)

    in_eff = res[res["in_effis"]]
    print(f"\n=== {label} ({out_csv.name}) ===")
    print(f"Toplam (bbox+buffer, >= {start_trt}): {len(res)} | EFFIS ici: {len(in_eff)}")
    print(f"Ilk tespit (all): {res['datetime_trt'].min()} TRT | ({res.iloc[0]['latitude']:.4f}, {res.iloc[0]['longitude']:.4f}) | {res.iloc[0]['product']} | FRP={res.iloc[0]['frp']}")
    print(f"Son tespit (all): {res['datetime_trt'].max()} TRT")
    if len(in_eff):
        print(f"Ilk tespit (in_effis): {in_eff['datetime_trt'].min()} TRT | ({in_eff.iloc[0]['latitude']:.4f}, {in_eff.iloc[0]['longitude']:.4f}) | FRP={in_eff.iloc[0]['frp']}")
        print(f"Son tespit (in_effis): {in_eff['datetime_trt'].max()} TRT | FRP medyan={in_eff['frp'].median():.1f} MW, maks={in_eff['frp'].max():.1f} MW")
    return {
        "n_bbox": len(res),
        "n_effis": len(in_eff),
        "first_trt": str(res["datetime_trt"].min()),
        "last_trt": str(res["datetime_trt"].max()),
        "max_frp": float(res["frp"].max()),
    }


def summarize_weather(csv_path: Path, t_start: str, t_end: str, label: str) -> None:
    df = pd.read_csv(csv_path)
    df["dt"] = pd.to_datetime(df["time"])
    w = df[(df["dt"] >= pd.Timestamp(t_start)) & (df["dt"] <= pd.Timestamp(t_end))]
    print(f"\n=== {label} ({t_start} .. {t_end} TRT) ===")
    print(f"  T: min={w['temperature_2m'].min():.1f}, maks={w['temperature_2m'].max():.1f} C")
    print(f"  RH: min={w['relative_humidity_2m'].min():.0f}, maks={w['relative_humidity_2m'].max():.0f} %")
    print(f"  Ruzgar 10m: ort={w['wind_speed_10m'].mean():.1f}, maks={w['wind_speed_10m'].max():.1f} km/h")
    print(f"  Hamle (gusts): maks={w['wind_gusts_10m'].max():.1f} km/h")
    # Baslangic ani
    row0 = w.iloc[0]
    print(f"  Baslangic saati ({row0['time']}): T={row0['temperature_2m']:.1f} C, RH={row0['relative_humidity_2m']:.0f}%, W={row0['wind_speed_10m']:.1f} km/h, dir={row0['wind_direction_10m']:.0f} deg, gust={row0['wind_gusts_10m']:.1f} km/h")


def main() -> None:
    b_f = refilter_firms(
        OUT_GEO / "effis_buca2025.gpkg",
        ["2025-07-03", "2025-07-04", "2025-07-05"],
        OUT_TBL / "firms_buca2025.csv",
        "FIRMS Buca 2025",
        "2025-07-03 15:00:00",
    )
    m_f = refilter_firms(
        OUT_GEO / "effis_menderes_seferihisar2025.gpkg",
        ["2025-06-29", "2025-06-30", "2025-07-01", "2025-07-02"],
        OUT_TBL / "firms_menderes_seferihisar2025.csv",
        "FIRMS Menderes-Seferihisar 2025",
        "2025-06-29 12:00:00",
    )

    summarize_weather(OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00", "2025-07-04 18:00", "Open-Meteo Buca")
    summarize_weather(OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00", "2025-07-02 12:00", "Open-Meteo Menderes-Seferihisar")

    # V5 Ozet CSV
    summary = pd.DataFrame([
        {
            "olay": "Buca 2025",
            "baslangic_trt": "2025-07-03 ~15:50-16:00",
            "kontrol_altina_alma_trt": "2025-07-04 (yaklasik ~24 saat)",
            "rapor_orman_ha": 1544.0,
            "rapor_toplam_ha": 1599.8,
            "effis_ha": 1623.0,
            "dnbr_gt_027_gpkg_ha": 1405.9,
            "dnbr_gt_010_aoi_ha": 1720.3,
            "firms_n_bbox": b_f["n_bbox"],
            "firms_n_effis": b_f["n_effis"],
            "firms_ilk_trt": b_f["first_trt"],
            "firms_son_trt": b_f["last_trt"],
            "firms_maks_frp_mw": b_f["max_frp"],
        },
        {
            "olay": "Menderes-Seferihisar 2025",
            "baslangic_trt": "2025-06-29 ~12:57",
            "kontrol_altina_alma_trt": "2025-07-02 (kismi kontrol 2025-07-01 aksam, ~72 saat)",
            "rapor_orman_ha": 6164.0,
            "rapor_toplam_ha": 10000.0,
            "effis_ha": 10016.0,
            "dnbr_gt_027_gpkg_ha": 8828.8,
            "dnbr_gt_010_aoi_ha": 10051.8,
            "firms_n_bbox": m_f["n_bbox"],
            "firms_n_effis": m_f["n_effis"],
            "firms_ilk_trt": m_f["first_trt"],
            "firms_son_trt": m_f["last_trt"],
            "firms_maks_frp_mw": m_f["max_frp"],
        },
    ])
    summary.to_csv(OUT_TBL / "dogrulama_2025_olay_ozeti.csv", index=False)
    print("\nSaved dogrulama_2025_olay_ozeti.csv")


if __name__ == "__main__":
    main()
