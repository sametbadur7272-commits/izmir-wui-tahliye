"""GOREV 55 (1. kisim) - V1, V2, V4 + EFFIS:
Mevcut dosyalara dokunmadan yeni adlarla EFFIS poligonlari, FIRMS tespitleri
(MODIS + VIIRS SNPP) ve Open-Meteo saatlik hava verilerini indirir.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT_TBL = ROOT / "outputs" / "tables"
OUT_GEO = ROOT / "data" / "processed" / "dogrulama_2025"
OUT_TBL.mkdir(parents=True, exist_ok=True)
OUT_GEO.mkdir(parents=True, exist_ok=True)


def fetch_effis() -> gpd.GeoDataFrame:
    url = (
        "https://maps.effis.emergency.copernicus.eu/effis"
        "?SERVICE=WFS&VERSION=1.0.0&REQUEST=GetFeature"
        "&TYPENAME=ms:modis.ba.poly&BBOX=26.6,37.85,27.5,38.55"
    )
    r = requests.get(url, timeout=45)
    r.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=".gml", delete=False) as tf:
        tf.write(r.content)
        tmp = tf.name
    try:
        gdf = gpd.read_file(tmp)
    finally:
        os.remove(tmp)

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    gdf25 = gdf[gdf["FIREDATE"].astype(str).str.startswith("2025-06") | gdf["FIREDATE"].astype(str).str.startswith("2025-07")].copy()
    cols = [c for c in ["id", "FIREDATE", "FINALDATE", "LASTUPDATE", "COUNTRY", "PROVINCE", "COMMUNE", "AREA_HA", "BROADLEA", "CONIFER", "MIXED", "SCLEROPH", "AGRIAREAS", "OTHERNATLC", "ARTIFSURF"] if c in gdf25.columns]
    print("=== EFFIS 2025-06 / 2025-07 POLIGONLARI ===")
    for idx, row in gdf25.iterrows():
        c = row.geometry.centroid
        b = row.geometry.bounds
        print({k: row[k] for k in cols}, f"centroid=({c.y:.5f}, {c.x:.5f}), bounds={[round(x,4) for x in b]}")

    # Buca olayini ayir: 2025-07-03 civari Buca/Gaziemir/Menderes (lat > 38.25, lon > 27.10)
    buca = gdf25[(gdf25.geometry.centroid.y > 38.25) & (gdf25.geometry.centroid.x > 27.10) & (gdf25["FIREDATE"].astype(str).str.startswith("2025-07"))].copy()
    # Menderes-Seferihisar: 2025-06-29 civari (lat < 38.25, lon < 27.15)
    mend = gdf25[(gdf25.geometry.centroid.y < 38.25) & (gdf25.geometry.centroid.x < 27.15) & (gdf25["FIREDATE"].astype(str).str.startswith("2025-06"))].copy()

    if len(buca):
        buca.to_file(OUT_GEO / "effis_buca2025.gpkg", driver="GPKG")
    if len(mend):
        mend.to_file(OUT_GEO / "effis_menderes_seferihisar2025.gpkg", driver="GPKG")
    print(f"Saved EFFIS Buca={len(buca)} rows, Menderes-Seferihisar={len(mend)} rows")
    return buca, mend


def fetch_firms_turkey() -> dict[str, pd.DataFrame]:
    dfs = {}
    for prod in ["modis", "viirs-snpp", "viirs-j1", "viirs-j2"]:
        u = f"https://firms.modaps.eosdis.nasa.gov/data/country/zips/{prod}_2025_Turkey.csv"
        try:
            r = requests.get(u, headers={"User-Agent": "Mozilla/5.0"}, timeout=45)
            if r.status_code != 200:
                print(f"FIRMS {prod}: HTTP {r.status_code} (atlandi)")
                continue
            from io import StringIO
            df = pd.read_csv(StringIO(r.text))
            df["product"] = prod
            dfs[prod] = df
            print(f"FIRMS {prod}: {len(df)} toplam Turkiye tespiti, tarih araligi {df['acq_date'].min()} .. {df['acq_date'].max()}")
        except Exception as e:
            print(f"FIRMS {prod}: ERR {e}")
    return dfs


def filter_firms_event(
    firms_dfs: dict[str, pd.DataFrame],
    poly_gdf: gpd.GeoDataFrame,
    dates: list[str],
    out_csv: Path,
    label: str,
    buf_deg: float = 0.03,
) -> None:
    minx, miny, maxx, maxy = poly_gdf.total_bounds
    poly_u = poly_gdf.geometry.union_all()
    parts = []
    for prod, df in firms_dfs.items():
        sub = df[
            (df["acq_date"].isin(dates))
            & (df["latitude"] >= miny - buf_deg)
            & (df["latitude"] <= maxy + buf_deg)
            & (df["longitude"] >= minx - buf_deg)
            & (df["longitude"] <= maxx + buf_deg)
        ].copy()
        if not sub.empty:
            pts = gpd.GeoSeries.from_xy(sub["longitude"], sub["latitude"], crs="EPSG:4326")
            sub["in_effis"] = pts.within(poly_u).values
            parts.append(sub)

    if not parts:
        print(f"FIRMS {label}: hic tespit bulunamadi!")
        return

    res = pd.concat(parts, ignore_index=True)
    res["acq_time_str"] = res["acq_time"].astype(str).str.zfill(4)
    res["datetime_utc"] = pd.to_datetime(res["acq_date"] + " " + res["acq_time_str"], format="%Y-%m-%d %H%M")
    res["datetime_trt"] = res["datetime_utc"] + pd.Timedelta(hours=3)
    res = res.sort_values("datetime_utc").reset_index(drop=True)
    keep_cols = [c for c in ["product", "satellite", "instrument", "acq_date", "acq_time_str", "datetime_utc", "datetime_trt", "latitude", "longitude", "frp", "confidence", "daynight", "in_effis"] if c in res.columns]
    res = res[keep_cols]
    res.to_csv(out_csv, index=False)

    in_only = res[res["in_effis"]]
    print(f"\n=== FIRMS {label} ({out_csv.name}) ===")
    print(f"Toplam (bbox): {len(res)}, EFFIS poligonu ici: {len(in_only)}")
    print(f"Ilk tespit (bbox): {res['datetime_trt'].min()} TRT | Son tespit: {res['datetime_trt'].max()} TRT")
    if len(in_only):
        print(f"Ilk tespit (in_effis): {in_only['datetime_trt'].min()} TRT | Son tespit: {in_only['datetime_trt'].max()} TRT")
        print(f"FRP (in_effis): medyan={in_only['frp'].median():.1f} MW, maks={in_only['frp'].max():.1f} MW")


def fetch_open_meteo(lat: float, lon: float, start_date: str, end_date: str, out_csv: Path, label: str) -> None:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": round(lat, 5),
        "longitude": round(lon, 5),
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,wind_gusts_10m,precipitation",
        "wind_speed_unit": "kmh",
        "timezone": "Europe/Istanbul",
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    js = r.json()
    hourly = js["hourly"]
    df = pd.DataFrame(hourly)
    df["latitude_req"] = lat
    df["longitude_req"] = lon
    df["latitude_grid"] = js.get("latitude")
    df["longitude_grid"] = js.get("longitude")
    df["elevation_m"] = js.get("elevation")
    df.to_csv(out_csv, index=False)
    print(f"\n=== OPEN-METEO {label} ({out_csv.name}) ===")
    print(f"Konum: req=({lat:.4f}, {lon:.4f}), grid=({js.get('latitude')}, {js.get('longitude')}), elev={js.get('elevation')} m")
    print(f"Satir: {len(df)}, T_max={df['temperature_2m'].max():.1f} C, RH_min={df['relative_humidity_2m'].min():.0f} %, "
          f"W_max={df['wind_speed_10m'].max():.1f} km/h, Gust_max={df['wind_gusts_10m'].max():.1f} km/h")


def main() -> None:
    buca_eff, mend_eff = fetch_effis()
    firms_dfs = fetch_firms_turkey()

    if len(buca_eff):
        filter_firms_event(
            firms_dfs,
            buca_eff,
            ["2025-07-02", "2025-07-03", "2025-07-04", "2025-07-05", "2025-07-06"],
            OUT_TBL / "firms_buca2025.csv",
            "Buca 2025",
        )
    if len(mend_eff):
        filter_firms_event(
            firms_dfs,
            mend_eff,
            ["2025-06-28", "2025-06-29", "2025-06-30", "2025-07-01", "2025-07-02", "2025-07-03"],
            OUT_TBL / "firms_menderes_seferihisar2025.csv",
            "Menderes-Seferihisar 2025",
        )

    # V4: Buca merkez (38.385, 27.175) veya Zafer/Kaynaklar cevresi; Menderes-Seferihisar merkez (EFFIS centroid)
    # Buca merkez: 38.388, 27.175 (Buca ilce merkezi) ve yangin alani yakini
    fetch_open_meteo(38.3880, 27.1750, "2025-07-03", "2025-07-04", OUT_TBL / "hava_buca2025.csv", "Buca Merkez")
    if len(mend_eff):
        mc = mend_eff.geometry.union_all().centroid
        fetch_open_meteo(mc.y, mc.x, "2025-06-29", "2025-07-02", OUT_TBL / "hava_menderes2025.csv", "Menderes-Seferihisar")


if __name__ == "__main__":
    main()
