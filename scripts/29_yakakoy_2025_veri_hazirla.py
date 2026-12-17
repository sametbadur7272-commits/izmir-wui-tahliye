"""4.9-a/b/c: Yakaköy 27 Haziran 2025 doğrulama verileri (EFFIS, Sentinel-2 dNBR, FIRMS, ERA5 saatlik rüzgâr).
MTT KOŞUSU YOK.
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject, transform_bounds
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
MTT_DIR = ROOT / "data" / "processed" / "mtt"
VAL_DIR = ROOT / "data" / "processed" / "validation_2025"
TAB_DIR = ROOT / "outputs" / "tables"
BURNABLE = {101, 102, 145, 147, 165, 188}


def fetch_effis_yakakoy() -> gpd.GeoDataFrame | None:
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    # EFFIS REST API v2: historical + current
    for ep in ["historical", "current"]:
        url = f"https://api.effis.emergency.copernicus.eu/rest/2/burntareas/{ep}/?country=TR&firedate__gte=2025-06-25&firedate__lte=2025-07-01&limit=100"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode("utf-8"))
            results = data.get("results", data.get("features", []))
            print(f"  EFFIS REST ({ep}): {len(results)} TR kaydı (25-30 Haz 2025)")
            if results:
                # GeoJSON FeatureCollection veya dict listesi olabilir
                if "geometry" in results[0] and "type" in results[0] and results[0]["type"] == "Feature":
                    gdf = gpd.GeoDataFrame.from_features(results, crs="EPSG:4326")
                else:
                    from shapely.geometry import shape
                    geoms = [shape(x["shape"]) if "shape" in x else shape(x["geom"]) if "geom" in x else shape(x["geometry"]) for x in results]
                    gdf = gpd.GeoDataFrame(results, geometry=geoms, crs="EPSG:4326")
                # Bornova / Yakaköy kutusu: 27.15..27.40, 38.40..38.55
                sub = gdf.cx[27.15:27.40, 38.40:38.55].copy()
                if not sub.empty:
                    sub_p = sub.to_crs("EPSG:5253")
                    out_p = VAL_DIR / "effis_yakakoy_2025.geojson"
                    sub_p.to_file(out_p, driver="GeoJSON")
                    print(f"  EFFIS Yakaköy bulundu ({len(sub_p)} poligon): alan={sub_p.geometry.area.sum()/1e4:.2f} ha")
                    return sub_p
        except Exception as e:
            print(f"  EFFIS REST ({ep}) hata: {e}")

    # WFS season/2025 fallback
    for layer in ["ms:modis.ba.poly.season", "ms:effis.nrt.ba.poly"]:
        params = {
            "service": "WFS", "version": "2.0.0", "request": "GetFeature",
            "typeNames": layer, "outputFormat": "application/json",
            "bbox": "38.40,27.15,38.55,27.40,urn:ogc:def:crs:EPSG::4326",
        }
        url = "https://maps.effis.emergency.copernicus.eu/effis?" + urllib.parse.urlencode(params)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as r:
                d = json.loads(r.read().decode("utf-8"))
            feats = d.get("features", [])
            if feats:
                gdf = gpd.GeoDataFrame.from_features(feats, crs="EPSG:4326").to_crs("EPSG:5253")
                gdf.to_file(VAL_DIR / "effis_yakakoy_2025.geojson", driver="GeoJSON")
                print(f"  EFFIS WFS ({layer}) Yakaköy: {len(gdf)} poligon, alan={gdf.geometry.area.sum()/1e4:.2f} ha")
                return gdf
        except Exception as e:
            print(f"  EFFIS WFS ({layer}) hata: {e}")
    return None


def _get_pc_sas_token() -> str:
    url = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))["token"]


def _read_band_to_grid(href: str, token: str, dst_shape: tuple[int, int], dst_tr, dst_crs) -> np.ndarray:
    signed = f"{href}?{token}"
    with rasterio.open(signed) as src:
        out = np.full(dst_shape, np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=out,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_tr,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            src_nodata=0,
            dst_nodata=np.nan,
        )
    return out


def compute_sentinel2_dnbr(effis_gdf: gpd.GeoDataFrame | None) -> None:
    fuel_tif = MTT_DIR / "fuel_dusuk_20m_bornova_yakakoy_v2.tif"
    with rasterio.open(fuel_tif) as ds:
        fuel_arr = ds.read(1)
        tr = ds.transform
        crs = ds.crs
        shape = fuel_arr.shape
        bounds = ds.bounds

    burn_mask = np.isin(fuel_arr, list(BURNABLE))

    # Pre-fire: 2025-06-25, Post-fire: 2025-06-30 (ikisi de <0.01% bulut, T35SNC)
    stac_url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
    body = json.dumps({
        "collections": ["sentinel-2-l2a"],
        "ids": [
            "S2B_MSIL2A_20250625T085559_R007_T35SNC_20250625T115539",
            "S2C_MSIL2A_20250630T085621_R007_T35SNC_20250630T143419",
        ],
    }).encode("utf-8")
    req = urllib.request.Request(stac_url, data=body, headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        feats = {f["id"]: f for f in json.loads(r.read().decode("utf-8"))["features"]}

    token = _get_pc_sas_token()
    pre_id = "S2B_MSIL2A_20250625T085559_R007_T35SNC_20250625T115539"
    post_id = "S2C_MSIL2A_20250630T085621_R007_T35SNC_20250630T143419"

    b08_pre = _read_band_to_grid(feats[pre_id]["assets"]["B08"]["href"], token, shape, tr, crs)
    b12_pre = _read_band_to_grid(feats[pre_id]["assets"]["B12"]["href"], token, shape, tr, crs)
    b08_post = _read_band_to_grid(feats[post_id]["assets"]["B08"]["href"], token, shape, tr, crs)
    b12_post = _read_band_to_grid(feats[post_id]["assets"]["B12"]["href"], token, shape, tr, crs)

    nbr_pre = (b08_pre - b12_pre) / np.where((b08_pre + b12_pre) == 0, np.nan, b08_pre + b12_pre)
    nbr_post = (b08_post - b12_post) / np.where((b08_post + b12_post) == 0, np.nan, b08_post + b12_post)
    dnbr = nbr_pre - nbr_post
    dnbr_masked = np.where(burn_mask, dnbr, np.nan)

    out_tif = VAL_DIR / "dnbr_yakakoy_2025_20m.tif"
    with rasterio.open(
        out_tif, "w", driver="GTiff", height=shape[0], width=shape[1], count=1,
        dtype="float32", crs=crs, transform=tr, nodata=-9999.0, compress="lzw",
    ) as dst:
        dst.write(np.where(np.isfinite(dnbr_masked), dnbr_masked, -9999.0).astype(np.float32), 1)

    px_ha = (20.0 * 20.0) / 10000.0  # 0.04 ha/piksel
    # Yanmış alan karşılaştırması (hem tüm ızgara hem Yakaköy mahalle sınırı içi)
    study_gpkg = ROOT / "data/processed/study_areas.gpkg"
    mah = gpd.read_file(study_gpkg, layer="mahalleler")
    yk_poly = mah[mah["target_name"] == "Yakaköy"].geometry.iloc[0]
    yk_mask = ~geometry_mask([yk_poly], out_shape=shape, transform=tr, invert=False, all_touched=True)

    print("\n=== 4.9-a) SENTINEL-2 dNBR (2025-06-25 -> 2025-06-30, 20 m, yanmazlar maskeli) ===")
    for thr in [0.10, 0.27]:
        m_all = burn_mask & (dnbr_masked >= thr)
        m_yk = m_all & yk_mask
        print(f"  dNBR >= {thr:.2f}: tüm_ızgara={int(m_all.sum())*px_ha:.2f} ha | Yakaköy_içi={int(m_yk.sum())*px_ha:.2f} ha")

    if effis_gdf is not None and not effis_gdf.empty:
        eff_mask = ~geometry_mask(list(effis_gdf.geometry), out_shape=shape, transform=tr, invert=False, all_touched=True)
        eff_burn = eff_mask & burn_mask
        print(f"  EFFIS poligon alanı: ham={effis_gdf.geometry.area.sum()/1e4:.2f} ha | yanabilir_20m={int(eff_burn.sum())*px_ha:.2f} ha")
        for thr in [0.10, 0.27]:
            m_d = burn_mask & (dnbr_masked >= thr)
            inter = int(np.sum(m_d & eff_burn))
            union = int(np.sum(m_d | eff_burn))
            iou = inter / union if union > 0 else 0.0
            dice = (2.0 * inter) / (int(m_d.sum()) + int(eff_burn.sum())) if (m_d.sum() + eff_burn.sum()) > 0 else 0.0
            print(f"  EFFIS vs dNBR>={thr:.2f}: IoU={iou:.3f}, Dice={dice:.3f}, kesişim={inter*px_ha:.2f} ha")


def check_firms_2025() -> None:
    print("\n=== 4.9-b) NASA FIRMS 2025-06-27 KONTROLÜ ===")
    # Açık ülke/yıllık arşiv URL'lerini dene (MAP_KEY olmadan erişim var mı)
    urls = [
        "https://firms.modaps.eosdis.nasa.gov/data/country/zips/viirs-snpp_2025_Turkey.csv",
        "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/2025/viirs-snpp_2025_Turkey.csv",
        "https://firms.modaps.eosdis.nasa.gov/data/country/modis/2025/modis_2025_Turkey.csv",
    ]
    for u in urls:
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                df = pd.read_csv(r)
            sub = df[(df["latitude"] >= 38.40) & (df["latitude"] <= 38.55) & (df["longitude"] >= 27.15) & (df["longitude"] <= 27.40) & (df["acq_date"].isin(["2025-06-27", "2025-06-28"]))]
            print(f"  OK {u}: {len(sub)} tespit")
            if not sub.empty:
                print(sub[["latitude", "longitude", "acq_date", "acq_time", "satellite", "frp"]].sort_values(["acq_date", "acq_time"]).to_string(index=False))
                sub.to_csv(VAL_DIR / "firms_yakakoy_2025.csv", index=False)
                return
        except Exception as e:
            print(f"  {u}: {e}")
    print("  NOT: FIRMS 2025 arşivi için ücretsiz MAP_KEY veya ülke arşivi ZIP/CSV indirmesi gerekiyor.")


def extract_era5_event_wind() -> None:
    print("\n=== 4.9-c) ERA5 2025-06-27 SAATLİK RÜZGÂR (Yakaköy: era5_ts_38.5_27.3.nc) ===")
    ds = xr.open_dataset(ROOT / "data/raw/era5_ts/era5_ts_38.5_27.3.nc")
    t_col = "valid_time" if "valid_time" in ds else "time"
    sub = ds.sel({t_col: slice("2025-06-27T00:00:00", "2025-06-27T23:00:00")})
    df = sub[["u10", "v10"]].to_dataframe().reset_index()
    df["utc"] = pd.to_datetime(df[t_col]).dt.strftime("%H:%M")
    df["trt"] = (pd.to_datetime(df[t_col]) + pd.Timedelta(hours=3)).dt.strftime("%m-%d %H:%M")
    df["u10_kmh"] = np.hypot(df["u10"], df["v10"]) * 3.6
    df["wind_from_deg"] = (np.degrees(np.arctan2(-df["u10"], -df["v10"]))) % 360.0
    print(df[["utc", "trt", "u10_kmh", "wind_from_deg"]].round(1).to_string(index=False))
    df.to_csv(VAL_DIR / "era5_yakakoy_20250627.csv", index=False)
    ds.close()

    # Mevcut ERA5 P95 ile karşılaştırma
    v3 = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_v3.csv")
    yk_e = v3[(v3["mahalle"] == "Yakaköy") & (v3["wind_source"] == "ERA5_P95")][["period", "u10_kmh", "wind_from_deg"]].drop_duplicates()
    print("\n  Mevcut model ERA5_P95 (Yakaköy):")
    print(yk_e.to_string(index=False))
    print(f"  2025-06-27 öğle/akşam (12:00-20:00 TRT) hız: medyan={df.iloc[9:18]['u10_kmh'].median():.2f}, maks={df.iloc[9:18]['u10_kmh'].max():.2f} km/s")


def main() -> None:
    eff = fetch_effis_yakakoy()
    compute_sentinel2_dnbr(eff)
    check_firms_2025()
    extract_era5_event_wind()


if __name__ == "__main__":
    main()
