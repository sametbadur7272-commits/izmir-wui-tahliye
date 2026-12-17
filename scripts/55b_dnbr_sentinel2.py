"""GOREV 55 (1. kisim) - V3:
1) EFFIS poligonlarini tam olay tarihine gore temizler (Buca: 2025-07-03, Menderes-Seferihisar: 2025-06-29)
2) study_areas.gpkg mahalleleri ile Buca yangin sinirinin kesisimini hesaplar
3) Earth Search STAC Sentinel-2 L2A ile yangin oncesi/sonrasi en yakin bulutsuz sahnelerden dNBR (20m) hesaplar
4) dNBR > 0.27 esigiyle yanmis alan poligonlarini GPKG olarak kaydeder ve EFFIS/rapor edilen alanlarla karsilastirir.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from shapely.geometry import shape
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT_GEO = ROOT / "data" / "processed" / "dogrulama_2025"
OUT_TBL = ROOT / "outputs" / "tables"
STAC_URL = "https://earth-search.aws.element84.com/v1/search"


def clean_effis_and_check_mahalleler() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    buca = gpd.read_file(OUT_GEO / "effis_buca2025.gpkg")
    buca = buca[buca["FIREDATE"].astype(str).str.startswith("2025-07-03")].copy()
    buca.to_file(OUT_GEO / "effis_buca2025.gpkg", driver="GPKG")

    mend = gpd.read_file(OUT_GEO / "effis_menderes_seferihisar2025.gpkg")
    mend = mend[mend["FIREDATE"].astype(str).str.startswith("2025-06-29")].copy()
    mend.to_file(OUT_GEO / "effis_menderes_seferihisar2025.gpkg", driver="GPKG")

    buca_utm = buca.to_crs("EPSG:32635")
    mend_utm = mend.to_crs("EPSG:32635")
    print(f"EFFIS Buca (2025-07-03): {len(buca)} poligon, AREA_HA={buca['AREA_HA'].astype(float).sum():.1f} ha, geom_ha={buca_utm.area.sum()/1e4:.1f} ha")
    print(f"EFFIS Menderes-Seferihisar (2025-06-29): {len(mend)} poligon, AREA_HA={mend['AREA_HA'].astype(float).sum():.1f} ha, geom_ha={mend_utm.area.sum()/1e4:.1f} ha")

    # Mahalle kesisimleri
    mah = gpd.read_file(ROOT / "data" / "processed" / "study_areas.gpkg", layer="mahalleler").to_crs("EPSG:32635")
    buca_u = buca_utm.geometry.union_all()
    print("\n=== Buca EFFIS - Mahalle Kesisimleri ===")
    for _, r in mah.iterrows():
        inter = r.geometry.intersection(buca_u)
        mah_ha = r.geometry.area / 1e4
        int_ha = inter.area / 1e4
        dist_m = r.geometry.distance(buca_u)
        print(f"  {r['name']}: mah_ha={mah_ha:.1f}, yanan_kesisim_ha={int_ha:.1f} ({100*int_ha/mah_ha:.1f}%), sinira_mesafe={dist_m:.0f} m")

    return buca, mend


def search_stac_best(bbox: list[float], date_range: str, max_cloud: float = 20.0) -> dict | None:
    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox,
        "datetime": date_range,
        "limit": 25,
        "query": {"eo:cloud_cover": {"lt": max_cloud}},
    }
    r = requests.post(STAC_URL, json=payload, timeout=30)
    r.raise_for_status()
    feats = r.json().get("features", [])
    if not feats:
        return None
    # Bbox'i en iyi kapsayan ve bulutu az sahneleri sirala; MGRS tile'i ayni olanlari tercih etmek icin liste dondurelim
    return feats


def pick_matching_pair(pre_feats: list[dict], post_feats: list[dict], poly_geom_4326) -> tuple[dict, dict]:
    # Ayni MGRS tile icinde en yakin pre (en gec) ve post (en erken) sahneyi sec, AOI'yi kapsayan
    def tile_id(f):
        p = f["properties"]
        return f"{p.get('grid:code', '')}"

    pre_sorted = sorted(pre_feats, key=lambda f: f["properties"]["datetime"], reverse=True)
    post_sorted = sorted(post_feats, key=lambda f: f["properties"]["datetime"])

    for pre in pre_sorted:
        t_pre = tile_id(pre)
        for post in post_sorted:
            if tile_id(post) == t_pre:
                g_pre = shape(pre["geometry"])
                g_post = shape(post["geometry"])
                if g_pre.contains(poly_geom_4326) and g_post.contains(poly_geom_4326):
                    return pre, post
    # Fallback: sadece ilk pre/post iceren
    for pre in pre_sorted:
        if shape(pre["geometry"]).contains(poly_geom_4326):
            for post in post_sorted:
                if shape(post["geometry"]).contains(poly_geom_4326):
                    return pre, post
    return pre_sorted[0], post_sorted[0]


def read_band_to_grid(href: str, dst_crs, dst_transform, dst_shape: tuple[int, int], resampling=Resampling.bilinear) -> np.ndarray:
    with rasterio.open(href) as src:
        dst = np.zeros(dst_shape, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=resampling,
        )
        return dst


def compute_dnbr_event(
    name: str,
    effis_gdf: gpd.GeoDataFrame,
    pre_range: str,
    post_range: str,
    out_gpkg: Path,
    out_tif: Path,
    dnbr_thresh: float = 0.27,
) -> dict:
    effis_utm = effis_gdf.to_crs("EPSG:32635")
    # AOI: EFFIS + 2 km buffer
    aoi_utm = effis_utm.buffer(2000.0).union_all()
    aoi_4326 = gpd.GeoSeries([aoi_utm], crs="EPSG:32635").to_crs("EPSG:4326").iloc[0]
    bbox = list(aoi_4326.bounds)

    pre_feats = search_stac_best(bbox, pre_range, max_cloud=20.0)
    post_feats = search_stac_best(bbox, post_range, max_cloud=20.0)
    if not pre_feats or not post_feats:
        raise RuntimeError(f"{name}: STAC sahnesi bulunamadi! pre={len(pre_feats or [])}, post={len(post_feats or [])}")

    pre_f, post_f = pick_matching_pair(pre_feats, post_feats, gpd.GeoSeries([effis_gdf.geometry.union_all()], crs="EPSG:4326").iloc[0])
    print(f"\n=== {name} SENTINEL-2 L2A SAHNELERI ===")
    print(f"  Pre : {pre_f['id']} | {pre_f['properties']['datetime']} | cloud={pre_f['properties'].get('eo:cloud_cover')}%")
    print(f"  Post: {post_f['id']} | {post_f['properties']['datetime']} | cloud={post_f['properties'].get('eo:cloud_cover')}%")

    # Hedef 20m UTM grid (EPSG:32635)
    minx, miny, maxx, maxy = aoi_utm.bounds
    res = 20.0
    minx = np.floor(minx / res) * res
    miny = np.floor(miny / res) * res
    maxx = np.ceil(maxx / res) * res
    maxy = np.ceil(maxy / res) * res
    width = int(round((maxx - minx) / res))
    height = int(round((maxy - miny) / res))
    transform = rasterio.transform.from_origin(minx, maxy, res, res)
    dst_shape = (height, width)
    dst_crs = "EPSG:32635"

    # Asset anahtarlari (Earth Search v1: nir=B08, swir22=B12, scl=SCL)
    def get_href(feat, keys):
        assets = feat["assets"]
        for k in keys:
            if k in assets:
                return assets[k]["href"]
        raise KeyError(f"Asset {keys} not in {list(assets.keys())}")

    pre_b08 = read_band_to_grid(get_href(pre_f, ["nir", "B08"]), dst_crs, transform, dst_shape, Resampling.bilinear)
    pre_b12 = read_band_to_grid(get_href(pre_f, ["swir22", "B12"]), dst_crs, transform, dst_shape, Resampling.bilinear)
    pre_scl = read_band_to_grid(get_href(pre_f, ["scl", "SCL"]), dst_crs, transform, dst_shape, Resampling.nearest)

    post_b08 = read_band_to_grid(get_href(post_f, ["nir", "B08"]), dst_crs, transform, dst_shape, Resampling.bilinear)
    post_b12 = read_band_to_grid(get_href(post_f, ["swir22", "B12"]), dst_crs, transform, dst_shape, Resampling.bilinear)
    post_scl = read_band_to_grid(get_href(post_f, ["scl", "SCL"]), dst_crs, transform, dst_shape, Resampling.nearest)

    # Sentinel-2 L2A reflectance + nodata/cloud/water mask (SCL: 0=nodata,1=sat,3=shadow,6=water,8=cloud_med,9=cloud_high,10=cirrus)
    bad_scl = {0, 1, 3, 6, 8, 9, 10}
    valid = (
        (pre_b08 > 0) & (pre_b12 > 0) & (post_b08 > 0) & (post_b12 > 0)
        & (~np.isin(pre_scl.astype(int), list(bad_scl)))
        & (~np.isin(post_scl.astype(int), list(bad_scl)))
    )
    nbr_pre = np.where(valid, (pre_b08 - pre_b12) / (pre_b08 + pre_b12 + 1e-9), np.nan)
    nbr_post = np.where(valid, (post_b08 - post_b12) / (post_b08 + post_b12 + 1e-9), np.nan)
    dnbr = nbr_pre - nbr_post

    # GeoTIFF kaydet
    with rasterio.open(
        out_tif, "w", driver="GTiff", height=height, width=width, count=1,
        dtype="float32", crs=dst_crs, transform=transform, nodata=np.nan, compress="deflate"
    ) as dst:
        dst.write(dnbr.astype(np.float32), 1)

    # Poligonlastir (dNBR > dnbr_thresh), EFFIS + 2 km AOI icinde, ve ayrica 100m bufferli EFFIS icinde raporla
    mask_27 = (dnbr > dnbr_thresh) & np.isfinite(dnbr)
    mask_10 = (dnbr > 0.10) & np.isfinite(dnbr)
    px_ha = (res * res) / 1e4

    geoms = [shape(g) for g, val in shapes(mask_27.astype(np.uint8), mask=mask_27, transform=transform) if val == 1]
    gdf_poly = gpd.GeoDataFrame(geometry=geoms, crs=dst_crs)
    gdf_poly["area_ha"] = gdf_poly.area / 1e4
    # 0.5 ha'dan kucuk gurultu piksellerini temizle (veya ham vs temiz raporla)
    gdf_clean = gdf_poly[gdf_poly["area_ha"] >= 0.5].copy()
    gdf_clean.to_file(out_gpkg, driver="GPKG")

    effis_buf500 = effis_utm.buffer(500.0).union_all()
    in_effis_500 = gdf_clean[gdf_clean.intersects(effis_buf500)]

    area_raw_27 = float(mask_27.sum() * px_ha)
    area_clean_27 = float(gdf_clean["area_ha"].sum())
    area_effis500_27 = float(in_effis_500["area_ha"].sum())
    area_raw_10 = float(mask_10.sum() * px_ha)

    print(f"  dNBR > {dnbr_thresh} (tum 2km AOI ham): {area_raw_27:.1f} ha")
    print(f"  dNBR > {dnbr_thresh} (>=0.5 ha parcalar, GPKG): {area_clean_27:.1f} ha ({len(gdf_clean)} parca)")
    print(f"  dNBR > {dnbr_thresh} (EFFIS+500m icindeki parcalar): {area_effis500_27:.1f} ha")
    print(f"  dNBR > 0.10 (dusuk+orta+yuksek, tum 2km AOI ham): {area_raw_10:.1f} ha")
    return {
        "name": name,
        "pre_id": pre_f["id"],
        "pre_dt": pre_f["properties"]["datetime"],
        "post_id": post_f["id"],
        "post_dt": post_f["properties"]["datetime"],
        "area_27_aoi_ha": area_raw_27,
        "area_27_gpkg_ha": area_clean_27,
        "area_27_effis500_ha": area_effis500_27,
        "area_10_aoi_ha": area_raw_10,
    }


def main() -> None:
    buca_eff, mend_eff = clean_effis_and_check_mahalleler()
    compute_dnbr_event(
        "Buca 2025",
        buca_eff,
        "2025-06-15T00:00:00Z/2025-07-02T23:59:59Z",
        "2025-07-06T00:00:00Z/2025-07-25T23:59:59Z",
        OUT_GEO / "dnbr_buca2025.gpkg",
        OUT_GEO / "dnbr_buca2025_20m.tif",
    )
    compute_dnbr_event(
        "Menderes-Seferihisar 2025",
        mend_eff,
        "2025-06-10T00:00:00Z/2025-06-28T23:59:59Z",
        "2025-07-03T00:00:00Z/2025-07-25T23:59:59Z",
        OUT_GEO / "dnbr_menderes_seferihisar2025.gpkg",
        OUT_GEO / "dnbr_menderes_seferihisar2025_20m.tif",
    )


if __name__ == "__main__":
    main()
