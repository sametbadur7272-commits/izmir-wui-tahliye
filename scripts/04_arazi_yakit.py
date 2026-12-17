"""Aşama 2.4: Copernicus GLO-30 DEM, eğim/bakı, yol eğimi (%), ESA WorldCover 10m ve EFFIS 2025 yanmış alan."""

from __future__ import annotations

import math
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox
import pandas as pd
import rasterio
import requests
import yaml
from rasterio.mask import mask
from rasterio.warp import Resampling, calculate_default_transform, reproject

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRS_PROJ = CFG["crs_projected"]
CRS_GEO = CFG["crs_geographic"]
NET_BUF = float(CFG["wui"]["network_buffer_m"])

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MAP_DIR = ROOT / "outputs" / "maps"
TAB_DIR = ROOT / "outputs" / "tables"

DEM_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_N38_00_E027_00_DEM/"
    "Copernicus_DSM_COG_10_N38_00_E027_00_DEM.tif"
)
WC_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
    "v200/2021/map/ESA_WorldCover_10m_2021_v200_N36E027_Map.tif"
)

WC_CLASSES = {
    10: "Tree cover",
    20: "Çalılık (Shrubland)",
    30: "Otlak (Grassland)",
    40: "Tarım (Cropland)",
    50: "Yerleşim (Built-up)",
    60: "Çıplak/Seyrek (Bare/sparse)",
    70: "Kar/Buz",
    80: "Su (Permanent water)",
    90: "Sulak alan",
    95: "Mangrov",
    100: "Yosun/Liken",
}


def download_file(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10000:
        print(f"Önbellekten kullanılıyor: {dest.name}")
        return True
    print(f"İndiriliyor: {url}")
    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        print(f"İndirildi: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return True
    except Exception as exc:
        print(f"HATA indirme başarısız ({url}): {exc}")
        if dest.exists():
            dest.unlink()
        return False


def clip_and_reproject(
    src_path: Path,
    clip_geom_geo,
    dst_path: Path,
    dst_crs: str,
    resampling: Resampling,
    nodata_val: float,
) -> tuple[np.ndarray, rasterio.Affine, dict]:
    """Rasterı coğrafi poligona göre kırpar ve hedef CRS'ye yeniden projekte eder."""
    with rasterio.open(src_path) as src:
        out_img, out_transform = mask(src, [clip_geom_geo], crop=True, filled=True, nodata=nodata_val)
        src_crs = src.crs
        src_dtype = src.dtypes[0]
        h, w = out_img.shape[1], out_img.shape[2]
        bounds = rasterio.transform.array_bounds(h, w, out_transform)

        transform, width, height = calculate_default_transform(
            src_crs, dst_crs, w, h, *bounds
        )
        dst_arr = np.full((1, height, width), nodata_val, dtype=src_dtype)
        reproject(
            source=out_img,
            destination=dst_arr,
            src_transform=out_transform,
            src_crs=src_crs,
            src_nodata=nodata_val,
            dst_transform=transform,
            dst_crs=dst_crs,
            dst_nodata=nodata_val,
            resampling=resampling,
        )
        meta = src.meta.copy()
        meta.update(
            driver="GTiff",
            crs=dst_crs,
            transform=transform,
            width=width,
            height=height,
            nodata=nodata_val,
            compress="deflate",
        )
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(dst_path, "w", **meta) as dst:
            dst.write(dst_arr)
    return dst_arr[0], transform, meta


def compute_slope_aspect(dem: np.ndarray, transform: rasterio.Affine, nodata: float):
    """DEM dizisinden eğim (derece), eğim (%) ve bakı (0-360 derece) hesaplar."""
    dx = abs(transform.a)
    dy = abs(transform.e)
    arr = dem.astype(np.float32)
    valid = (arr != nodata) & np.isfinite(arr)
    arr_filled = np.where(valid, arr, np.nan)

    dz_dy, dz_dx = np.gradient(arr_filled, dy, dx)
    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    slope_deg = np.degrees(slope_rad)
    slope_pct = np.tan(slope_rad) * 100.0

    # Bakı: kuzey=0, saat yönünde 0-360
    aspect = (np.degrees(np.arctan2(-dz_dx, dz_dy)) + 360.0) % 360.0
    slope_deg = np.where(np.isfinite(slope_deg), slope_deg, nodata).astype(np.float32)
    slope_pct = np.where(np.isfinite(slope_pct), slope_pct, nodata).astype(np.float32)
    aspect = np.where(np.isfinite(aspect), aspect, nodata).astype(np.float32)
    return slope_deg, slope_pct, aspect


def add_road_grades(area_key: str, dem_path: Path) -> dict:
    """Düğüm yükseltilerini DEM'den örnekler ve kenarlara eğim (%) ekler."""
    gpkg = PROC_DIR / f"roads_{area_key}.gpkg"
    graphml = PROC_DIR / f"roads_{area_key}.graphml"

    nodes = gpd.read_file(gpkg, layer="nodes")
    edges = gpd.read_file(gpkg, layer="edges")

    with rasterio.open(dem_path) as src:
        coords = [(pt.x, pt.y) for pt in nodes.geometry]
        vals = [float(v[0]) for v in src.sample(coords)]
        nodata = src.nodata
        vals = [np.nan if (nodata is not None and v == nodata) else v for v in vals]

    nodes["elev_m"] = vals
    elev_map = dict(zip(nodes["osmid"], nodes["elev_m"]))

    z_u = edges["u"].map(elev_map)
    z_v = edges["v"].map(elev_map)
    length = pd.to_numeric(edges["length"], errors="coerce").replace(0, np.nan)

    edges["elev_u_m"] = z_u
    edges["elev_v_m"] = z_v
    edges["grade_signed_pct"] = ((z_v - z_u) / length) * 100.0
    edges["grade_abs_pct"] = edges["grade_signed_pct"].abs()

    # GPKG katmanlarını güncelle
    nodes.to_file(gpkg, layer="nodes", driver="GPKG")
    edges.to_file(gpkg, layer="edges", driver="GPKG")

    # GraphML güncelle
    if graphml.exists():
        G = ox.load_graphml(graphml)
        for n in G.nodes:
            z = elev_map.get(n, np.nan)
            if pd.notna(z):
                G.nodes[n]["elevation"] = float(z)
        for u, v, k, data in G.edges(keys=True, data=True):
            zu, zv = elev_map.get(u, np.nan), elev_map.get(v, np.nan)
            ln = float(data.get("length", 0.0) or 0.0)
            if pd.notna(zu) and pd.notna(zv) and ln > 0:
                g_val = (zv - zu) / ln
                data["grade"] = float(g_val)
                data["grade_abs"] = float(abs(g_val))
        ox.save_graphml(G, filepath=graphml)

    return {
        "study_area": area_key,
        "ort_egim_pct": round(float(edges["grade_abs_pct"].mean()), 2),
        "medyan_egim_pct": round(float(edges["grade_abs_pct"].median()), 2),
        "p95_egim_pct": round(float(edges["grade_abs_pct"].quantile(0.95)), 2),
        "egim_gt_10pct_oran": round(float((edges["grade_abs_pct"] > 10.0).mean() * 100.0), 2),
    }


def fetch_effis_burnt_areas(bbox_geo: tuple[float, float, float, float]) -> tuple[gpd.GeoDataFrame | None, str]:
    """EFFIS WFS servisinden 2025 yanmış alan poligonlarını sorgular."""
    minx, miny, maxx, maxy = bbox_geo
    url = "https://maps.effis.emergency.copernicus.eu/effis"
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": "ms:modis.ba.poly",
        "outputFormat": "application/json",
        "bbox": f"{miny},{minx},{maxy},{maxx},urn:ogc:def:crs:EPSG::4326",
    }
    try:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
        feats = data.get("features", [])
        if not feats:
            return gpd.GeoDataFrame(columns=["firedate", "area_ha", "geometry"], crs=CRS_GEO), "EFFIS yanıt verdi ancak bbox içinde poligon bulunamadı."
        gdf = gpd.GeoDataFrame.from_features(feats, crs=CRS_GEO)
        if "firedate" in gdf.columns:
            gdf_2025 = gdf[gdf["firedate"].astype(str).str.startswith("2025")].copy()
        else:
            gdf_2025 = gdf.copy()
        return gdf_2025, f"EFFIS WFS başarılı: toplam {len(gdf)} kayıt, 2025 yılı {len(gdf_2025)} poligon."
    except Exception as exc:
        return None, f"EFFIS WFS erişim/sorgu hatası: {exc}"


def main() -> None:
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")

    dem_raw = RAW_DIR / "Copernicus_DSM_COG_10_N38_00_E027_00_DEM.tif"
    wc_raw = RAW_DIR / "ESA_WorldCover_10m_2021_v200_N36E027_Map.tif"

    dem_ok = download_file(DEM_URL, dem_raw)
    wc_ok = download_file(WC_URL, wc_raw)

    terrain_summary = []
    lc_rows = []

    for _, row in calisma_gdf.iterrows():
        area_key = row["study_area"]
        buf_proj = row.geometry.buffer(NET_BUF)
        buf_geo = gpd.GeoSeries([buf_proj], crs=CRS_PROJ).to_crs(CRS_GEO).iloc[0]
        area_geo = gpd.GeoSeries([row.geometry], crs=CRS_PROJ).to_crs(CRS_GEO).iloc[0]

        if dem_ok:
            dem_out = PROC_DIR / f"dem_{area_key}.tif"
            dem_arr, dem_tr, dem_meta = clip_and_reproject(
                dem_raw, buf_geo, dem_out, CRS_PROJ, Resampling.bilinear, -9999.0
            )
            slope_deg, slope_pct, aspect = compute_slope_aspect(dem_arr, dem_tr, -9999.0)

            s_meta = dem_meta.copy()
            s_meta.update(dtype="float32", nodata=-9999.0)
            with rasterio.open(PROC_DIR / f"slope_deg_{area_key}.tif", "w", **s_meta) as dst:
                dst.write(slope_deg, 1)
            with rasterio.open(PROC_DIR / f"aspect_deg_{area_key}.tif", "w", **s_meta) as dst:
                dst.write(aspect, 1)

            road_stats = add_road_grades(area_key, dem_out)
            valid_dem = dem_arr[dem_arr != -9999.0]
            valid_slp = slope_deg[slope_deg != -9999.0]
            road_stats["min_rakim_m"] = round(float(valid_dem.min()), 1)
            road_stats["max_rakim_m"] = round(float(valid_dem.max()), 1)
            road_stats["ort_arazi_egim_deg"] = round(float(valid_slp.mean()), 2)
            terrain_summary.append(road_stats)

            # DEM + Eğim haritası
            fig, axes = plt.subplots(1, 2, figsize=(13, 6), dpi=150)
            ext = [
                dem_tr.c,
                dem_tr.c + dem_tr.a * dem_arr.shape[1],
                dem_tr.f + dem_tr.e * dem_arr.shape[0],
                dem_tr.f,
            ]
            im0 = axes[0].imshow(np.where(dem_arr == -9999.0, np.nan, dem_arr), extent=ext, cmap="terrain")
            gpd.GeoSeries([row.geometry], crs=CRS_PROJ).boundary.plot(ax=axes[0], color="black", linewidth=1.2)
            axes[0].set_title(f"{area_key} — Yükselti (m, GLO-30)")
            plt.colorbar(im0, ax=axes[0], shrink=0.75)

            im1 = axes[1].imshow(np.where(slope_deg == -9999.0, np.nan, slope_deg), extent=ext, cmap="magma", vmin=0, vmax=45)
            gpd.GeoSeries([row.geometry], crs=CRS_PROJ).boundary.plot(ax=axes[1], color="cyan", linewidth=1.2)
            axes[1].set_title(f"{area_key} — Eğim (derece)")
            plt.colorbar(im1, ax=axes[1], shrink=0.75)
            plt.tight_layout()
            MAP_DIR.mkdir(parents=True, exist_ok=True)
            fig.savefig(MAP_DIR / f"04_arazi_{area_key}.png", dpi=150)
            plt.close(fig)

        if wc_ok:
            wc_out = PROC_DIR / f"landcover_{area_key}.tif"
            wc_arr, wc_tr, _ = clip_and_reproject(
                wc_raw, area_geo, wc_out, CRS_PROJ, Resampling.nearest, 0
            )
            px_area_ha = abs(wc_tr.a * wc_tr.e) / 10000.0
            vals, cnts = np.unique(wc_arr[wc_arr > 0], return_counts=True)
            tot_ha = float(cnts.sum() * px_area_ha)
            for v, c in zip(vals, cnts):
                ha = float(c * px_area_ha)
                lc_rows.append(
                    {
                        "study_area": area_key,
                        "kod": int(v),
                        "sinif": WC_CLASSES.get(int(v), f"Kod {v}"),
                        "alan_ha": round(ha, 2),
                        "oran_pct": round(ha / tot_ha * 100.0, 2) if tot_ha > 0 else 0.0,
                    }
                )

    TAB_DIR.mkdir(parents=True, exist_ok=True)
    if terrain_summary:
        t_df = pd.DataFrame(terrain_summary)
        t_df.to_csv(TAB_DIR / "arazi_ve_yol_egim_ozet.csv", index=False, encoding="utf-8-sig")
        print("\n=== ARAZİ VE YOL EĞİMİ ÖZETİ ===")
        print(t_df.to_string(index=False))

    if lc_rows:
        lc_df = pd.DataFrame(lc_rows)
        lc_df.to_csv(TAB_DIR / "arazi_ortusu_ozet.csv", index=False, encoding="utf-8-sig")
        print("\n=== ESA WORLDCOVER 10m ARAZİ ÖRTÜSÜ ÖZETİ ===")
        print(lc_df.to_string(index=False))

    # EFFIS 2025 yanmış alan sorgusu (tüm çalışma alanlarının birleşik bbox'ı + 5 km)
    all_bbox_geo = gpd.GeoSeries([calisma_gdf.geometry.buffer(5000.0).union_all()], crs=CRS_PROJ).to_crs(CRS_GEO).total_bounds
    effis_gdf, effis_msg = fetch_effis_burnt_areas(tuple(all_bbox_geo))
    print(f"\n=== EFFIS 2025 YANMIŞ ALAN ===\n{effis_msg}")
    if effis_gdf is not None and not effis_gdf.empty:
        effis_proj = effis_gdf.to_crs(CRS_PROJ)
        effis_out = PROC_DIR / "burnt_area_2025_effis.gpkg"
        effis_proj.to_file(effis_out, layer="effis_2025", driver="GPKG")
        print(f"EFFIS 2025 poligonları kaydedildi: {effis_out}")


if __name__ == "__main__":
    main()
