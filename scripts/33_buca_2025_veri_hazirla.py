"""4.9-5: Buca 2-4 Temmuz 2025 doğrulama veri hazırlığı (EFFIS, Sentinel-2 dNBR, olaylar.csv).
MTT KOŞUSU YOK.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject

ROOT = Path(__file__).resolve().parent.parent
MTT_DIR = ROOT / "data" / "processed" / "mtt"
VAL_DIR = ROOT / "data" / "processed" / "validation_2025"
BURNABLE = {101, 102, 145, 147, 165, 188}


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


def main() -> None:
    VAL_DIR.mkdir(parents=True, exist_ok=True)

    # 1) EFFIS Buca / Gaziemir / Menderes 2-5 Temmuz 2025
    url = "https://api.effis.emergency.copernicus.eu/rest/2/burntareas/current/?country=TR&firedate__gte=2025-07-01&firedate__lte=2025-07-06&limit=100"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    results = data.get("results", data.get("features", []))
    from shapely.geometry import shape
    geoms = [shape(x["shape"]) if "shape" in x else shape(x["geom"]) if "geom" in x else shape(x["geometry"]) for x in results]
    gdf = gpd.GeoDataFrame(results, geometry=geoms, crs="EPSG:4326")
    # Buca / Gaziemir / Sarnıç / Kısıkköy kutusu: 27.10..27.40, 38.25..38.45
    sub = gdf.cx[27.10:27.40, 38.25:38.45].copy()
    sub_p = sub.to_crs("EPSG:5253")
    eff_out = VAL_DIR / "effis_buca_2025.geojson"
    sub_p.to_file(eff_out, driver="GeoJSON")
    print("=== 5a) EFFIS BUCA 2-4 TEMMUZ 2025 ===")
    for r in sub_p.itertuples():
        print(f"  id={r.id}, firedate={r.firedate}, area_ha_prop={r.area_ha}, geom_ha={r.geometry.area/1e4:.2f}")
    print(f"  Toplam EFFIS alanı: {sub_p.geometry.area.sum()/1e4:.2f} ha ({len(sub_p)} poligon)")

    # 2) Sentinel-2 L2A sahneleri (Buca: 2025-07-02 öncesi ve 2025-07-04 sonrası)
    stac_url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
    body = json.dumps({
        "collections": ["sentinel-2-l2a"],
        "bbox": [27.14, 38.30, 27.35, 38.42],
        "datetime": "2025-06-28T00:00:00Z/2025-07-12T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": 10}},
        "limit": 20,
    }).encode("utf-8")
    req = urllib.request.Request(stac_url, data=body, headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        s2_feats = json.loads(r.read().decode("utf-8")).get("features", [])

    print("\n=== 5b) SENTINEL-2 L2A SAHNELERİ (BUCA, BULUT < 10%) ===")
    pre_f = post_f = None
    for f in sorted(s2_feats, key=lambda x: x["properties"]["datetime"]):
        p = f["properties"]
        dt = p["datetime"]
        print(f"  {f['id']} | dt={dt} | cloud={p['eo:cloud_cover']:.4f}% | tile={p.get('s2:mgrs_tile')}")
        if dt < "2025-07-03T00:00:00Z":
            pre_f = f
        elif dt > "2025-07-04T23:59:59Z" and post_f is None:
            post_f = f

    assert pre_f is not None and post_f is not None
    print(f"  Seçilen PRE:  {pre_f['id']} ({pre_f['properties']['datetime']})")
    print(f"  Seçilen POST: {post_f['id']} ({post_f['properties']['datetime']})")

    with rasterio.open(MTT_DIR / "fuel_dusuk_20m_buca_v2.tif") as ds:
        fuel_arr = ds.read(1)
        tr, crs, shape = ds.transform, ds.crs, ds.shape
    burn_mask = np.isin(fuel_arr, list(BURNABLE))

    token = _get_pc_sas_token()
    b08_pre = _read_band_to_grid(pre_f["assets"]["B08"]["href"], token, shape, tr, crs)
    b12_pre = _read_band_to_grid(pre_f["assets"]["B12"]["href"], token, shape, tr, crs)
    b08_post = _read_band_to_grid(post_f["assets"]["B08"]["href"], token, shape, tr, crs)
    b12_post = _read_band_to_grid(post_f["assets"]["B12"]["href"], token, shape, tr, crs)

    nbr_pre = (b08_pre - b12_pre) / np.where((b08_pre + b12_pre) == 0, np.nan, b08_pre + b12_pre)
    nbr_post = (b08_post - b12_post) / np.where((b08_post + b12_post) == 0, np.nan, b08_post + b12_post)
    dnbr = np.where(burn_mask, nbr_pre - nbr_post, np.nan)

    out_tif = VAL_DIR / "dnbr_buca_2025_20m.tif"
    with rasterio.open(
        out_tif, "w", driver="GTiff", height=shape[0], width=shape[1], count=1,
        dtype="float32", crs=crs, transform=tr, nodata=-9999.0, compress="lzw",
    ) as dst:
        dst.write(np.where(np.isfinite(dnbr), dnbr, -9999.0).astype(np.float32), 1)

    px_ha = 0.04
    eff_mask = ~geometry_mask(list(sub_p.geometry), out_shape=shape, transform=tr, invert=False, all_touched=True)
    eff_burn = eff_mask & burn_mask
    print(f"  Buca 20m ızgara içi EFFIS yanabilir: {int(eff_burn.sum())*px_ha:.2f} ha")
    for thr in [0.10, 0.27]:
        md = burn_mask & (dnbr >= thr)
        inter = int(np.sum(md & eff_burn))
        union = int(np.sum(md | eff_burn))
        print(f"  dNBR >= {thr:.2f}: ızgara_içi={int(md.sum())*px_ha:.2f} ha | EFFIS IoU={inter/union if union else 0:.3f}")


if __name__ == "__main__":
    main()
