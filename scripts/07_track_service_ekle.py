"""Aşama 3 Eksik Kapatma (Adım 1): Önbellekli, 2x2 km karolu Overpass highway=track|service çekimi."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import yaml
from shapely.geometry import LineString, box

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRS_PROJ = CFG["crs_projected"]
CRS_GEO = CFG["crs_geographic"]
NET_BUF = float(CFG["wui"]["network_buffer_m"])
RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = RAW_DIR / "tiles_cache"
TAB_DIR = ROOT / "outputs" / "tables"

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]


def fetch_tile(bbox_geo: tuple[float, float, float, float], ep_idx: int) -> tuple[list[dict], str]:
    minx, miny, maxx, maxy = bbox_geo
    query = (
        f'[out:json][timeout:45];'
        f'way["highway"~"^(track|service)$"]({miny},{minx},{maxy},{maxx});'
        f'(._;>;);out body;'
    )
    last_err = ""
    for attempt in range(3):
        ep = ENDPOINTS[(ep_idx + attempt) % len(ENDPOINTS)]
        try:
            r = requests.post(ep, data={"data": query}, timeout=(10, 45))
            r.raise_for_status()
            data = r.json()
            return data.get("elements", []), ep
        except Exception as exc:
            last_err = f"{ep}: {type(exc).__name__} ({exc})"
            if attempt < 2:
                time.sleep(5)
    raise RuntimeError(last_err)


def elements_to_gdf(elements: list[dict], crs_geo: str) -> gpd.GeoDataFrame:
    nodes = {el["id"]: (el["lon"], el["lat"]) for el in elements if el["type"] == "node"}
    rows = []
    for el in elements:
        if el["type"] != "way":
            continue
        coords = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
        if len(coords) < 2:
            continue
        tags = el.get("tags", {})
        rows.append({
            "osmid": el["id"],
            "highway": tags.get("highway", ""),
            "name": tags.get("name", ""),
            "geometry": LineString(coords),
        })
    if not rows:
        return gpd.GeoDataFrame(columns=["osmid", "highway", "name", "geometry"], crs=crs_geo)
    return gpd.GeoDataFrame(rows, crs=crs_geo).drop_duplicates(subset=["osmid"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--area", default="bornova_yakakoy", choices=["bornova_yakakoy", "buca"])
    parser.add_argument("--max-tiles", type=int, default=0, help="0 = tüm karolar")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    study_gpkg = ROOT / "data" / "processed" / "study_areas.gpkg"
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")
    row = calisma_gdf[calisma_gdf["study_area"] == args.area].iloc[0]

    buf_proj = row.geometry.buffer(NET_BUF)
    xmin, ymin, xmax, ymax = buf_proj.bounds
    step = 2000.0
    xs = np.arange(xmin, xmax + step, step)
    ys = np.arange(ymin, ymax + step, step)
    tiles_proj = [box(x, y, x + step, y + step) for x in xs[:-1] for y in ys[:-1]]
    tiles_proj = [t for t in tiles_proj if t.intersects(buf_proj)]
    tiles_geo = gpd.GeoSeries(tiles_proj, crs=CRS_PROJ).to_crs(CRS_GEO)

    total_n = len(tiles_geo)
    run_n = min(total_n, args.max_tiles) if args.max_tiles > 0 else total_n
    print(f"[{args.area}] Toplam {total_n} karo; çalıştırılacak: {run_n}", flush=True)

    all_elems = []
    failed_rows = []
    for i in range(run_n):
        tg = tiles_geo.iloc[i]
        cache_file = CACHE_DIR / f"{args.area}_{i:03d}.json"
        if cache_file.exists():
            elems = json.loads(cache_file.read_text(encoding="utf-8"))
            all_elems.extend(elems)
            print(f"karo {i+1}/{run_n} önbellekten | {len(elems)} eleman | cache", flush=True)
            continue

        try:
            elems, ep = fetch_tile(tg.bounds, i)
            cache_file.write_text(json.dumps(elems), encoding="utf-8")
            all_elems.extend(elems)
            print(f"karo {i+1}/{run_n} tamam | {len(elems)} eleman | {ep}", flush=True)
        except Exception as exc:
            failed_rows.append({"alan": args.area, "karo_indeksi": i, "bounds": str(tg.bounds), "hata": str(exc)})
            print(f"karo {i+1}/{run_n} BAŞARISIZ | {exc}", flush=True)

    if failed_rows:
        f_df = pd.DataFrame(failed_rows)
        f_df.to_csv(TAB_DIR / "track_service_basarisiz_karolar.csv", index=False, encoding="utf-8-sig")

    gdf_geo = elements_to_gdf(all_elems, CRS_GEO)
    gdf_proj = gdf_geo.to_crs(CRS_PROJ) if not gdf_geo.empty else gdf_geo
    out_gpkg = RAW_DIR / f"track_service_{args.area}.gpkg"
    if out_gpkg.exists():
        out_gpkg.unlink()
    gdf_proj.to_file(out_gpkg, layer="track_service", driver="GPKG")
    print(f"[{args.area}] Özet: {len(gdf_proj)} tekil yol parçası | Başarısız: {len(failed_rows)}/{run_n}", flush=True)


if __name__ == "__main__":
    main()
