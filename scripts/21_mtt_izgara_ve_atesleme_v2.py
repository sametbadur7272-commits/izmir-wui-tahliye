"""4.5b: Poligon kırpmasız _v2 ortak 20 m MTT ızgaraları, mahalle bazlı S5/S1 ateşleme noktaları,
çakışmasız harita (PNG) ve güncellenmiş koşu matrisi.

MTT / yangın yayılımı KOŞMAZ. Eski dosyaları silmez, tüm çıktıları _v2 sonekiyle yazar.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import osmnx as ox
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import calculate_default_transform, reproject
from scipy.ndimage import distance_transform_edt
from shapely.geometry import Point, box
from shapely.ops import nearest_points, unary_union
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRS_PROJ = CFG["crs_projected"]
CRS_GEO = CFG["crs_geographic"]
DEFAULT_SPEED = CFG["roads"]["default_speed_kmh"]

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MTT_DIR = PROC_DIR / "mtt"

OUT_IGN_CSV = ROOT / "outputs" / "tables" / "atesleme_noktalari_v2.csv"
OUT_MAT_CSV = ROOT / "outputs" / "tables" / "mtt_kosu_matrisi_v2.csv"
OUT_SENS_CSV = ROOT / "outputs" / "tables" / "mtt_duyarlilik_matrisi_v2.csv"
OUT_FIG = ROOT / "outputs" / "figures" / "atesleme_noktalari_v2.png"

RES_M = 20.0
BUFFER_M = 1500.0
SEED = 42

ARTERIAL_HW = {
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
}
E3_SINKS = {2212699365, 2566123111, 33083153, 130237642, 130237709, 130237710, 282969187, 358703831}

CODE_NAME = {
    0: "NoData",
    91: "NB1",
    98: "NB8",
    99: "NB9",
    101: "GR1",
    102: "GR2",
    145: "SH5",
    147: "SH7",
    165: "TU5",
    188: "TL8",
}
BURNABLE_CODES = {101, 102, 145, 147, 165, 188}
FOREST_DUSUK = 188  # TL8
FOREST_YUKSEK = 165  # TU5

MAHALLE_PREFIX = {
    "Yakaköy": "YK",
    "Zafer": "ZF",
    "Yıldızlar": "YL",
    "Kaynaklar": "KY",
}
MAHALLE_COLOR = {
    "Yakaköy": "#d95f02",
    "Zafer": "#e41a1c",
    "Yıldızlar": "#984ea3",
    "Kaynaklar": "#0072b2",
}

ERA5_CELLS = {
    "Yakakoy": {
        "lat": 38.5, "lon": 27.3,
        "ws_p95": {"Gunduz": 16.73, "Gece": 11.56},
        "nem_tipik": {"Gunduz": (5.27, 8.58, 11.56), "Gece": (9.07, 7.48, 11.44)},
        "nem_kuru": {"Gunduz": (4.05, 6.82, 9.41), "Gece": (7.13, 6.14, 9.38)},
    },
    "Kaynaklar": {
        "lat": 38.4, "lon": 27.3,
        "ws_p95": {"Gunduz": 17.03, "Gece": 12.20},
        "nem_tipik": {"Gunduz": (5.09, 8.44, 11.44), "Gece": (8.87, 7.32, 11.30)},
        "nem_kuru": {"Gunduz": (3.90, 6.71, 9.28), "Gece": (6.90, 6.02, 9.27)},
    },
    "Zafer_Yildizlar": {
        "lat": 38.3, "lon": 27.2,
        "ws_p95": {"Gunduz": 17.29, "Gece": 13.27},
        "nem_tipik": {"Gunduz": (4.93, 8.48, 11.66), "Gece": (8.68, 7.26, 11.45)},
        "nem_kuru": {"Gunduz": (3.78, 6.68, 9.41), "Gece": (6.81, 5.91, 9.36)},
    },
}
LTBJ_P95 = {"Gunduz": 37.04, "Gece": 35.19}

# 4.4b 500x500 (250k piksel) 32-komşuluk ölçümü: 4.123 sn, 257.2 MB
REF_PIX = 250_000.0
REF_TIME_32 = 4.123
REF_MEM_32_MB = 257.2


def _clean_hw(val) -> str:
    if isinstance(val, list):
        return str(val[0]) if val else ""
    return str(val or "").split(";")[0].strip()


def compute_slope_aspect(dem: np.ndarray, transform: rasterio.Affine, nodata: float) -> tuple[np.ndarray, np.ndarray]:
    """04_arazi_yakit.py ile birebir aynı eğim (derece) ve bakı (0-360°) hesabı."""
    dx = abs(transform.a)
    dy = abs(transform.e)
    arr = dem.astype(np.float32)
    valid = (arr != nodata) & np.isfinite(arr)
    arr_filled = np.where(valid, arr, np.nan)

    dz_dy, dz_dx = np.gradient(arr_filled, dy, dx)
    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    slope_deg = np.degrees(slope_rad)
    aspect = (np.degrees(np.arctan2(-dz_dx, dz_dy)) + 360.0) % 360.0

    slope_deg = np.where(np.isfinite(slope_deg), slope_deg, nodata).astype(np.float32)
    aspect = np.where(np.isfinite(aspect), aspect, nodata).astype(np.float32)
    return slope_deg, aspect


def build_cores_and_egress(area_key: str) -> tuple[dict[str, object], object, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Mahalle bazlı yerleşik çekirdekleri ve tüm çıkış tanımlarının en kısa yol rotalarını çıkarır."""
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    cal_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")
    wui_gdf = gpd.read_file(study_gpkg, layer="wui_aday_bandi")
    mah_gdf = gpd.read_file(study_gpkg, layer="mahalleler")
    mah_sub = mah_gdf[mah_gdf["study_area"] == area_key].copy()

    bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
    konut = bld[bld["eligible_pop"]].copy()

    # 50 m tampon + >=20 konut kümesi (05c_cordon_e3_cekirdek.py ile birebir)
    buf_union = konut.geometry.buffer(50.0).union_all()
    parts = gpd.GeoDataFrame(
        geometry=list(buf_union.geoms) if buf_union.geom_type == "MultiPolygon" else [buf_union],
        crs=CRS_PROJ,
    )
    parts["cid"] = range(len(parts))
    joined = gpd.sjoin(konut[["neighborhood", "geometry"]], parts, how="left", predicate="intersects")
    valid_cids = set(joined.groupby("cid").size()[lambda s: s >= 20].index)

    cores_by_mah: dict[str, object] = {}
    for nb in CFG["study_areas"][area_key]["neighborhoods"]:
        cids_nb = set(joined[joined["neighborhood"] == nb]["cid"]) & valid_cids
        cores_by_mah[nb] = unary_union(parts[parts["cid"].isin(cids_nb)].geometry)
    core_all = unary_union(list(cores_by_mah.values()))

    # Çıkış rotaları (06c_topolojik_kirilganlik.py mantığıyla tüm sink setlerine en kısa yollar)
    G = ox.load_graphml(PROC_DIR / f"roads_{area_key}.graphml")
    for _, _, _, data in G.edges(keys=True, data=True):
        hw = _clean_hw(data.get("highway", "unclassified"))
        sp = data.get("maxspeed")
        try:
            sp_val = float(str(sp).split()[0]) if sp else None
        except ValueError:
            sp_val = None
        if sp_val is None or sp_val <= 0:
            sp_val = float(DEFAULT_SPEED.get(hw, 30.0))
        data["travel_time_s"] = float(data.get("length", 0.0)) / (sp_val / 3.6)

    nodes_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="nodes")
    edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="edges")
    cal_poly = cal_gdf[cal_gdf["study_area"] == area_key].geometry.iloc[0]
    wui_500 = wui_gdf[wui_gdf["study_area"] == area_key].geometry.iloc[0].buffer(500.0)
    outside_nodes = set(nodes_gdf[~nodes_gdf.within(wui_500)]["osmid"])
    cross_edges = edges_gdf[edges_gdf.intersects(wui_500.boundary)]
    e2b = (set(cross_edges["u"]).union(set(cross_edges["v"]))) & outside_nodes

    sink_sets = [e2b]
    if area_key == "buca":
        b_edges = edges_gdf[edges_gdf.intersects(cal_poly.boundary) & edges_gdf["highway"].apply(lambda x: _clean_hw(x) in ARTERIAL_HW)]
        e1 = set(b_edges["u"]).union(set(b_edges["v"]))
        c_art = cross_edges[cross_edges["highway"].apply(lambda x: _clean_hw(x) in ARTERIAL_HW)]
        e2a = (set(c_art["u"]).union(set(c_art["v"]))) & outside_nodes
        sink_sets.extend([e1, e2a, E3_SINKS])

    pts = konut.geometry.representative_point()
    snap_nodes = set(ox.distance.nearest_nodes(G, pts.x.values, pts.y.values))
    G_rev = G.reverse(copy=False)
    used_uv: set[tuple[int, int]] = set()
    for snodes in sink_sets:
        _, paths = nx.multi_source_dijkstra(G_rev, snodes, weight="travel_time_s")
        for sn in snap_nodes:
            if sn in paths:
                p = paths[sn]
                for a, b in zip(p[:-1], p[1:]):
                    used_uv.add((int(b), int(a)))

    egress_mask = edges_gdf.apply(lambda r: (int(r["u"]), int(r["v"])) in used_uv, axis=1)
    egress_gdf = edges_gdf[egress_mask].copy()
    return cores_by_mah, core_all, egress_gdf, mah_sub


def check_raw_coverage(bounds_proj: tuple[float, float, float, float], pad_m: float = 300.0) -> None:
    """Ham WorldCover ve Copernicus DEM'in hedef zarfı tam kapsadığını doğrular; eksikse DURUR."""
    minx, miny, maxx, maxy = bounds_proj
    test_box = gpd.GeoSeries([box(minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m)], crs=CRS_PROJ).to_crs(CRS_GEO)
    g_minx, g_miny, g_maxx, g_maxy = test_box.total_bounds

    for fn in ("ESA_WorldCover_10m_2021_v200_N36E027_Map.tif", "Copernicus_DSM_COG_10_N38_00_E027_00_DEM.tif"):
        with rasterio.open(RAW_DIR / fn) as ds:
            b = ds.bounds
            miss_w = max(0.0, b.left - g_minx) * 87.0
            miss_e = max(0.0, g_maxx - b.right) * 87.0
            miss_s = max(0.0, b.bottom - g_miny) * 111.0
            miss_n = max(0.0, g_maxy - b.top) * 111.0
            if max(miss_w, miss_e, miss_s, miss_n) > 0.0:
                raise RuntimeError(
                    f"DUR: {fn} alanı kapsamıyor! Eksik (km): B={miss_w:.2f}, D={miss_e:.2f}, G={miss_s:.2f}, K={miss_n:.2f}"
                )


def generate_v2_rasters(area_key: str, bounds: tuple[float, float, float, float]) -> dict[str, Path]:
    """Ham WorldCover ve DEM'den poligon kırpmasız 20 m yakıt, eğim ve bakı _v2 rasterlarını üretir."""
    check_raw_coverage(bounds, pad_m=300.0)
    minx, miny, maxx, maxy = bounds
    width = int(round((maxx - minx) / RES_M))
    height = int(round((maxy - miny) / RES_M))
    dst_tr = from_bounds(minx, miny, maxx, maxy, width, height)

    wc_raw = RAW_DIR / "ESA_WorldCover_10m_2021_v200_N36E027_Map.tif"
    dem_raw = RAW_DIR / "Copernicus_DSM_COG_10_N38_00_E027_00_DEM.tif"

    # 1) WorldCover -> 20 m en yakın komşu (poligon maskesi YOK)
    wc_20 = np.zeros((height, width), dtype=np.uint8)
    with rasterio.open(wc_raw) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=wc_20,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=0,
            dst_transform=dst_tr,
            dst_crs=CRS_PROJ,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )

    base_map = {int(k): int(v) for k, v in CFG["fire_hazard"]["fuel_map_base"].items()}
    # Eğer sulak alan (90) varsa su/yanmaz (98) veya otlak? Önce kontrol et:
    unmapped = set(np.unique(wc_20)) - set(base_map.keys()) - {40, 0}
    if unmapped:
        print(f"  [{area_key}] Bilgi: base_map dışı WC kodları: {unmapped}")

    fmap_dusuk = {**base_map, 40: 101, 10: 188, 20: 145, 90: 98}
    fmap_yuksek = {**base_map, 40: 102, 10: 165, 20: 147, 90: 98}

    fuel_d = np.zeros((height, width), dtype=np.uint8)
    fuel_y = np.zeros((height, width), dtype=np.uint8)
    for k, v in fmap_dusuk.items():
        fuel_d[wc_20 == k] = v
    for k, v in fmap_yuksek.items():
        fuel_y[wc_20 == k] = v

    # 2) Copernicus DEM -> yerel ~27 m EPSG:5253 (kenar türevi için +300 m pay) -> eğim/bakı -> 20 m
    pad_box_geo = gpd.GeoSeries([box(minx - 300.0, miny - 300.0, maxx + 300.0, maxy + 300.0)], crs=CRS_PROJ).to_crs(CRS_GEO).total_bounds
    with rasterio.open(dem_raw) as src:
        win = rasterio.windows.from_bounds(*pad_box_geo, transform=src.transform)
        win = win.round_offsets().round_lengths()
        dem_sub = src.read(1, window=win)
        sub_tr = src.window_transform(win)
        sub_bounds = rasterio.transform.array_bounds(dem_sub.shape[0], dem_sub.shape[1], sub_tr)
        nat_tr, nat_w, nat_h = calculate_default_transform(
            src.crs, CRS_PROJ, dem_sub.shape[1], dem_sub.shape[0], *sub_bounds
        )
        dem_proj = np.full((nat_h, nat_w), -9999.0, dtype=np.float32)
        reproject(
            source=dem_sub,
            destination=dem_proj,
            src_transform=sub_tr,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=nat_tr,
            dst_crs=CRS_PROJ,
            dst_nodata=-9999.0,
            resampling=Resampling.bilinear,
        )

    slp_nat, asp_nat = compute_slope_aspect(dem_proj, nat_tr, -9999.0)
    slp_20 = np.full((height, width), -9999.0, dtype=np.float32)
    asp_20 = np.full((height, width), -9999.0, dtype=np.float32)
    reproject(
        source=slp_nat, destination=slp_20,
        src_transform=nat_tr, src_crs=CRS_PROJ, src_nodata=-9999.0,
        dst_transform=dst_tr, dst_crs=CRS_PROJ, dst_nodata=-9999.0,
        resampling=Resampling.bilinear,
    )
    reproject(
        source=asp_nat, destination=asp_20,
        src_transform=nat_tr, src_crs=CRS_PROJ, src_nodata=-9999.0,
        dst_transform=dst_tr, dst_crs=CRS_PROJ, dst_nodata=-9999.0,
        resampling=Resampling.nearest,
    )

    MTT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "fuel_dusuk": MTT_DIR / f"fuel_dusuk_20m_{area_key}_v2.tif",
        "fuel_yuksek": MTT_DIR / f"fuel_yuksek_20m_{area_key}_v2.tif",
        "slope": MTT_DIR / f"slope_deg_20m_{area_key}_v2.tif",
        "aspect": MTT_DIR / f"aspect_deg_20m_{area_key}_v2.tif",
    }

    u8_meta = {
        "driver": "GTiff", "height": height, "width": width, "count": 1,
        "dtype": "uint8", "crs": CRS_PROJ, "transform": dst_tr, "nodata": 0, "compress": "lzw",
    }
    f32_meta = {
        "driver": "GTiff", "height": height, "width": width, "count": 1,
        "dtype": "float32", "crs": CRS_PROJ, "transform": dst_tr, "nodata": -9999.0, "compress": "lzw",
    }
    with rasterio.open(paths["fuel_dusuk"], "w", **u8_meta) as d:
        d.write(fuel_d, 1)
    with rasterio.open(paths["fuel_yuksek"], "w", **u8_meta) as d:
        d.write(fuel_y, 1)
    with rasterio.open(paths["slope"], "w", **f32_meta) as d:
        d.write(slp_20, 1)
    with rasterio.open(paths["aspect"], "w", **f32_meta) as d:
        d.write(asp_20, 1)

    # Eski poligon içi piksellerle uyum testi (eski fuel_dusuk_gr1_tl8_sh5_{area}.tif ve slope_deg_{area}.tif)
    old_f_path = PROC_DIR / f"fuel_dusuk_gr1_tl8_sh5_{area_key}.tif"
    old_s_path = PROC_DIR / f"slope_deg_{area_key}.tif"
    old_f_20 = np.zeros((height, width), dtype=np.uint8)
    with rasterio.open(old_f_path) as src:
        reproject(
            source=rasterio.band(src, 1), destination=old_f_20,
            src_transform=src.transform, src_crs=src.crs, src_nodata=0,
            dst_transform=dst_tr, dst_crs=CRS_PROJ, dst_nodata=0,
            resampling=Resampling.nearest,
        )
    in_poly = old_f_20 > 0
    agree_pct = float(np.mean(fuel_d[in_poly] == old_f_20[in_poly]) * 100.0)

    old_s_20 = np.full((height, width), -9999.0, dtype=np.float32)
    with rasterio.open(old_s_path) as src:
        reproject(
            source=rasterio.band(src, 1), destination=old_s_20,
            src_transform=src.transform, src_crs=src.crs, src_nodata=-9999.0,
            dst_transform=dst_tr, dst_crs=CRS_PROJ, dst_nodata=-9999.0,
            resampling=Resampling.bilinear,
        )
    s_valid = (old_s_20 != -9999.0) & (slp_20 != -9999.0)
    slp_mae = float(np.mean(np.abs(slp_20[s_valid] - old_s_20[s_valid])))

    nd_f = int(np.count_nonzero(fuel_d == 0))
    nd_s = int(np.count_nonzero(slp_20 == -9999.0))
    nd_a = int(np.count_nonzero(asp_20 == -9999.0))
    print(
        f"[{area_key}] _v2 ızgara OK: shape=({height}, {width}), n_pix={height*width:,} | "
        f"NoData(fuel={nd_f}, slope={nd_s}, aspect={nd_a}) | "
        f"Eski poligon içi yakıt uyumu=%{agree_pct:.2f}, eğim MAE={slp_mae:.4f}°"
    )
    return paths


def assign_era5_cell(area_key: str, lat: float, lon: float) -> str:
    if area_key == "bornova_yakakoy":
        return "Yakakoy"
    d_k = math.hypot((lat - 38.4) * 111.0, (lon - 27.3) * 87.0)
    d_z = math.hypot((lat - 38.3) * 111.0, (lon - 27.2) * 87.0)
    return "Kaynaklar" if d_k <= d_z else "Zafer_Yildizlar"


def _in_north_sector(az_deg: float) -> bool:
    return az_deg >= 315.0 or az_deg <= 45.0


def select_ignitions_for_area(
    area_key: str,
    paths: dict[str, Path],
    cores_by_mah: dict[str, object],
    core_all: object,
    rng: np.random.Generator,
    to_wgs84: Transformer,
) -> tuple[list[dict], np.ndarray, tuple[float, float, float, float]]:
    with rasterio.open(paths["fuel_dusuk"]) as d_fd, \
         rasterio.open(paths["fuel_yuksek"]) as d_fy, \
         rasterio.open(paths["slope"]) as d_sl:
        arr_fd = d_fd.read(1)
        arr_fy = d_fy.read(1)
        arr_sl = d_sl.read(1)
        tr = d_fd.transform
        bounds = tuple(d_fd.bounds)

    minx, miny, maxx, maxy = bounds
    rows, cols = arr_fd.shape
    valid_dem = (arr_sl != -9999.0) & np.isfinite(arr_sl)
    burn_both = np.isin(arr_fd, list(BURNABLE_CODES)) & np.isin(arr_fy, list(BURNABLE_CODES)) & valid_dem
    forest_both = (arr_fd == FOREST_DUSUK) & (arr_fy == FOREST_YUKSEK) & valid_dem
    dist_forest_m = distance_transform_edt(~forest_both) * RES_M

    def rc_to_xy(r: int, c: int) -> tuple[float, float]:
        return float(tr.c + (c + 0.5) * tr.a), float(tr.f + (r + 0.5) * tr.e)

    ign_rows: list[dict] = []

    for mah_name, core_poly in cores_by_mah.items():
        pref = MAHALLE_PREFIX[mah_name]
        other_cores = unary_union([g for m, g in cores_by_mah.items() if m != mah_name]) if len(cores_by_mah) > 1 else None
        cx, cy = core_poly.centroid.x, core_poly.centroid.y

        # --- S5: O mahallenin çekirdek çeperi (0 < d_core <= 60 m), orman komşusu (<= 28.5 m), >= 300 m ---
        c_minx, c_miny, c_maxx, c_maxy = core_poly.bounds
        c0 = max(0, int((c_minx - 100.0 - tr.c) / tr.a))
        c1 = min(cols, int((c_maxx + 100.0 - tr.c) / tr.a) + 1)
        r0 = max(0, int((c_maxy + 100.0 - tr.f) / tr.e))
        r1 = min(rows, int((c_miny - 100.0 - tr.f) / tr.e) + 1)

        s5_cands = []
        sub_mask = burn_both[r0:r1, c0:c1] & (dist_forest_m[r0:r1, c0:c1] <= 29.0)
        sr_arr, sc_arr = np.where(sub_mask)
        for sr, sc in zip(sr_arr, sc_arr):
            r, c = int(r0 + sr), int(c0 + sc)
            x, y = rc_to_xy(r, c)
            pt = Point(x, y)
            if core_all.contains(pt):
                continue
            d_core = float(core_poly.distance(pt))
            if not (5.0 <= d_core <= 60.0):
                continue
            if other_cores is not None and float(other_cores.distance(pt)) < d_core:
                continue
            d_brd = min(x - minx, maxx - x, y - miny, maxy - y)
            s5_cands.append((d_brd >= 500.0, float(dist_forest_m[r, c]), d_core, r, c, x, y, d_brd))

        # Seed=42 ile karıştır, kenar>=500m ve orman komşuluğunu koruyarak >=300m aralıklı 3 nokta seç
        rng.shuffle(s5_cands)
        s5_cands.sort(key=lambda t: (not t[0], round(t[1], 1)))

        s5_sel = []
        for cand in s5_cands:
            _, df_m, dc_m, r, c, x, y, d_brd = cand
            if all(math.hypot(x - ox, y - oy) >= 300.0 for _, _, _, _, _, ox, oy, _ in s5_sel):
                s5_sel.append(cand)
                if len(s5_sel) == 3:
                    break

        if len(s5_sel) < 3:
            print(f"UYARI [{mah_name} S5]: Koşulu sağlayan {len(s5_sel)}/3 nokta bulundu (gevşetilmedi)!")

        for k, (_, df_m, dc_m, r, c, x, y, d_brd) in enumerate(s5_sel, start=1):
            lon, lat = to_wgs84.transform(x, y)
            az_cent = math.degrees(math.atan2(x - cx, y - cy)) % 360.0
            ign_rows.append({
                "area": area_key, "mahalle": mah_name, "scenario": "S5",
                "point_id": f"{pref}_S5_{k}",
                "row": r, "col": c, "x_5253": round(x, 1), "y_5253": round(y, 1),
                "lon": round(lon, 6), "lat": round(lat, 6),
                "fuel_dusuk": CODE_NAME[int(arr_fd[r, c])],
                "fuel_yuksek": CODE_NAME[int(arr_fy[r, c])],
                "dist_core_m": round(dc_m, 1),
                "dist_forest_m": round(df_m, 1),
                "az_from_core_deg": round(az_cent, 1),
                "dist_border_m": round(d_brd, 1),
                "border_ge500m": d_brd >= 500.0,
                "era5_cell": assign_era5_cell(area_key, lat, lon),
            })

        # --- S1: O çekirdeğin kuzey sektörü 315-45°, 300-1500 m, orman, >= 300 m ---
        sc0 = max(0, int((c_minx - 1600.0 - tr.c) / tr.a))
        sc1 = min(cols, int((c_maxx + 1600.0 - tr.c) / tr.a) + 1)
        sr0 = max(0, int((c_maxy + 1600.0 - tr.f) / tr.e))
        sr1 = min(rows, int((c_miny - 200.0 - tr.f) / tr.e) + 1)

        s1_cands = []
        fr_arr, fc_arr = np.where(forest_both[sr0:sr1, sc0:sc1])
        for sr, sc in zip(fr_arr, fc_arr):
            r, c = int(sr0 + sr), int(sc0 + sc)
            x, y = rc_to_xy(r, c)
            pt = Point(x, y)
            if core_all.distance(pt) < 60.0:
                continue
            dc_m = float(core_poly.distance(pt))
            if not (300.0 <= dc_m <= 1500.0):
                continue
            # Çekirdek merkezinden azimut (315-45°) VE çekirdek en yakın noktasından azimut kontrolü
            az_cent = math.degrees(math.atan2(x - cx, y - cy)) % 360.0
            if not _in_north_sector(az_cent):
                continue
            q_pt = nearest_points(core_poly, pt)[0]
            az_near = math.degrees(math.atan2(x - q_pt.x, y - q_pt.y)) % 360.0
            if not _in_north_sector(az_near):
                continue
            d_brd = min(x - minx, maxx - x, y - miny, maxy - y)
            s1_cands.append((d_brd >= 500.0, dc_m, az_cent, r, c, x, y, d_brd))

        rng.shuffle(s1_cands)
        # Önce kenar >= 500 m olan adayları öne al (seed=42 rastgele sırasını koruyarak)
        s1_cands.sort(key=lambda t: (not t[0],))

        s1_sel = []
        for cand in s1_cands:
            _, dc_m, az_cent, r, c, x, y, d_brd = cand
            if all(math.hypot(x - ox, y - oy) >= 300.0 for _, _, _, _, _, ox, oy, _ in s1_sel):
                s1_sel.append(cand)
                if len(s1_sel) == 3:
                    break

        if len(s1_sel) < 3:
            print(f"UYARI [{mah_name} S1]: Koşulu sağlayan {len(s1_sel)}/3 nokta bulundu (gevşetilmedi)! Aday={len(s1_cands)}")

        for k, (_, dc_m, az_cent, r, c, x, y, d_brd) in enumerate(s1_sel, start=1):
            lon, lat = to_wgs84.transform(x, y)
            ign_rows.append({
                "area": area_key, "mahalle": mah_name, "scenario": "S1",
                "point_id": f"{pref}_S1_{k}",
                "row": r, "col": c, "x_5253": round(x, 1), "y_5253": round(y, 1),
                "lon": round(lon, 6), "lat": round(lat, 6),
                "fuel_dusuk": CODE_NAME[int(arr_fd[r, c])],
                "fuel_yuksek": CODE_NAME[int(arr_fy[r, c])],
                "dist_core_m": round(dc_m, 1),
                "dist_forest_m": 0.0,
                "az_from_core_deg": round(az_cent, 1),
                "dist_border_m": round(d_brd, 1),
                "border_ge500m": d_brd >= 500.0,
                "era5_cell": assign_era5_cell(area_key, lat, lon),
            })

    return ign_rows, arr_fd, bounds


def place_non_overlapping_labels(ax, points: list[dict], bounds: tuple[float, float, float, float]) -> int:
    """Etiket kutularının birbirine ve noktalara binmemesi için radyal aday seçimi yapar."""
    minx, miny, maxx, maxy = bounds
    span_x = maxx - minx
    span_y = maxy - miny
    box_w = 0.088 * span_x
    box_h = 0.036 * span_y
    pt_r = 0.015 * span_x

    # Radyal uzaklık ve açılar (veri koordinatında)
    candidates_rel = []
    for radius_frac in (0.038, 0.062, 0.088, 0.115):
        for ang_deg in (30, 60, 120, 150, 210, 240, 300, 330, 0, 90, 180, 270):
            ang = math.radians(ang_deg)
            candidates_rel.append((radius_frac * span_x * math.cos(ang), radius_frac * span_y * math.sin(ang)))

    placed_boxes: list[tuple[float, float, float, float]] = []
    pt_coords = [(p["x_5253"], p["y_5253"]) for p in points]
    overlaps = 0

    for p in points:
        px, py = p["x_5253"], p["y_5253"]
        best_pos = None
        best_pen = 1e18

        for dx, dy in candidates_rel:
            lx, ly = px + dx, py + dy
            b_minx, b_maxx = lx - 0.5 * box_w, lx + 0.5 * box_w
            b_miny, b_maxy = ly - 0.5 * box_h, ly + 0.5 * box_h

            pen = 0.0
            # Kenar taşma cezası
            if b_minx < minx + 0.01 * span_x or b_maxx > maxx - 0.01 * span_x:
                pen += 500.0
            if b_miny < miny + 0.01 * span_y or b_maxy > maxy - 0.01 * span_y:
                pen += 500.0

            # Diğer noktalarla çakışma cezası
            for ox, oy in pt_coords:
                if (b_minx - pt_r <= ox <= b_maxx + pt_r) and (b_miny - pt_r <= oy <= b_maxy + pt_r):
                    pen += 200.0

            # Yerleşmiş etiket kutularıyla kesişim cezası
            for ob_minx, ob_miny, ob_maxx, ob_maxy in placed_boxes:
                ix = min(b_maxx, ob_maxx) - max(b_minx, ob_minx)
                iy = min(b_maxy, ob_maxy) - max(b_miny, ob_miny)
                if ix > 0 and iy > 0:
                    pen += 1000.0 + 1e4 * (ix * iy) / (box_w * box_h)

            pen += 0.1 * math.hypot(dx / span_x, dy / span_y)
            if pen < best_pen:
                best_pen = pen
                best_pos = (lx, ly, b_minx, b_miny, b_maxx, b_maxy)
                if pen < 1.0:
                    break

        lx, ly, b_minx, b_miny, b_maxx, b_maxy = best_pos
        if best_pen >= 1000.0:
            overlaps += 1
        placed_boxes.append((b_minx, b_miny, b_maxx, b_maxy))
        col = MAHALLE_COLOR[p["mahalle"]]
        flag = "" if p["border_ge500m"] else "*"
        ax.annotate(
            p["point_id"] + flag,
            xy=(px, py),
            xytext=(lx, ly),
            ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="#111111",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, lw=1.0, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, shrinkA=0, shrinkB=3),
            zorder=8,
        )
    return overlaps


def plot_v2_map(area_data: list[dict]) -> None:
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.8), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Yakıt renk haritası (NoData ayrı ve belirgin macenta renk!)
    fuel_Spec = [
        (0, "#ff00ff", "NoData (0)"),
        (91, "#bdbdbd", "NB1 Yerleşim (91)"),
        (98, "#4292c6", "NB8 Su (98)"),
        (99, "#dfd3c3", "NB9 Çıplak (99)"),
        (101, "#ffffbf", "GR1 Kısa ot/Tarım (101)"),
        (102, "#b8e186", "GR2 Otlak (102)"),
        (145, "#fdae61", "SH5 Çalılık/Maki (145)"),
        (188, "#66bd63", "TL8 İbreli Orman (188)"),
    ]
    code_to_idx = {c: i for i, (c, _, _) in enumerate(fuel_Spec)}
    cmap = ListedColormap([col for _, col, _ in fuel_Spec])

    for ax, d in zip(axes, area_data):
        arr = d["arr_fd"]
        idx_img = np.zeros_like(arr, dtype=np.uint8)
        for c, idx in code_to_idx.items():
            idx_img[arr == c] = idx

        minx, miny, maxx, maxy = d["bounds"]
        ax.imshow(idx_img, cmap=cmap, vmin=0, vmax=len(fuel_Spec) - 1, extent=[minx, maxx, miny, maxy], origin="upper", alpha=0.82)

        # Mahalle sınırı ince çizgi
        d["mah_gdf"].boundary.plot(ax=ax, color="#222222", linewidth=0.85, linestyle="--", zorder=3)
        for _, mrow in d["mah_gdf"].iterrows():
            rp = mrow.geometry.representative_point()
            if minx <= rp.x <= maxx and miny <= rp.y <= maxy:
                ax.text(rp.x, rp.y, mrow["name"].replace(" Mahallesi", ""), fontsize=7.5, style="italic", color="#222222", ha="center", alpha=0.75, zorder=3)

        # Çıkış rotaları
        d["egress_gdf"].plot(ax=ax, color="#4a1486", linewidth=1.15, alpha=0.85, zorder=4)

        # Yerleşik çekirdek sınırları (mahalle renginde kalın kontur)
        for mah_name, c_poly in d["cores_by_mah"].items():
            gpd.GeoSeries([c_poly], crs=CRS_PROJ).boundary.plot(ax=ax, color=MAHALLE_COLOR[mah_name], linewidth=1.5, zorder=5)

        # Ateşleme noktaları (mahalle rengi; S5=üçgen, S1=daire)
        for p in d["ign_rows"]:
            col = MAHALLE_COLOR[p["mahalle"]]
            mk = "^" if p["scenario"] == "S5" else "o"
            ax.scatter([p["x_5253"]], [p["y_5253"]], c=col, s=68, marker=mk, edgecolors="black", linewidths=0.9, zorder=7)

        ov = place_non_overlapping_labels(ax, d["ign_rows"], d["bounds"])
        print(f"  [{d['area']}] Harita etiket çakışma sayısı: {ov}")

        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)
        ax.set_title(f"{d['area']} — 20 m Kırpmasız MTT Izgarası (_v2)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Doğu (m, EPSG:5253)", fontsize=8.5)
        ax.set_ylabel("Kuzey (m, EPSG:5253)", fontsize=8.5)
        ax.tick_params(labelsize=7.5)

    # Ortak iki grup lejant (alt bantta net ve eksiksiz)
    fuel_patches = [mpatches.Patch(facecolor=col, edgecolor="#555555", linewidth=0.5, label=lbl) for _, col, lbl in fuel_Spec]
    sym_handles = [
        Line2D([0], [0], color="#222222", lw=0.9, ls="--", label="Mahalle sınırı"),
        Line2D([0], [0], color="#4a1486", lw=1.4, label="Çıkış rotaları"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#555555", markeredgecolor="black", markersize=8, label="S5 (çekirdek çeperi)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markeredgecolor="black", markersize=8, label="S1 (kuzey 315–45°)"),
    ] + [
        mpatches.Patch(facecolor=col, edgecolor="black", linewidth=0.6, label=f"Mahalle: {m}")
        for m, col in MAHALLE_COLOR.items()
    ]

    fig.legend(handles=fuel_patches, loc="lower left", bbox_to_anchor=(0.02, 0.01), ncol=4, fontsize=8, title="Yakıt Modeli (fuel_dusuk_v2) & NoData", title_fontsize=8.5, frameon=True)
    fig.legend(handles=sym_handles, loc="lower right", bbox_to_anchor=(0.98, 0.01), ncol=4, fontsize=8, title=" Sınırlar, Rotalar ve Mahalle Bazlı Ateşleme", title_fontsize=8.5, frameon=True)

    plt.tight_layout(rect=[0.0, 0.12, 1.0, 1.0])
    plt.savefig(OUT_FIG, dpi=160)
    plt.close(fig)


def write_v2_tables_and_check_memory(area_data: list[dict]) -> None:
    OUT_IGN_CSV.parent.mkdir(parents=True, exist_ok=True)
    all_ign = [r for d in area_data for r in d["ign_rows"]]
    with OUT_IGN_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_ign[0].keys()))
        w.writeheader()
        w.writerows(all_ign)

    pix_by_area = {d["area"]: int(d["arr_fd"].size) for d in area_data}
    max_area, max_pix = max(pix_by_area.items(), key=lambda kv: kv[1])

    # En büyük ızgarada 20 m / 32-komşuluk gerçek CSR çizge kurulum tepe belleği (MTT/Dijkstra KOŞMADAN!)
    import tracemalloc
    from scipy.sparse import csr_matrix
    from src.mtt import _build_directed_edges

    b_fd = [d["arr_fd"] for d in area_data if d["area"] == max_area][0]
    rh_dummy = np.where(np.isin(b_fd, list(BURNABLE_CODES)), 5.0, 0.0).astype(np.float64)
    th_dummy = np.zeros_like(rh_dummy)
    ec_dummy = np.full_like(rh_dummy, 0.7)

    tracemalloc.start()
    s_i, d_i, w_i = _build_directed_edges(rh_dummy, th_dummy, ec_dummy, RES_M, 32)
    csr_g = csr_matrix((w_i, (s_i, d_i)), shape=(max_pix, max_pix))
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    csr_data_mb = (csr_g.data.nbytes + csr_g.indices.nbytes + csr_g.indptr.nbytes) / (1024.0 * 1024.0)
    peak_mb = peak_bytes / (1024.0 * 1024.0)
    est_mem_scaled = REF_MEM_32_MB * (max_pix / REF_PIX)
    print(
        f"[BELLEK 20m/32 en büyük ızgara: {max_area} ({max_pix:,} piksel, {csr_g.nnz:,} yönlü kenar)] "
        f"CSR matris={csr_data_mb:.1f} MB, kurulum tepe bellek={peak_mb:.1f} MB (ölçekli tahmin={est_mem_scaled:.1f} MB)"
    )

    # Ana koşu matrisi (_v2)
    main_rows = []
    run_id = 0
    total_est_indep_s = 0.0
    unique_graphs: dict[tuple, float] = {}
    for ign in all_ign:
        cell = ign["era5_cell"]
        est_s = REF_TIME_32 * (pix_by_area[ign["area"]] / REF_PIX)
        for period in ("Gunduz", "Gece"):
            for w_src in ("ERA5_P95", "LTBJ_P95"):
                ws = ERA5_CELLS[cell]["ws_p95"][period] if w_src == "ERA5_P95" else LTBJ_P95[period]
                for fuel_set in ("dusuk", "yuksek"):
                    for moist_lvl in ("tipik", "kuru"):
                        run_id += 1
                        m1, m10, m100 = ERA5_CELLS[cell][f"nem_{moist_lvl}"][period]
                        mh, mw = (60.0, 90.0) if moist_lvl == "tipik" else (30.0, 60.0)
                        total_est_indep_s += est_s
                        g_key = (ign["area"], cell, period, w_src, fuel_set, moist_lvl)
                        unique_graphs[g_key] = est_s
                        main_rows.append({
                            "run_id": f"M{run_id:03d}",
                            "area": ign["area"],
                            "mahalle": ign["mahalle"],
                            "point_id": ign["point_id"],
                            "scenario": ign["scenario"],
                            "period": period,
                            "wind_source": w_src,
                            "u10_kmh": ws,
                            "wind_from_deg": 0.0,
                            "fuel_set": fuel_set,
                            "moisture_level": moist_lvl,
                            "mc1_pct": m1, "mc10_pct": m10, "mc100_pct": m100,
                            "m_herb_pct": mh, "m_wood_pct": mw,
                            "forest_waf": 0.15,
                            "neighbors": 32,
                            "wind_limit": "none",
                            "est_sec_indep": round(est_s, 2),
                        })

    with OUT_MAT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(main_rows[0].keys()))
        w.writeheader()
        w.writerows(main_rows)

    # CSR graf ortak kurulumlu tahmini süre (~%85 kenar kurulum, ~%15 C-Dijkstra):
    shared_est_s = sum(unique_graphs.values()) * 0.85 + total_est_indep_s * 0.15

    # Duyarlılık matrisi (_v2): mahalle başına S5_1 ve S1_1 (8 nokta x 7 duyarlılık = 56 koşu)
    sens_rows = []
    s_id = 0
    sens_points = [r for r in all_ign if r["point_id"].endswith("_1")]
    sens_specs = [
        ("komşuluk_16", {"neighbors": 16, "forest_waf": 0.15, "wind_from_deg": 0.0, "wind_limit": "none"}),
        ("komşuluk_64", {"neighbors": 64, "forest_waf": 0.15, "wind_from_deg": 0.0, "wind_limit": "none"}),
        ("orman_waf_0.11", {"neighbors": 32, "forest_waf": 0.11, "wind_from_deg": 0.0, "wind_limit": "none"}),
        ("orman_waf_0.24", {"neighbors": 32, "forest_waf": 0.24, "wind_from_deg": 0.0, "wind_limit": "none"}),
        ("ruzgar_315_KB", {"neighbors": 32, "forest_waf": 0.15, "wind_from_deg": 315.0, "wind_limit": "none"}),
        ("ruzgar_45_KD", {"neighbors": 32, "forest_waf": 0.15, "wind_from_deg": 45.0, "wind_limit": "none"}),
        ("wind_limit_andrews2013", {"neighbors": 32, "forest_waf": 0.15, "wind_from_deg": 0.0, "wind_limit": "andrews2013"}),
    ]
    for ign in sens_points:
        for s_name, params in sens_specs:
            s_id += 1
            sens_rows.append({
                "sens_id": f"D{s_id:02d}",
                "area": ign["area"],
                "mahalle": ign["mahalle"],
                "point_id": ign["point_id"],
                "sensitivity_case": s_name,
                **params,
            })

    with OUT_SENS_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        w.writeheader()
        w.writerows(sens_rows)

    print(
        f"MAIN_MATRIX_V2: {len(main_rows)} runs ({len(unique_graphs)} tekil hava/yakıt CSR grafı) | "
        f"Bağımsız süre tahmini={total_est_indep_s:.1f} s ({total_est_indep_s/60.0:.1f} dk), "
        f"Ortak CSR ile tahmini={shared_est_s:.1f} s ({shared_est_s/60.0:.1f} dk)"
    )
    print(f"SENS_MATRIX_V2: {len(sens_rows)} runs")


def main() -> None:
    rng = np.random.default_rng(SEED)
    to_wgs84 = Transformer.from_crs(CRS_PROJ, CRS_GEO, always_xy=True)

    area_data = []
    for area_key in ("bornova_yakakoy", "buca"):
        cores_by_mah, core_all, egress_gdf, mah_sub = build_cores_and_egress(area_key)
        env_union = unary_union([core_all, egress_gdf.geometry.union_all()])
        e_minx, e_miny, e_maxx, e_maxy = env_union.bounds
        bounds = (
            math.floor((e_minx - BUFFER_M) / RES_M) * RES_M,
            math.floor((e_miny - BUFFER_M) / RES_M) * RES_M,
            math.ceil((e_maxx + BUFFER_M) / RES_M) * RES_M,
            math.ceil((e_maxy + BUFFER_M) / RES_M) * RES_M,
        )
        paths = generate_v2_rasters(area_key, bounds)
        ign_rows, arr_fd, bounds = select_ignitions_for_area(area_key, paths, cores_by_mah, core_all, rng, to_wgs84)
        area_data.append({
            "area": area_key,
            "bounds": bounds,
            "arr_fd": arr_fd,
            "cores_by_mah": cores_by_mah,
            "egress_gdf": egress_gdf,
            "mah_gdf": mah_sub,
            "ign_rows": ign_rows,
        })

    plot_v2_map(area_data)
    write_v2_tables_and_check_memory(area_data)

    print("\n=== SEÇİLEN 24 ATEŞLEME NOKTASI (_v2) ===")
    for d in area_data:
        for r in d["ign_rows"]:
            print(
                f"  {r['point_id']:8s} | {r['mahalle']:9s} | ({r['x_5253']:.1f}, {r['y_5253']:.1f}) | "
                f"{r['fuel_dusuk']}/{r['fuel_yuksek']} | d_core={r['dist_core_m']:6.1f}m | "
                f"d_for={r['dist_forest_m']:4.1f}m | az={r['az_from_core_deg']:5.1f}° | "
                f"d_brd={r['dist_border_m']:6.1f}m (ge500={r['border_ge500m']}) | {r['era5_cell']}"
            )


if __name__ == "__main__":
    main()
