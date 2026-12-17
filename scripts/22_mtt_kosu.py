"""4.5c-2: MTT koşu betiği (graf yeniden kullanımı, varış rasterı, çekirdek/rota 20/30/60 m,
kenar değme, append+flush ve kaldığı yerden devam).

Kullanım:
  python scripts/22_mtt_kosu.py --trial        # 4.5c 16 deneme koşusu + testler + 2 izokron PNG
  python scripts/22_mtt_kosu.py                # tam matris (mtt_kosu_matrisi_v3.csv)
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
import time
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.mtt import _build_directed_edges, compute_elliptical_spread
from src.rothermel import FUEL_MODELS, FT_TO_M
from src.waf import u10_to_midflame

_spec = importlib.util.spec_from_file_location(
    "mtt_v2_mod", ROOT / "scripts" / "21_mtt_izgara_ve_atesleme_v2.py"
)
v2 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(v2)

MTT_DIR = ROOT / "data" / "processed" / "mtt"
TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
RASTER_OUT_DIR = ROOT / "outputs" / "mtt_rasters"

CODE_TO_MODEL = {
    101: "GR1",
    102: "GR2",
    145: "SH5",
    147: "SH7",
    165: "TU5",
    188: "TL8",
}
SHELTERED_MODELS = {"TL8", "TU5"}
# RMRS-GTR-266 orta meşcere parametreleri: WAF = 0.1499 (~0.15)
SHELT_CC, SHELT_CR, SHELT_CH_FT = 0.60, 0.55, 8.5 / FT_TO_M


def _build_pixel_buffers(
    geom,
    tr: rasterio.Affine,
    rows: int,
    cols: int,
    burn_mask: np.ndarray,
    radii_m: tuple[float, ...] = (20.0, 30.0, 60.0),
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Geometri etrafındaki 20/30/60 m içindeki yanabilir piksel indekslerini döndürür."""
    max_r = max(radii_m)
    minx, miny, maxx, maxy = geom.bounds
    c0 = max(0, int(math.floor((minx - max_r - tr.c) / tr.a)))
    c1 = min(cols, int(math.ceil((maxx + max_r - tr.c) / tr.a)) + 1)
    r0 = max(0, int(math.floor((maxy + max_r - tr.f) / tr.e)))
    r1 = min(rows, int(math.ceil((miny - max_r - tr.f) / tr.e)) + 1)
    if r1 <= r0 or c1 <= c0:
        return {rad: (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)) for rad in radii_m}

    sub_burn = burn_mask[r0:r1, c0:c1]
    sr, sc = np.where(sub_burn)
    if len(sr) == 0:
        return {rad: (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)) for rad in radii_m}

    rr = (r0 + sr).astype(np.int32)
    cc = (c0 + sc).astype(np.int32)
    xs = tr.c + (cc + 0.5) * tr.a
    ys = tr.f + (rr + 0.5) * tr.e
    pts = shapely.points(xs, ys)
    dists = shapely.distance(geom, pts)
    return {rad: (rr[dists <= rad], cc[dists <= rad]) for rad in radii_m}


def prepare_area_context(area_key: str) -> dict:
    """Alan için _v2 rasterları, çekirdek ve çıkış rotası tampon piksel indekslerini hazırlar."""
    paths = {
        "dusuk": MTT_DIR / f"fuel_dusuk_20m_{area_key}_v2.tif",
        "yuksek": MTT_DIR / f"fuel_yuksek_20m_{area_key}_v2.tif",
        "slope": MTT_DIR / f"slope_deg_20m_{area_key}_v2.tif",
        "aspect": MTT_DIR / f"aspect_deg_20m_{area_key}_v2.tif",
    }
    with rasterio.open(paths["dusuk"]) as d_fd, \
         rasterio.open(paths["yuksek"]) as d_fy, \
         rasterio.open(paths["slope"]) as d_sl, \
         rasterio.open(paths["aspect"]) as d_as:
        arr_fd = d_fd.read(1)
        arr_fy = d_fy.read(1)
        arr_sl = d_sl.read(1)
        arr_as = d_as.read(1)
        tr = d_fd.transform
        crs = d_fd.crs
        bounds = tuple(d_fd.bounds)

    rows, cols = arr_fd.shape
    valid_dem = (arr_sl != -9999.0) & (arr_as != -9999.0) & np.isfinite(arr_sl) & np.isfinite(arr_as)
    burn_by_set = {
        "dusuk": np.isin(arr_fd, list(CODE_TO_MODEL)) & valid_dem,
        "yuksek": np.isin(arr_fy, list(CODE_TO_MODEL)) & valid_dem,
    }

    cores_by_mah, core_all, egress_gdf, mah_sub = v2.build_cores_and_egress(area_key)

    core_pix: dict[str, dict[str, dict[float, tuple[np.ndarray, np.ndarray]]]] = {}
    egress_pix: dict[str, list[tuple[int, int, str, dict[float, tuple[np.ndarray, np.ndarray]]]]] = {}

    for fset, bmask in burn_by_set.items():
        core_pix[fset] = {
            mname: _build_pixel_buffers(cpoly, tr, rows, cols, bmask)
            for mname, cpoly in cores_by_mah.items()
        }
        grid_box = shapely.box(*bounds)
        e_list = []
        for idx_row, erow in egress_gdf.iterrows():
            hw = str(erow.get("highway", "") or "")
            name = str(erow.get("name", "") or "")
            ref = str(erow.get("ref", "") or "")
            length_m = float(erow.get("length", erow.geometry.length) or 0.0)
            in_grid = bool(grid_box.intersects(erow.geometry))
            bufs = _build_pixel_buffers(erow.geometry, tr, rows, cols, bmask)
            e_list.append((int(erow["u"]), int(erow["v"]), hw, name, ref, length_m, in_grid, bufs))
        egress_pix[fset] = e_list

    return {
        "area": area_key,
        "shape": (rows, cols),
        "transform": tr,
        "crs": crs,
        "bounds": bounds,
        "fuels": {"dusuk": arr_fd, "yuksek": arr_fy},
        "slope": arr_sl,
        "aspect": arr_as,
        "valid_dem": valid_dem,
        "burn_by_set": burn_by_set,
        "cores_by_mah": cores_by_mah,
        "core_all": core_all,
        "egress_gdf": egress_gdf,
        "egress_union": egress_gdf.geometry.unary_union,
        "mah_gdf": mah_sub,
        "core_pix": core_pix,
        "egress_pix": egress_pix,
    }


def build_spread_and_csr_graph(ctx: dict, row_cfg: dict) -> tuple[csr_matrix, np.ndarray, np.ndarray, np.ndarray, float]:
    """Hava/yakıt parametreleri için piksel bazlı Rothermel+elips alanları ve CSR grafını kurar."""
    fset = row_cfg["fuel_set"]
    fuel_arr = ctx["fuels"][fset]
    slope_arr = ctx["slope"]
    aspect_arr = ctx["aspect"]
    valid_dem = ctx["valid_dem"]

    rows, cols = ctx["shape"]
    ros_head = np.zeros((rows, cols), dtype=np.float64)
    theta_head = np.zeros((rows, cols), dtype=np.float64)
    ecc = np.zeros((rows, cols), dtype=np.float64)

    u10_kmh = float(row_cfg["u10_kmh"])
    wind_from_deg = float(row_cfg["wind_from_deg"])
    m1 = float(row_cfg["mc1_pct"]) / 100.0
    m10 = float(row_cfg["mc10_pct"]) / 100.0
    m100 = float(row_cfg["mc100_pct"]) / 100.0
    mh = float(row_cfg["m_herb_pct"]) / 100.0
    mw = float(row_cfg["m_wood_pct"]) / 100.0
    wlim = str(row_cfg["wind_limit"]) != "none"
    forest_waf = float(row_cfg.get("forest_waf", 0.15))

    for code, mname in CODE_TO_MODEL.items():
        mask = (fuel_arr == code) & valid_dem
        if not np.any(mask):
            continue
        fm = FUEL_MODELS[mname]
        if mname in SHELTERED_MODELS:
            if abs(forest_waf - 0.15) > 1e-6:
                midflame_kmh = (u10_kmh / 1.15) * forest_waf
            else:
                midflame_kmh = u10_to_midflame(u10_kmh, fm.depth_ft, SHELT_CC, SHELT_CR, SHELT_CH_FT).midflame_wind_kmh
        else:
            midflame_kmh = u10_to_midflame(u10_kmh, fm.depth_ft).midflame_wind_kmh

        sl_deg = np.clip(np.round(slope_arr[mask]), 0, 75).astype(np.int32)
        as_deg = (np.round(aspect_arr[mask] / 5.0).astype(np.int32) * 5) % 360
        pairs, inv = np.unique(np.stack([sl_deg, as_deg], axis=1), axis=0, return_inverse=True)

        rh_lut = np.empty(len(pairs), dtype=np.float64)
        th_lut = np.empty(len(pairs), dtype=np.float64)
        ec_lut = np.empty(len(pairs), dtype=np.float64)
        for i, (sd, ad) in enumerate(pairs):
            ep = compute_elliptical_spread(
                fm, m1, m10, m100, m_herb=mh, m_wood=mw,
                midflame_wind_kmh=midflame_kmh,
                wind_from_deg=wind_from_deg,
                slope_tan=math.tan(math.radians(float(sd))),
                aspect_downslope_deg=float(ad),
                apply_wind_limit=wlim,
            )
            rh_lut[i] = ep.ros_head_mmin
            th_lut[i] = ep.theta_head_rad
            ec_lut[i] = ep.eccentricity

        ros_head[mask] = rh_lut[inv]
        theta_head[mask] = th_lut[inv]
        ecc[mask] = ec_lut[inv]

    mean_rh = float(np.mean(ros_head[ros_head > 0])) if np.any(ros_head > 0) else 0.0
    nbr = int(row_cfg["neighbors"])
    s_i, d_i, w_i = _build_directed_edges(ros_head, theta_head, ecc, 20.0, nbr)
    n_nodes = rows * cols
    graph = csr_matrix((w_i, (s_i, d_i)), shape=(n_nodes, n_nodes))
    return graph, ros_head, theta_head, ecc, mean_rh


def _min_arrival_horizon(
    arr: np.ndarray,
    idx_pair: tuple[np.ndarray, np.ndarray],
    horizon_min: float,
) -> tuple[float, str]:
    """Ufuk içi minimum varış süresini ve durumunu ('ulasti', 'ufukta_ulasmadi', 'yanmaz_erisilemez') döndürür."""
    rr, cc = idx_pair
    if len(rr) == 0:
        return float("nan"), "yanmaz_erisilemez"
    vals = arr[rr, cc]
    fin = vals[np.isfinite(vals)]
    if len(fin) == 0:
        return float("nan"), "yanmaz_erisilemez"
    m = float(np.min(fin))
    if m > horizon_min:
        return float("nan"), "ufukta_ulasmadi"
    return m, "ulasti"


def run_batch(
    runs_df: pd.DataFrame,
    ign_df: pd.DataFrame,
    out_summary_csv: Path,
    out_route_csv: Path,
    raster_dir: Path,
    horizon_min: float = 720.0,
) -> None:
    ign_lookup = ign_df.set_index("point_id").to_dict(orient="index")

    done_ids: set[str] = set()
    if out_summary_csv.exists():
        try:
            prev = pd.read_csv(out_summary_csv)
            done_ids = set(prev["run_id"].astype(str))
        except Exception:
            done_ids = set()

    out_summary_csv.parent.mkdir(parents=True, exist_ok=True)
    raster_dir.mkdir(parents=True, exist_ok=True)

    sum_fields = [
        "run_id", "sensitivity_case", "area", "mahalle", "point_id", "scenario", "period",
        "wind_source", "u10_kmh", "wind_from_deg", "fuel_set", "moisture_level",
        "forest_waf", "neighbors", "wind_limit", "horizon_min",
        "duz_cekirdek_m", "duz_rota_m", "s5_bitisik_core", "s5_bitisik_rota",
        "mean_head_ros_mmin", "ign_arrival_min", "nonburn_reached_count",
        "core_20m_dk", "core_30m_dk", "core_60m_dk", "core_durum_30m", "core_ufuk_ulasmadi",
        "rota_30m_min_dk", "rota_20m_min_dk", "rota_60m_min_dk",
        "rota_min_id", "rota_min_sinif", "rota_min_ad",
        "rota_ulasilan_sayisi", "rota_grid_disinda_sayisi",
        "rota_ufuk_ulasmadi_sayisi", "rota_yanmaz_erisilemez_sayisi",
        "rota_toplam_sayisi",
        "kenara_degdi", "kenar_ufuk_ulasmadi", "kenar_ilk_degme_dk",
        "elapsed_sec", "raster_path",
    ]
    route_fields = [
        "run_id", "area", "mahalle", "point_id", "u", "v", "highway", "name", "ref", "length_m",
        "varis_20m_dk", "varis_30m_dk", "varis_60m_dk", "durum_30m", "ulasilamadi_30m",
    ]

    sum_exists = out_summary_csv.exists() and out_summary_csv.stat().st_size > 0
    rt_exists = out_route_csv.exists() and out_route_csv.stat().st_size > 0

    area_ctxs: dict[str, dict] = {}
    graph_cache: dict[tuple, tuple[csr_matrix, np.ndarray, float]] = {}

    # Graf yeniden kullanımını en üst düzeye çıkarmak için satırları graf anahtarına göre sırala
    pending = runs_df[~runs_df["run_id"].astype(str).isin(done_ids)].copy()
    if pending.empty:
        print("Tüm koşular zaten tamamlanmış (resume).")
        return
    sort_cols = [
        "area", "fuel_set", "u10_kmh", "wind_from_deg",
        "mc1_pct", "mc10_pct", "mc100_pct", "m_herb_pct", "m_wood_pct",
        "forest_waf", "neighbors", "wind_limit", "run_id",
    ]
    pending = pending.sort_values(sort_cols).reset_index(drop=True)
    total_pending = len(pending)
    done_in_session = 0
    t_session0 = time.perf_counter()

    with out_summary_csv.open("a", newline="", encoding="utf-8") as f_sum, \
         out_route_csv.open("a", newline="", encoding="utf-8") as f_rt:
        w_sum = csv.DictWriter(f_sum, fieldnames=sum_fields)
        w_rt = csv.DictWriter(f_rt, fieldnames=route_fields)
        if not sum_exists:
            w_sum.writeheader()
            f_sum.flush()
        if not rt_exists:
            w_rt.writeheader()
            f_rt.flush()

        for _, rcfg in pending.iterrows():
            t0 = time.perf_counter()
            run_id = str(rcfg["run_id"])
            area = str(rcfg["area"])
            mahalle = str(rcfg["mahalle"])
            pid = str(rcfg["point_id"])
            fset = str(rcfg["fuel_set"])

            if area not in area_ctxs:
                area_ctxs[area] = prepare_area_context(area)
            ctx = area_ctxs[area]

            g_key = (
                area, fset, float(rcfg["u10_kmh"]), float(rcfg["wind_from_deg"]),
                float(rcfg["mc1_pct"]), float(rcfg["mc10_pct"]), float(rcfg["mc100_pct"]),
                float(rcfg["m_herb_pct"]), float(rcfg["m_wood_pct"]),
                float(rcfg["forest_waf"]), int(rcfg["neighbors"]), str(rcfg["wind_limit"]),
            )
            if g_key not in graph_cache:
                # Bellek sınırı için yalnızca son grafı tut
                graph_cache.clear()
                csr_g, rh_arr, _, _, mean_rh = build_spread_and_csr_graph(ctx, rcfg.to_dict())
                graph_cache[g_key] = (csr_g, rh_arr, mean_rh)

            csr_g, rh_arr, mean_rh = graph_cache[g_key]
            rows, cols = ctx["shape"]
            ign_r = int(ign_lookup[pid]["row"])
            ign_c = int(ign_lookup[pid]["col"])
            ign_node = ign_r * cols + ign_c

            dist_1d = dijkstra(csgraph=csr_g, directed=True, indices=[ign_node], min_only=True)
            t_arr = dist_1d.reshape((rows, cols))

            # Kontroller: ateşleme süresi ve yanmaz piksel
            ign_val = float(t_arr[ign_r, ign_c])
            nonburn_mask = ~ctx["burn_by_set"][fset]
            nonburn_reached = int(np.count_nonzero(np.isfinite(t_arr[nonburn_mask])))

            # Raster çıktısı
            r_out = raster_dir / f"{run_id}.tif"
            out_arr = np.where(np.isfinite(t_arr), t_arr, -9999.0).astype(np.float32)
            with rasterio.open(
                r_out, "w", driver="GTiff", height=rows, width=cols, count=1,
                dtype="float32", crs=ctx["crs"], transform=ctx["transform"],
                nodata=-9999.0, compress="lzw",
            ) as dst:
                dst.write(out_arr, 1)

            # Çekirdeğe varış (20, 30, 60 m; ufuk kontrolüyle)
            cpix = ctx["core_pix"][fset][mahalle]
            c20, _ = _min_arrival_horizon(t_arr, cpix[20.0], horizon_min)
            c30, c_durum = _min_arrival_horizon(t_arr, cpix[30.0], horizon_min)
            c60, _ = _min_arrival_horizon(t_arr, cpix[60.0], horizon_min)
            c_ufuk_ulasmadi = c_durum != "ulasti"

            # Çıkış rotası parçası başına varış (20, 30, 60 m) ve 3'lü sınıflama
            r20_vals, r30_vals, r60_vals = [], [], []
            cnt_grid_out = 0
            cnt_ufuk_out = 0
            cnt_nonburn_out = 0
            best_r30 = float("inf")
            best_r_meta = ("", "", "")

            for u, v, hw, rname, rref, rlen, in_grid, bufs in ctx["egress_pix"][fset]:
                if not in_grid:
                    v20 = v30 = v60 = float("nan")
                    dur30 = "grid_disinda"
                    cnt_grid_out += 1
                else:
                    v20, _ = _min_arrival_horizon(t_arr, bufs[20.0], horizon_min)
                    v30, dur30 = _min_arrival_horizon(t_arr, bufs[30.0], horizon_min)
                    v60, _ = _min_arrival_horizon(t_arr, bufs[60.0], horizon_min)
                    if dur30 == "ufukta_ulasmadi":
                        cnt_ufuk_out += 1
                    elif dur30 == "yanmaz_erisilemez":
                        cnt_nonburn_out += 1

                if np.isfinite(v30) and v30 < best_r30:
                    best_r30 = v30
                    best_r_meta = (f"{u}-{v}", hw, rname)

                r20_vals.append(v20)
                r30_vals.append(v30)
                r60_vals.append(v60)
                w_rt.writerow({
                    "run_id": run_id, "area": area, "mahalle": mahalle, "point_id": pid,
                    "u": u, "v": v, "highway": hw, "name": rname, "ref": rref,
                    "length_m": round(rlen, 1),
                    "varis_20m_dk": "" if not np.isfinite(v20) else round(v20, 3),
                    "varis_30m_dk": "" if not np.isfinite(v30) else round(v30, 3),
                    "varis_60m_dk": "" if not np.isfinite(v60) else round(v60, 3),
                    "durum_30m": dur30,
                    "ulasilamadi_30m": dur30 != "ulasti",
                })
            f_rt.flush()

            r30_fin = [x for x in r30_vals if np.isfinite(x)]
            r20_fin = [x for x in r20_vals if np.isfinite(x)]
            r60_fin = [x for x in r60_vals if np.isfinite(x)]

            # Kenar değme kontrolü (ufuk aşılırsa boş bırak ve bayrakla)
            brd = np.concatenate([t_arr[0, :], t_arr[-1, :], t_arr[:, 0], t_arr[:, -1]])
            brd_fin = brd[np.isfinite(brd)]
            raw_first_brd = float(np.min(brd_fin)) if len(brd_fin) > 0 else float("nan")
            hit_brd_horizon = np.isfinite(raw_first_brd) and (raw_first_brd <= horizon_min)
            kenar_ufuk_ulasmadi = not hit_brd_horizon

            ign_pt = shapely.Point(float(ign_lookup[pid]["x_5253"]), float(ign_lookup[pid]["y_5253"]))
            duz_cekirdek_m = float(ign_pt.distance(ctx["cores_by_mah"][mahalle]))
            duz_rota_m = float(ign_pt.distance(ctx["egress_union"]))
            s5_bitisik_core = "ateşleme_bitişik_0_tanım_gereği" if duz_cekirdek_m <= 30.0 else ""
            s5_bitisik_rota = "ateşleme_bitişik_0_tanım_gereği" if duz_rota_m <= 30.0 else ""

            dt_s = time.perf_counter() - t0
            w_sum.writerow({
                "run_id": run_id,
                "sensitivity_case": str(rcfg.get("sensitivity_case", "ana")),
                "area": area, "mahalle": mahalle, "point_id": pid,
                "scenario": rcfg["scenario"], "period": rcfg["period"],
                "wind_source": rcfg["wind_source"], "u10_kmh": rcfg["u10_kmh"],
                "wind_from_deg": rcfg["wind_from_deg"],
                "fuel_set": fset, "moisture_level": rcfg["moisture_level"],
                "forest_waf": rcfg.get("forest_waf", 0.15),
                "neighbors": rcfg.get("neighbors", 32),
                "wind_limit": rcfg.get("wind_limit", "none"),
                "horizon_min": horizon_min,
                "duz_cekirdek_m": round(duz_cekirdek_m, 1),
                "duz_rota_m": round(duz_rota_m, 1),
                "s5_bitisik_core": s5_bitisik_core,
                "s5_bitisik_rota": s5_bitisik_rota,
                "mean_head_ros_mmin": round(mean_rh, 4),
                "ign_arrival_min": round(ign_val, 6),
                "nonburn_reached_count": nonburn_reached,
                "core_20m_dk": "" if not np.isfinite(c20) else round(c20, 3),
                "core_30m_dk": "" if not np.isfinite(c30) else round(c30, 3),
                "core_60m_dk": "" if not np.isfinite(c60) else round(c60, 3),
                "core_durum_30m": c_durum,
                "core_ufuk_ulasmadi": c_ufuk_ulasmadi,
                "rota_30m_min_dk": "" if not r30_fin else round(min(r30_fin), 3),
                "rota_20m_min_dk": "" if not r20_fin else round(min(r20_fin), 3),
                "rota_60m_min_dk": "" if not r60_fin else round(min(r60_fin), 3),
                "rota_min_id": best_r_meta[0],
                "rota_min_sinif": best_r_meta[1],
                "rota_min_ad": best_r_meta[2],
                "rota_ulasilan_sayisi": len(r30_fin),
                "rota_grid_disinda_sayisi": cnt_grid_out,
                "rota_ufuk_ulasmadi_sayisi": cnt_ufuk_out,
                "rota_yanmaz_erisilemez_sayisi": cnt_nonburn_out,
                "rota_toplam_sayisi": len(r30_vals),
                "kenara_degdi": hit_brd_horizon,
                "kenar_ufuk_ulasmadi": kenar_ufuk_ulasmadi,
                "kenar_ilk_degme_dk": "" if not hit_brd_horizon else round(raw_first_brd, 3),
                "elapsed_sec": round(dt_s, 3),
                "raster_path": str(r_out.relative_to(ROOT)),
            })
            f_sum.flush()
            done_in_session += 1
            if done_in_session % 25 == 0 or done_in_session == total_pending:
                el_all = time.perf_counter() - t_session0
                eta = (el_all / done_in_session) * (total_pending - done_in_session)
                c30_str = f"{c30:.2f}" if np.isfinite(c30) else c_durum
                r30_str = f"{min(r30_fin):.2f}" if r30_fin else "ufukta_yok"
                print(
                    f"  [{done_in_session}/{total_pending}] {run_id} ({pid} {rcfg['wind_source']}/{fset}/{rcfg['moisture_level']}): "
                    f"{dt_s:.2f}s | core30={c30_str} | rota30_min={r30_str} | "
                    f"gecen={el_all:.1f}s | kalan_tahmin={eta:.1f}s"
                )


def run_trial_checks_and_plots(summary_csv: Path) -> None:
    """4.5c madde 3 testleri ve madde 4 için 2 izokron PNG (YK_S1_2 ve KY_S1_2)."""
    df = pd.read_csv(summary_csv)
    print("\n=== 4.5c TEST SONUÇLARI (AYKIRILIKLAR DÜZELTİLMEDEN RAPORLANIR) ===")
    print("  1) Ateşleme süresi == 0:", bool((df["ign_arrival_min"] == 0.0).all()), f"(maks={df['ign_arrival_min'].max()})")
    print("  2) Yanmaz pikselde varış == 0:", bool((df["nonburn_reached_count"] == 0).all()), f"(maks={df['nonburn_reached_count'].max()})")

    # 3) 60m <= 30m <= 20m kontrolü (çekirdek ve rota min)
    c_ok = ((df["core_60m_dk"] <= df["core_30m_dk"] + 1e-6) & (df["core_30m_dk"] <= df["core_20m_dk"] + 1e-6)).dropna()
    r_ok = ((df["rota_60m_min_dk"] <= df["rota_30m_min_dk"] + 1e-6) & (df["rota_30m_min_dk"] <= df["rota_20m_min_dk"] + 1e-6)).dropna()
    print(f"  3) 60m <= 30m <= 20m: çekirdek={int(c_ok.sum())}/{len(c_ok)}, rota_min={int(r_ok.sum())}/{len(r_ok)}")

    # 4) Kuru >= tipik baş hızı
    kuru_v = []
    for (pid, wsrc, fset), grp in df.groupby(["point_id", "wind_source", "fuel_set"]):
        r_k = grp[grp["moisture_level"] == "kuru"]["mean_head_ros_mmin"].iloc[0]
        r_t = grp[grp["moisture_level"] == "tipik"]["mean_head_ros_mmin"].iloc[0]
        kuru_v.append(r_k >= r_t)
    print(f"  4) Kuru >= Tipik baş hızı: {sum(kuru_v)}/{len(kuru_v)}")

    # 5) LTBJ >= ERA5 baş hızı
    ltbj_v = []
    for (pid, fset, mlvl), grp in df.groupby(["point_id", "fuel_set", "moisture_level"]):
        r_l = grp[grp["wind_source"] == "LTBJ_P95"]["mean_head_ros_mmin"].iloc[0]
        r_e = grp[grp["wind_source"] == "ERA5_P95"]["mean_head_ros_mmin"].iloc[0]
        ltbj_v.append(r_l >= r_e)
    print(f"  5) LTBJ >= ERA5 baş hızı: {sum(ltbj_v)}/{len(ltbj_v)}")

    # 2 PNG izokron (YK_S1_2 ve KY_S1_2 için en şiddetli senaryo: LTBJ_P95 + yuksek + kuru)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for pid in ("YK_S1_2", "KY_S1_2"):
        sub = df[(df["point_id"] == pid) & (df["wind_source"] == "LTBJ_P95") & (df["fuel_set"] == "yuksek") & (df["moisture_level"] == "kuru")]
        if sub.empty:
            continue
        row = sub.iloc[0]
        area = str(row["area"])
        ctx = prepare_area_context(area)
        with rasterio.open(ROOT / row["raster_path"]) as src:
            arr = src.read(1)
            arr_ma = np.where((arr == -9999.0) | ~np.isfinite(arr), np.nan, arr)

        minx, miny, maxx, maxy = ctx["bounds"]
        fig, ax = plt.subplots(figsize=(8.5, 7.5), dpi=150)
        im = ax.imshow(arr_ma, extent=[minx, maxx, miny, maxy], origin="upper", cmap="YlOrRd_r", vmin=0, vmax=120, alpha=0.75)
        plt.colorbar(im, ax=ax, shrink=0.78, label="Varış süresi (dk)")

        # 15 / 30 / 60 / 120 dk izokron konturları
        levels = [15, 30, 60, 120]
        cs = ax.contour(
            np.flipud(arr_ma), levels=levels,
            extent=[minx, maxx, miny, maxy],
            colors=["#800026", "#bd0026", "#e31a1c", "#08519c"],
            linewidths=[1.4, 1.4, 1.4, 1.6],
        )
        ax.clabel(cs, fmt="%d dk", fontsize=8, inline=True)

        ctx["mah_gdf"].boundary.plot(ax=ax, color="#333333", linewidth=0.8, linestyle="--")
        ctx["egress_gdf"].plot(ax=ax, color="#4a1486", linewidth=1.0, alpha=0.8, label="Çıkış rotaları")
        gpd.GeoSeries([ctx["cores_by_mah"][row["mahalle"]]], crs=ctx["crs"]).boundary.plot(ax=ax, color="black", linewidth=1.6, label=f"{row['mahalle']} çekirdek")

        ign_df = pd.read_csv(TAB_DIR / "atesleme_noktalari_v3.csv")
        ip = ign_df[ign_df["point_id"] == pid].iloc[0]
        ax.scatter([ip["x_5253"]], [ip["y_5253"]], c="cyan", s=90, marker="*", edgecolor="black", zorder=9, label=f"Ateşleme ({pid})")

        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)
        ax.set_title(f"{pid} ({row['mahalle']}) — İzokronlar (15/30/60/120 dk)\nLTBJ_P95 / yüksek yakıt / kuru nem", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Doğu (m, EPSG:5253)")
        ax.set_ylabel("Kuzey (m, EPSG:5253)")
        ax.legend(loc="lower right", fontsize=8)
        plt.tight_layout()
        out_png = FIG_DIR / f"mtt_deneme_izokron_{pid}.png"
        plt.savefig(out_png, dpi=150)
        plt.close(fig)
        print(f"  İzokron PNG kaydedildi: {out_png}")


def expand_sensitivity_matrix(main_df: pd.DataFrame, sens_df: pd.DataFrame) -> pd.DataFrame:
    """56 duyarlılık koşusunu gündüz/LTBJ_P95/yuksek/kuru tabanına göre tam satırlara açar."""
    base = main_df[
        (main_df["period"] == "Gunduz")
        & (main_df["wind_source"] == "LTBJ_P95")
        & (main_df["fuel_set"] == "yuksek")
        & (main_df["moisture_level"] == "kuru")
    ].set_index("point_id")
    rows = []
    for _, sr in sens_df.iterrows():
        pid = str(sr["point_id"])
        b = base.loc[pid].to_dict()
        b["point_id"] = pid
        b["run_id"] = str(sr["sens_id"])
        b["sensitivity_case"] = str(sr["sensitivity_case"])
        b["neighbors"] = int(sr["neighbors"])
        b["forest_waf"] = float(sr["forest_waf"])
        b["wind_from_deg"] = float(sr["wind_from_deg"])
        b["wind_limit"] = str(sr["wind_limit"])
        rows.append(b)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, default=TAB_DIR / "mtt_kosu_matrisi_v3.csv")
    parser.add_argument("--sens-matrix", type=Path, default=TAB_DIR / "mtt_duyarlilik_matrisi_v3.csv")
    parser.add_argument("--horizon", type=float, default=720.0, help="Zaman ufku (dk, varsayılan 720)")
    parser.add_argument("--trial", action="store_true", help="4.5c 16 deneme koşusu")
    parser.add_argument("--full-e", action="store_true", help="4.6 tam matris (384 ana + 56 duyarlılık, _e çıktıları)")
    args = parser.parse_args()

    mat_df = pd.read_csv(args.matrix)
    ign_df = pd.read_csv(TAB_DIR / "atesleme_noktalari_v3.csv")

    if args.trial:
        sub_df = mat_df[
            mat_df["point_id"].isin(["YK_S1_2", "KY_S1_2"]) & (mat_df["period"] == "Gunduz")
        ].copy()
        out_sum = TAB_DIR / "mtt_deneme_ozet.csv"
        out_rt = TAB_DIR / "mtt_deneme_rota_varis.csv"
        r_dir = RASTER_OUT_DIR / "deneme"
        t_all0 = time.perf_counter()
        run_batch(sub_df, ign_df, out_sum, out_rt, r_dir, horizon_min=args.horizon)
        print(f"\nDENEME TOPLAM SÜRE ({len(sub_df)} koşu): {time.perf_counter() - t_all0:.2f} sn")
        run_trial_checks_and_plots(out_sum)
    elif args.full_e:
        main_e = mat_df.copy()
        main_e["sensitivity_case"] = "ana"
        sens_df = pd.read_csv(args.sens_matrix)
        sens_e = expand_sensitivity_matrix(mat_df, sens_df)
        all_e = pd.concat([main_e, sens_e], ignore_index=True)
        t_all0 = time.perf_counter()
        run_batch(
            all_e, ign_df,
            TAB_DIR / "mtt_ozet_e.csv",
            TAB_DIR / "mtt_rota_varis_e.csv",
            RASTER_OUT_DIR / "tam_e",
            horizon_min=args.horizon,
        )
        print(f"\n4.6 TAM MATRİS TOPLAM SÜRE ({len(all_e)} koşu): {time.perf_counter() - t_all0:.2f} sn")
    else:
        run_batch(
            mat_df, ign_df,
            TAB_DIR / "mtt_kosu_ozet.csv",
            TAB_DIR / "mtt_kosu_rota_varis.csv",
            RASTER_OUT_DIR / "tam",
            horizon_min=args.horizon,
        )


if __name__ == "__main__":
    main()
