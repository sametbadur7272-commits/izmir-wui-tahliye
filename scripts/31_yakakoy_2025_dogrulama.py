"""4.9-Task 2 & 3: Yakaköy 27 Haziran 2025 doğrulama kontrolleri, K=5 aday nokta,
ERA5 olay rüzgârı MTT koşuları (20 koşu) + dairesel referans (5 koşu) ve IoU(T)/Dice(T)/POD(T)/FAR(T) eğrileri.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import geometry_mask
from scipy.ndimage import binary_dilation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.mtt import _build_directed_edges, compute_elliptical_spread
from src.rothermel import FUEL_MODELS

TAB_DIR = ROOT / "outputs" / "tables"
VAL_DIR = ROOT / "data" / "processed" / "validation_2025"

_spec22 = importlib.util.spec_from_file_location("m22", ROOT / "scripts" / "22_mtt_kosu.py")
m22 = importlib.util.module_from_spec(_spec22)
assert _spec22.loader is not None
_spec22.loader.exec_module(m22)


def main() -> None:
    t0 = time.perf_counter()

    # 2c) Rüzgâr yön konvansiyonu testi (kuzeyden esen 0° rüzgâr -> güneye yayılım)
    ep_test = compute_elliptical_spread(
        FUEL_MODELS["TU5"], 0.04, 0.07, 0.09, 0.30, 0.60,
        midflame_wind_kmh=5.0, wind_from_deg=0.0, slope_tan=0.0, aspect_downslope_deg=0.0,
    )
    print(f"=== 2c) RÜZGÂR YÖN TESTİ (wind_from_deg=0.0) ===")
    print(f"  theta_head_rad={ep_test.theta_head_rad:.4f} rad ({math.degrees(ep_test.theta_head_rad):.1f} deg; 180 deg = Güney)")

    # 2d) 20 m MTT ızgarası EFFIS kapsamı
    ctx = m22.prepare_area_context("bornova_yakakoy")
    tr, (rows, cols) = ctx["transform"], ctx["shape"]
    grid_poly = shapely.box(*ctx["bounds"])
    eff_gdf = gpd.read_file(VAL_DIR / "effis_yakakoy_2025.geojson")
    eff_union = eff_gdf.geometry.union_all()
    eff_ha = float(eff_union.area) / 1e4
    in_ha = float(eff_union.intersection(grid_poly).area) / 1e4
    out_ha = float(eff_union.difference(grid_poly).area) / 1e4
    print(f"\n=== 2d) EFFIS KAPSAM KONTROLÜ ===")
    print(f"  EFFIS toplam={eff_ha:.2f} ha | 20m MTT ızgarası içi={in_ha:.2f} ha | ızgara dışı={out_ha:.2f} ha")

    # 2b) K=5 aday ateşleme noktası seçimi (IoU'ya bakmadan; EFFIS içi, yanabilir, arayüz/kuzey/MODIS)
    bmask = ctx["burn_by_set"]["dusuk"]
    eff_mask = ~geometry_mask([eff_union], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
    cand_mask = eff_mask & bmask
    urban_mask = ctx["fuels"]["dusuk"] == 91
    urban_adj = binary_dilation(urban_mask, iterations=2)  # <=40 m yerleşim komşuluğu

    cr, cc = np.where(cand_mask)
    cx = tr.c + (cc + 0.5) * tr.a
    cy = tr.f + (cr + 0.5) * tr.e
    is_urb_adj = urban_adj[cr, cc]

    # 5 belirleyici geometrik/arayüz adayı:
    # 1: EFFIS içi en kuzey yanabilir piksel (rüzgâr üstü ucu)
    # 2: EFFIS içi yerleşim komşusu en kuzey piksel (arayüz)
    # 3: EFFIS içi en batı yanabilir piksel (MODIS batı tespitlerine yakın arayüz)
    # 4: EFFIS içi merkez-kuzey yanabilir piksel (MODIS 38.4947, 27.3267 yakını)
    # 5: EFFIS içi güney-merkez yerleşim/yol arayüzü
    picked = []
    # P1: en kuzey
    i1 = int(np.argmax(cy))
    picked.append(("YK25_P1_kuzey_ucu", int(cr[i1]), int(cc[i1]), float(cx[i1]), float(cy[i1]), "EFFIS kuzey (rüzgâr-üstü) ucu"))

    # P2: yerleşim komşusu (yoksa en kuzey-batı)
    idx_ua = np.where(is_urb_adj)[0]
    if len(idx_ua) > 0:
        i2 = idx_ua[int(np.argmax(cy[idx_ua]))]
        rat2 = "EFFIS içi yerleşim (91 NB1) <=40 m komşuluğu"
    else:
        i2 = int(np.argmin(cx - cy))
        rat2 = "EFFIS kuzey-batı kenarı"
    picked.append(("YK25_P2_arayuz", int(cr[i2]), int(cc[i2]), float(cx[i2]), float(cy[i2]), rat2))

    # P3: batı kenarı (>=200 m ayrık)
    d_p12 = np.minimum(np.hypot(cx - picked[0][3], cy - picked[0][4]), np.hypot(cx - picked[1][3], cy - picked[1][4]))
    ok3 = np.where(d_p12 >= 200.0)[0]
    i3 = ok3[int(np.argmin(cx[ok3]))]
    picked.append(("YK25_P3_bati_modis", int(cr[i3]), int(cc[i3]), float(cx[i3]), float(cy[i3]), "EFFIS batı kenarı / MODIS kümesi"))

    # P4: merkez-kuzey (>=200 m ayrık)
    med_x, med_y = float(np.median(cx)), float(np.percentile(cy, 70))
    d_all = np.min(np.vstack([np.hypot(cx - p[3], cy - p[4]) for p in picked]), axis=0)
    ok4 = np.where(d_all >= 200.0)[0]
    i4 = ok4[int(np.argmin(np.hypot(cx[ok4] - med_x, cy[ok4] - med_y)))]
    picked.append(("YK25_P4_merkez_kuzey", int(cr[i4]), int(cc[i4]), float(cx[i4]), float(cy[i4]), "EFFIS merkez-kuzey / MODIS 38.495N yakını"))

    # P5: doğu-merkez (>=200 m ayrık)
    d_all = np.min(np.vstack([np.hypot(cx - p[3], cy - p[4]) for p in picked]), axis=0)
    ok5 = np.where(d_all >= 200.0)[0]
    i5 = ok5[int(np.argmax(cx[ok5]))]
    picked.append(("YK25_P5_dogu_modis", int(cr[i5]), int(cc[i5]), float(cx[i5]), float(cy[i5]), "EFFIS doğu kenarı / MODIS 27.334E yakını"))

    pts_df = pd.DataFrame(picked, columns=["point_id", "row", "col", "x_5253", "y_5253", "gerekce"])
    pts_df.to_csv(VAL_DIR / "yakakoy_2025_aday_noktalar.csv", index=False)
    print("\n=== 2b) K=5 ADAY ATEŞLEME NOKTASI ===")
    print(pts_df.to_string(index=False))

    # 3) ERA5 2025-06-27 12:00-20:00 TRT ortalama rüzgârı
    era_df = pd.read_csv(VAL_DIR / "era5_yakakoy_20250627.csv")
    # 12:00-20:00 TRT = satır indeksleri 9..17 (09:00-17:00 UTC)
    win = era_df.iloc[9:18]
    u_mean = float(win["u10"].mean())
    v_mean = float(win["v10"].mean())
    spd_mean_kmh = float(win["u10_kmh"].mean())
    dir_mean_deg = (math.degrees(math.atan2(-u_mean, -v_mean))) % 360.0
    print(f"\n=== 3a) OLAY GÜNÜ ERA5 RÜZGÂRI (12:00-20:00 TRT ORT.) ===")
    print(f"  u10_kmh={spd_mean_kmh:.2f} km/sa, wind_from_deg={dir_mean_deg:.1f}° (KKD)")

    # Gözlenen maskeler: EFFIS + dNBR >= 0.10 ve >= 0.27
    with rasterio.open(VAL_DIR / "dnbr_yakakoy_2025_20m.tif") as ds:
        dnbr = ds.read(1)
    obs_masks = {
        "EFFIS": eff_mask & bmask,
        "dNBR_0.10": bmask & (dnbr >= 0.10),
        "dNBR_0.27": bmask & (dnbr >= 0.27),
    }

    # Nem parametreleri (Gündüz tipik / kuru, mtt_kosu_matrisi_v3.csv Yakaköy'den)
    v3 = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_v3.csv")
    yk_moist = v3[(v3["mahalle"] == "Yakaköy") & (v3["period"] == "Gunduz")][["moisture_level", "mc1_pct", "mc10_pct", "mc100_pct", "m_herb_pct", "m_wood_pct"]].drop_duplicates().set_index("moisture_level")

    T_list = list(range(60, 721, 60))
    eval_rows = []

    # 20 MTT koşusu (5 nokta x 2 yakıt x 2 nem)
    for fset in ["dusuk", "yuksek"]:
        for mlvl in ["tipik", "kuru"]:
            mr = yk_moist.loc[mlvl]
            rcfg = {
                "fuel_set": fset, "u10_kmh": spd_mean_kmh, "wind_from_deg": dir_mean_deg,
                "mc1_pct": mr["mc1_pct"], "mc10_pct": mr["mc10_pct"], "mc100_pct": mr["mc100_pct"],
                "m_herb_pct": mr["m_herb_pct"], "m_wood_pct": mr["m_wood_pct"],
                "forest_waf": 0.15, "neighbors": 32, "wind_limit": "none",
            }
            csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)
            for pr in pts_df.itertuples(index=False):
                ign_node = int(pr.row) * cols + int(pr.col)
                t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[ign_node], min_only=True).reshape((rows, cols))
                for T in T_list:
                    mod_m = np.isfinite(t_arr) & (t_arr <= float(T))
                    for obs_name, obs_m in obs_masks.items():
                        inter = int(np.sum(mod_m & obs_m))
                        union = int(np.sum(mod_m | obs_m))
                        n_mod, n_obs = int(np.sum(mod_m)), int(np.sum(obs_m))
                        eval_rows.append({
                            "model": f"MTT_{fset}_{mlvl}", "point_id": pr.point_id,
                            "obs": obs_name, "T_dk": T,
                            "mod_ha": n_mod * 0.04, "obs_ha": n_obs * 0.04,
                            "IoU": inter / union if union else 0.0,
                            "Dice": (2.0 * inter) / (n_mod + n_obs) if (n_mod + n_obs) else 0.0,
                            "POD": inter / n_obs if n_obs else 0.0,
                            "FAR": (n_mod - inter) / n_mod if n_mod else 0.0,
                        })

    # 5 dairesel referans koşusu (rüzgârsız U=0, eğimsiz slope=0, düşük yakıt tipik nem baz ROS)
    ros_circ = np.zeros((rows, cols), dtype=np.float64)
    th_zero = np.zeros((rows, cols), dtype=np.float64)
    ec_zero = np.zeros((rows, cols), dtype=np.float64)
    mr_t = yk_moist.loc["tipik"]
    for code, mname in m22.CODE_TO_MODEL.items():
        msk = (ctx["fuels"]["dusuk"] == code) & ctx["valid_dem"]
        if np.any(msk):
            ep0 = compute_elliptical_spread(
                FUEL_MODELS[mname], mr_t["mc1_pct"] / 100.0, mr_t["mc10_pct"] / 100.0, mr_t["mc100_pct"] / 100.0,
                mr_t["m_herb_pct"] / 100.0, mr_t["m_wood_pct"] / 100.0,
                midflame_wind_kmh=0.0, wind_from_deg=0.0, slope_tan=0.0, aspect_downslope_deg=0.0,
            )
            ros_circ[msk] = ep0.ros_head_mmin
    s_i, d_i, w_i = _build_directed_edges(ros_circ, th_zero, ec_zero, 20.0, 32)
    csr_circ = csr_matrix((w_i, (s_i, d_i)), shape=(rows * cols, rows * cols))
    for pr in pts_df.itertuples(index=False):
        ign_node = int(pr.row) * cols + int(pr.col)
        t_arr = dijkstra(csgraph=csr_circ, directed=True, indices=[ign_node], min_only=True).reshape((rows, cols))
        for T in T_list:
            mod_m = np.isfinite(t_arr) & (t_arr <= float(T))
            for obs_name, obs_m in obs_masks.items():
                inter = int(np.sum(mod_m & obs_m))
                union = int(np.sum(mod_m | obs_m))
                n_mod, n_obs = int(np.sum(mod_m)), int(np.sum(obs_m))
                eval_rows.append({
                    "model": "Ref_Dairesel_U0_S0", "point_id": pr.point_id,
                    "obs": obs_name, "T_dk": T,
                    "mod_ha": n_mod * 0.04, "obs_ha": n_obs * 0.04,
                    "IoU": inter / union if union else 0.0,
                    "Dice": (2.0 * inter) / (n_mod + n_obs) if (n_mod + n_obs) else 0.0,
                    "POD": inter / n_obs if n_obs else 0.0,
                    "FAR": (n_mod - inter) / n_mod if n_mod else 0.0,
                })

    ev_df = pd.DataFrame(eval_rows)
    ev_df.to_csv(TAB_DIR / "yakakoy_2025_dogrulama_detay_j.csv", index=False)

    # Dağılım özeti (5 nokta üzerinden medyan / min / maks — en iyi seçilmez)
    agg = ev_df.groupby(["model", "obs", "T_dk"], as_index=False).agg(
        mod_ha_med=("mod_ha", "median"),
        IoU_med=("IoU", "median"), IoU_min=("IoU", "min"), IoU_maks=("IoU", "max"),
        Dice_med=("Dice", "median"), POD_med=("POD", "median"), FAR_med=("FAR", "median"),
    ).round(3)
    agg.to_csv(TAB_DIR / "yakakoy_2025_dogrulama_ozet_j.csv", index=False)

    print("\n=== 3b) EFFIS İÇİN T=60..720 EĞRİSİ (5 NOKTA MEDYAN [MIN–MAKS]) ===")
    for mod in ["MTT_dusuk_tipik", "MTT_yuksek_kuru", "Ref_Dairesel_U0_S0"]:
        sub = agg[(agg["model"] == mod) & (agg["obs"] == "EFFIS")]
        print(f"\n--- {mod} vs EFFIS ---")
        print(sub[["T_dk", "mod_ha_med", "IoU_med", "IoU_min", "IoU_maks", "Dice_med", "POD_med", "FAR_med"]].to_string(index=False))

    # MODIS 16:00 TRT (13:00 UTC) tespitleri: 6 MODIS noktası (yaklaşık T=180 dk [13:06 start] ve T=240 dk [12:00 start])
    modis_pts = [
        (38.4814, 27.3364), (38.4793, 27.3103), (38.4942, 27.3343),
        (38.4921, 27.3090), (38.4947, 27.3267), (38.4929, 27.3013),
    ]
    mgdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy([p[1] for p in modis_pts], [p[0] for p in modis_pts]), crs="EPSG:4326").to_crs("EPSG:5253")
    # MODIS 1 km piksel eşdeğeri: 500 m yarıçaplı tampon
    modis_buf = mgdf.geometry.buffer(500.0).union_all()
    print("\n=== 3c) MODIS 16:00 TRT (6 TESPİT, 500 m TAMPON) ZAMAN KARŞILAŞTIRMASI ===")
    for fset, mlvl in [("dusuk", "tipik"), ("yuksek", "kuru")]:
        mr = yk_moist.loc[mlvl]
        rcfg = {
            "fuel_set": fset, "u10_kmh": spd_mean_kmh, "wind_from_deg": dir_mean_deg,
            "mc1_pct": mr["mc1_pct"], "mc10_pct": mr["mc10_pct"], "mc100_pct": mr["mc100_pct"],
            "m_herb_pct": mr["m_herb_pct"], "m_wood_pct": mr["m_wood_pct"],
            "forest_waf": 0.15, "neighbors": 32, "wind_limit": "none",
        }
        csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)
        for T_chk, lbl_t in [(180, "T=180dk (13:06 baslangic varsayimi)"), (240, "T=240dk (12:00 baslangic varsayimi)")]:
            hits = []
            for pr in pts_df.itertuples(index=False):
                t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[int(pr.row) * cols + int(pr.col)], min_only=True).reshape((rows, cols))
                mod_m = np.isfinite(t_arr) & (t_arr <= float(T_chk))
                mr_c, mc_c = np.where(mod_m)
                if len(mr_c) == 0:
                    hits.append(0)
                else:
                    m_pts = shapely.points(tr.c + (mc_c + 0.5) * tr.a, tr.f + (mr_c + 0.5) * tr.e)
                    mod_in_buf = np.any(shapely.contains(modis_buf, m_pts))
                    # Kaç MODIS 500 m tamponu model alanıyla kesişiyor
                    cnt_m = sum(1 for g_m in mgdf.geometry.buffer(500.0) if np.any(shapely.contains(g_m, m_pts)))
                    hits.append(cnt_m)
            print(f"  {fset}/{mlvl} | {lbl_t}: 5 noktada yakalanan MODIS tamponu (medyan/min/maks) = {np.median(hits):.1f} / {min(hits)} / {max(hits)} (toplam 6)")

    print(f"\n4.9 YAKAKÖY TOPLAM SÜRE: {time.perf_counter() - t0:.2f} sn")


if __name__ == "__main__":
    main()
