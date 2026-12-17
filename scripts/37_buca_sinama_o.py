"""4.9-Sınama (_o): Buca 2-4 Temmuz 2025 bağımsız sınaması.
- Konfigürasyonlar: waf={0.15, 1.00} (k=1) x {yuksek_kuru, dusuk_tipik} + dairesel referans (U=0, S=0)
- 5 aday nokta (BC25_P1..P5), iki fazlı sabit ERA5 rüzgârı (gündüz ~18 km/sa 360 dk -> gece ~8 km/sa)
- Hedef alan: Buca 20 m MTT ızgarası içi EFFIS yanabilir alan (1342.76 ha) ve dNBR >= 0.10 (1294.44 ha)
- Kabul ölçütleri: src/buca_acceptance.py (sonuçlara göre değiştirilmez)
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
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.buca_acceptance import evaluate_buca_acceptance
from src.mtt import _build_directed_edges, compute_elliptical_spread
from src.rothermel import FUEL_MODELS

TAB_DIR = ROOT / "outputs" / "tables"
VAL_DIR = ROOT / "data" / "processed" / "validation_2025"

_spec22 = importlib.util.spec_from_file_location("m22", ROOT / "scripts" / "22_mtt_kosu.py")
m22 = importlib.util.module_from_spec(_spec22)
assert _spec22.loader is not None
_spec22.loader.exec_module(m22)

_spec32 = importlib.util.spec_from_file_location("m32", ROOT / "scripts" / "32_yakakoy_tani_ve_carpan_k.py")
m32 = importlib.util.module_from_spec(_spec32)
assert _spec32.loader is not None
_spec32.loader.exec_module(m32)

_spec34 = importlib.util.spec_from_file_location("m34", ROOT / "scripts" / "34_yakakoy_sekil_ve_47_stres.py")
m34 = importlib.util.module_from_spec(_spec34)
assert _spec34.loader is not None
_spec34.loader.exec_module(m34)


def two_phase_dijkstra(
    csr_day: csr_matrix,
    csr_night: csr_matrix,
    ign_node: int,
    t_switch: float,
    shape: tuple[int, int],
) -> np.ndarray:
    """t <= t_switch için csr_day, t > t_switch için csr_night üzerinden iki fazlı en kısa varış süresi."""
    rows, cols = shape
    n_nodes = rows * cols
    t_day = dijkstra(csgraph=csr_day, directed=True, indices=[ign_node], min_only=True)

    frontier = np.where(np.isfinite(t_day) & (t_day <= t_switch))[0]
    if len(frontier) == 0:
        return t_day.reshape((rows, cols))

    # Sanal süper kaynak düğümü (indeks n_nodes) -> frontier düğümlerine ağırlık = t_day[frontier]
    sup_src = np.full(len(frontier), n_nodes, dtype=np.int32)
    sup_dst = frontier.astype(np.int32)
    sup_w = t_day[frontier]

    n_coo = csr_night.tocoo()
    all_src = np.concatenate([n_coo.row.astype(np.int32), sup_src])
    all_dst = np.concatenate([n_coo.col.astype(np.int32), sup_dst])
    all_w = np.concatenate([n_coo.data, sup_w])
    aug = csr_matrix((all_w, (all_src, all_dst)), shape=(n_nodes + 1, n_nodes + 1))

    t_night_aug = dijkstra(csgraph=aug, directed=True, indices=[n_nodes], min_only=True)[:n_nodes]
    t_final = np.where(np.isfinite(t_day) & (t_day <= t_switch), t_day, t_night_aug)
    return t_final.reshape((rows, cols))


def main() -> None:
    t0 = time.perf_counter()
    ctx = m22.prepare_area_context("buca")
    tr, (rows, cols) = ctx["transform"], ctx["shape"]
    bmask = ctx["burn_by_set"]["dusuk"]

    # Hedef maskeler (ızgara içi EFFIS ve dNBR >= 0.10)
    eff_b = gpd.read_file(VAL_DIR / "effis_buca_2025.geojson")
    eff_u = eff_b.geometry.union_all()
    eff_mask = ~geometry_mask([eff_u], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
    eff_burn = eff_mask & bmask
    eff_ha = int(eff_burn.sum()) * 0.04
    eff_px = int(eff_burn.sum())
    eff_cx, eff_cy, eff_ang, eff_lw = m32._shape_metrics(eff_burn, tr)

    with rasterio.open(VAL_DIR / "dnbr_buca_2025_20m.tif") as ds:
        dnbr = ds.read(1)
    dnbr_mask = bmask & (dnbr >= 0.10)
    dnbr_px = int(dnbr_mask.sum())
    dnbr_cx, dnbr_cy, dnbr_ang, dnbr_lw = m32._shape_metrics(dnbr_mask, tr)

    print(f"=== BUCA HEDEF ALANLARI (20 m IZGARA İÇİ) ===")
    print(f"  EFFIS yanabilir: {eff_ha:.2f} ha ({eff_px} px), ana_eksen={eff_ang:.1f}°, L/W={eff_lw:.2f}")
    print(f"  dNBR >= 0.10:    {dnbr_px*0.04:.2f} ha ({dnbr_px} px), ana_eksen={dnbr_ang:.1f}°, L/W={dnbr_lw:.2f}")

    # ERA5 2025-07-03 12:00 - 07-04 12:00 TRT iki fazlı rüzgâr
    edf = pd.read_csv(VAL_DIR / "era5_buca_20250703_04.csv")
    # Gündüz fazı: 07-03 12:00..21:00 TRT (ilk 10 satır); Gece fazı: 07-03 22:00..07-04 08:00 TRT (10..20)
    day_df = edf.iloc[0:10]
    ngt_df = edf.iloc[10:21]
    u_day = float(day_df["u10_kmh"].mean())
    dir_day = (math.degrees(math.atan2(-float(day_df["u10"].mean()), -float(day_df["v10"].mean())))) % 360.0
    u_ngt = float(ngt_df["u10_kmh"].mean())
    dir_ngt = (math.degrees(math.atan2(-float(ngt_df["u10"].mean()), -float(ngt_df["v10"].mean())))) % 360.0
    T_SWITCH = 360.0  # 6 saat gündüz fazı sonrası gece fazı
    print(f"  ERA5 İki Faz: Gündüz={u_day:.2f} km/sa ({dir_day:.1f}°), Gece={u_ngt:.2f} km/sa ({dir_ngt:.1f}°), t_gecis={T_SWITCH:.0f} dk")

    # FIRMS tespitleri (EFFIS içi) ve ayak izi pikselleri
    firms = pd.read_csv(VAL_DIR / "firms_buca_2025.csv")
    firms_in = firms[firms["in_effis"]].copy().reset_index(drop=True)
    firms_in["trt_dt"] = pd.to_datetime(firms_in["trt"])
    t_ref0 = firms_in["trt_dt"].min()
    firms_in["obs_time_min"] = (firms_in["trt_dt"] - t_ref0).dt.total_seconds() / 60.0
    n_det = len(firms_in)
    n_time_cls = firms_in["obs_time_min"].nunique()
    tie_ratio = 1.0 - (n_time_cls / n_det)
    print(f"  FIRMS EFFIS içi tespit: n={n_det}, geçiş sınıfı={n_time_cls}, bağ oranı={tie_ratio:.3f}")

    fgdf = gpd.GeoDataFrame(
        firms_in,
        geometry=gpd.points_from_xy(firms_in["longitude"], firms_in["latitude"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:5253")
    det_buf_pixels = []
    for fr_row in fgdf.itertuples(index=False):
        rad = 500.0 if fr_row.product == "modis" else 187.5
        buf = fr_row.geometry.buffer(rad)
        b_mask = ~geometry_mask([buf], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
        rr, cc = np.where(b_mask & bmask)
        det_buf_pixels.append((rr, cc, float(fr_row.obs_time_min)))

    # Nem parametreleri (Buca Gündüz/Gece, mtt_kosu_matrisi_v3.csv)
    v3 = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_v3.csv")
    bc_m = v3[v3["mahalle"] == "Zafer"][["period", "moisture_level", "mc1_pct", "mc10_pct", "mc100_pct", "m_herb_pct", "m_wood_pct"]].drop_duplicates().groupby(["period", "moisture_level"]).first()

    pts_df = pd.read_csv(VAL_DIR / "buca_2025_aday_noktalar.csv")

    # 1) Dairesel referans (U=0, S=0, dusuk/tipik Gündüz)
    ros_circ = np.zeros((rows, cols), dtype=np.float64)
    th_z = np.zeros((rows, cols), dtype=np.float64)
    ec_z = np.zeros((rows, cols), dtype=np.float64)
    mr_dt = bc_m.loc[("Gunduz", "tipik")]
    for code, mname in m22.CODE_TO_MODEL.items():
        msk = (ctx["fuels"]["dusuk"] == code) & ctx["valid_dem"]
        if np.any(msk):
            ep0 = compute_elliptical_spread(
                FUEL_MODELS[mname], mr_dt["mc1_pct"] / 100.0, mr_dt["mc10_pct"] / 100.0, mr_dt["mc100_pct"] / 100.0,
                mr_dt["m_herb_pct"] / 100.0, mr_dt["m_wood_pct"] / 100.0,
                midflame_wind_kmh=0.0, wind_from_deg=0.0, slope_tan=0.0, aspect_downslope_deg=0.0,
            )
            ros_circ[msk] = ep0.ros_head_mmin
    s_i, d_i, w_i = _build_directed_edges(ros_circ, th_z, ec_z, 20.0, 32)
    csr_circ = csr_matrix((w_i, (s_i, d_i)), shape=(rows * cols, rows * cols))

    circ_rows = []
    for pr in pts_df.itertuples(index=False):
        t_arr = dijkstra(csgraph=csr_circ, directed=True, indices=[int(pr.row) * cols + int(pr.col)], min_only=True).reshape((rows, cols))
        fin_t = np.sort(t_arr[np.isfinite(t_arr)])
        tm_eff = float(fin_t[eff_px - 1])
        m_eff = np.isfinite(t_arr) & (t_arr <= tm_eff)
        iou_e, dice_e, pod_e, far_e = m32._iou_metrics(m_eff, eff_burn)
        _, _, ang_e, lw_e = m32._shape_metrics(m_eff, tr)

        tm_dn = float(fin_t[dnbr_px - 1])
        m_dn = np.isfinite(t_arr) & (t_arr <= tm_dn)
        iou_d, _, _, _ = m32._iou_metrics(m_dn, dnbr_mask)
        circ_rows.append({
            "point_id": pr.point_id, "IoU_EFFIS": iou_e, "Dice_EFFIS": dice_e,
            "POD_EFFIS": pod_e, "FAR_EFFIS": far_e, "ana_eksen": ang_e, "L_W": lw_e, "IoU_dNBR": iou_d,
        })
    circ_df = pd.DataFrame(circ_rows)
    circ_iou_med = float(circ_df["IoU_EFFIS"].median())
    circ_dnbr_med = float(circ_df["IoU_dNBR"].median())
    circ_df.to_csv(TAB_DIR / "buca_2025_dairesel_ref_o.csv", index=False)
    print(f"\n=== DAİRESEL REFERANS (U=0, S=0, 5 NOKTA MEDYAN) ===")
    print(f"  IoU_EFFIS medyan={circ_iou_med:.3f} | IoU_dNBR medyan={circ_dnbr_med:.3f} | L/W={circ_df['L_W'].median():.2f}")

    # 2) 4 konfigürasyon x 5 nokta = 20 iki fazlı MTT koşusu
    res_rows = []
    for waf in [0.15, 1.00]:
        for fset, mlvl in [("yuksek", "kuru"), ("dusuk", "tipik")]:
            mr_d = bc_m.loc[("Gunduz", mlvl)]
            mr_n = bc_m.loc[("Gece", mlvl)]
            csr_day = m34.build_custom_graph(ctx, fset, mr_d, u_day, dir_day, waf, use_slope=True)
            csr_ngt = m34.build_custom_graph(ctx, fset, mr_n, u_ngt, dir_ngt, waf, use_slope=True)

            for pr in pts_df.itertuples(index=False):
                ign_node = int(pr.row) * cols + int(pr.col)
                t_arr = two_phase_dijkstra(csr_day, csr_ngt, ign_node, T_SWITCH, (rows, cols))
                fin_t = np.sort(t_arr[np.isfinite(t_arr)])

                # EFFIS alan eşlemeli (1342.76 ha)
                tm_eff = float(fin_t[eff_px - 1])
                m_eff = np.isfinite(t_arr) & (t_arr <= tm_eff)
                iou_e, dice_e, pod_e, far_e = m32._iou_metrics(m_eff, eff_burn)
                _, _, ang_e, lw_e = m32._shape_metrics(m_eff, tr)

                # dNBR >= 0.10 alan eşlemeli (1294.44 ha)
                tm_dn = float(fin_t[dnbr_px - 1])
                m_dn = np.isfinite(t_arr) & (t_arr <= tm_dn)
                iou_d, dice_d, pod_d, far_d = m32._iou_metrics(m_dn, dnbr_mask)

                # FIRMS Spearman (min ve P10 tampon varışı)
                obs_t, mod_min_t, mod_p10_t = [], [], []
                for rr, cc, ot in det_buf_pixels:
                    vals = t_arr[rr, cc]
                    fin_v = vals[np.isfinite(vals)]
                    if len(fin_v) > 0:
                        obs_t.append(ot)
                        mod_min_t.append(float(np.min(fin_v)))
                        mod_p10_t.append(float(np.percentile(fin_v, 10)))
                rho_min = float(spearmanr(obs_t, mod_min_t).statistic) if len(obs_t) >= 5 else float("nan")
                rho_p10 = float(spearmanr(obs_t, mod_p10_t).statistic) if len(obs_t) >= 5 else float("nan")

                # Kabul ölçütleri (min tampon Spearman ile ve dNBR için de not)
                acc = evaluate_buca_acceptance(iou_e, circ_iou_med, ang_e, eff_ang, rho_min)
                res_rows.append({
                    "waf": waf, "kosul": f"{fset}_{mlvl}", "point_id": pr.point_id,
                    "T_match_EFFIS_dk": round(tm_eff, 1),
                    "IoU_EFFIS": round(iou_e, 3), "Dice_EFFIS": round(dice_e, 3),
                    "POD_EFFIS": round(pod_e, 3), "FAR_EFFIS": round(far_e, 3),
                    "ana_eksen_deg": round(ang_e, 1), "eksen_fark_deg": round(acc.axis_diff_deg, 1), "L_W": round(lw_e, 2),
                    "IoU_dNBR": round(iou_d, 3), "Dice_dNBR": round(dice_d, 3),
                    "rho_min": round(rho_min, 3), "rho_p10": round(rho_p10, 3),
                    "pass_iou": acc.pass_iou, "pass_axis": acc.pass_axis, "pass_rho": acc.pass_spearman,
                    "gecen_olcut": acc.passed_count,
                })

    df_o = pd.DataFrame(res_rows)
    df_o.to_csv(TAB_DIR / "buca_2025_sinama_detay_o.csv", index=False)

    print("\n=== BUCA SINAMA SONUÇLARI (KOMBINASYON x NOKTA, _o) ===")
    print(df_o[["waf", "kosul", "point_id", "IoU_EFFIS", "IoU_dNBR", "eksen_fark_deg", "L_W", "rho_min", "rho_p10", "pass_iou", "pass_axis", "pass_rho", "gecen_olcut"]].to_string(index=False))

    summ = df_o.groupby(["waf", "kosul"], as_index=False).agg(
        IoU_EFFIS_med=("IoU_EFFIS", "median"),
        IoU_dNBR_med=("IoU_dNBR", "median"),
        Dice_EFFIS_med=("Dice_EFFIS", "median"),
        POD_EFFIS_med=("POD_EFFIS", "median"),
        FAR_EFFIS_med=("FAR_EFFIS", "median"),
        eksen_fark_med=("eksen_fark_deg", "median"),
        L_W_med=("L_W", "median"),
        rho_min_med=("rho_min", "median"),
        rho_p10_med=("rho_p10", "median"),
        nokta_pass_iou=("pass_iou", "sum"),
        nokta_pass_axis=("pass_axis", "sum"),
        nokta_pass_rho=("pass_rho", "sum"),
        nokta_3de3=("gecen_olcut", lambda s: int((s == 3).sum())),
    ).round(3)
    summ.to_csv(TAB_DIR / "buca_2025_sinama_ozet_o.csv", index=False)
    print("\n=== BUCA SINAMA KOMBİNASYON ÖZETİ (_o) ===")
    print(summ.to_string(index=False))
    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t0:.2f} sn")


if __name__ == "__main__":
    main()
