"""Bölüm A (Sayı Denetimi) ve Bölüm B (Zaman Damgalı Cephe Konumu: Buca & Yakaköy)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
VAL_DIR = ROOT / "data" / "processed" / "validation_2025"

_spec22 = importlib.util.spec_from_file_location("m22", ROOT / "scripts" / "22_mtt_kosu.py")
m22 = importlib.util.module_from_spec(_spec22)
assert _spec22.loader is not None
_spec22.loader.exec_module(m22)

_spec34 = importlib.util.spec_from_file_location("m34", ROOT / "scripts" / "34_yakakoy_sekil_ve_47_stres.py")
m34 = importlib.util.module_from_spec(_spec34)
assert _spec34.loader is not None
_spec34.loader.exec_module(m34)

_spec37 = importlib.util.spec_from_file_location("m37", ROOT / "scripts" / "37_buca_sinama_o.py")
m37 = importlib.util.module_from_spec(_spec37)
assert _spec37.loader is not None
_spec37.loader.exec_module(m37)


def section_a_audit() -> None:
    print("=== BÖLÜM A: EK P SAYI DENETİMİ (CSV'LERDEN YENİDEN HESAP) ===")
    # 1) 4-komşulu bağlı değil aday sayıları -> zaten 30_4conn_ve_zf_s1b_guncelle.py çıktısı: Zafer 7/19, Yıldızlar 15/36, Kaynaklar 0/1
    # 2) Konut 3979, nüfus 5948; Yakaköy 1397/1606, building=yes 1381
    nuf = pd.read_csv(TAB_DIR / "nufus_tabani_duyarlilik_h.csv")
    print("A2:", int(nuf["toplam_hane"].sum()), float(nuf["toplam_nufus"].sum()),
          "Yakaköy:", nuf[nuf["mahalle"] == "Yakaköy"][["toplam_hane", "toplam_nufus"]].to_dict(orient="records"))

    # 3) Ana matris t_uyari=30, t_prep=15
    oz_h = pd.read_csv(TAB_DIR / "waset_wrset_yeniden_yonlendirme_ozet_h.csv")
    r3015 = oz_h[(oz_h["t_uyari_min"] == 30) & (oz_h["t_prep_min"] == 15)].iloc[0]
    print("A3:", r3015[["tekyol_hane_kosul", "dyn_hane_kosul", "dyn_cikamadi_hane_kosul", "dyn_yolda_kesildi_hane_kosul",
                        "tekyol_ort_nufus_pct", "dyn_ort_nufus_pct", "ek_gecikme_medyan_dk", "ek_gecikme_p90_dk", "dyn_ge60_hane_kosul"]].to_dict())

    # 5) Yıldızlar köprü kenarı I136
    oz_i = pd.read_csv(TAB_DIR / "waset_wrset_s1b_nokta_i.csv")
    yl3 = oz_i[oz_i["point_id"] == "YL_S1B_3"].iloc[0]
    print("A5:", yl3[["t45_dyn_nufus_maks", "en_agir_kosu"]].to_dict())

    # 6) k stres tablosu S1B ve S5E, k=1,2,3, t0=45 ve 90
    st = pd.read_csv(TAB_DIR / "waset_wrset_ros_stres_m.csv")
    print("A6 (t0=45, 90):")
    print(st[st["t0_min"].isin([45, 90])].to_string(index=False))
    br = pd.read_csv(TAB_DIR / "yildizlar_kopru_stres_m.csv")
    print("A6b (köprü):")
    print(br.to_string(index=False))

    # 7) Yakaköy waf IoU ve ana eksen
    yk_g = pd.read_csv(TAB_DIR / "yakakoy_2025_waf_k_izgara_n.csv")
    print("A7 (Yakaköy waf k=1):")
    print(yk_g[yk_g["k"] == 1][["waf", "IoU_match", "ana_eksen_deg"]].to_string(index=False))

    # 8) Buca sınama özeti
    bc_o = pd.read_csv(TAB_DIR / "buca_2025_sinama_ozet_o.csv")
    print("A8 (Buca sınama):")
    print(bc_o[["waf", "kosul", "IoU_EFFIS_med", "IoU_dNBR_med", "eksen_fark_med", "rho_min_med", "nokta_3de3"]].to_string(index=False))


def _front_metrics_obs(pts_xy: list[tuple[float, float]], ign_xy: tuple[float, float]) -> tuple[float, float]:
    """(max_dist_km, convex_hull_ha) döndürür."""
    if not pts_xy:
        return 0.0, 0.0
    xs = np.array([p[0] for p in pts_xy])
    ys = np.array([p[1] for p in pts_xy])
    dmax = float(np.max(np.hypot(xs - ign_xy[0], ys - ign_xy[1]))) / 1000.0
    if len(pts_xy) >= 3:
        hull_ha = float(shapely.MultiPoint(pts_xy).convex_hull.area) / 1e4
    else:
        hull_ha = 0.0
    return dmax, hull_ha


def _front_metrics_mod(t_arr: np.ndarray, T_min: float, tr, ign_xy: tuple[float, float]) -> tuple[float, float]:
    rr, cc = np.where(np.isfinite(t_arr) & (t_arr <= T_min))
    if len(rr) == 0:
        return 0.0, 0.0
    xs = tr.c + (cc + 0.5) * tr.a
    ys = tr.f + (rr + 0.5) * tr.e
    dmax = float(np.max(np.hypot(xs - ign_xy[0], ys - ign_xy[1]))) / 1000.0
    if len(rr) >= 3:
        hull_ha = float(shapely.convex_hull(shapely.multipoints(np.column_stack([xs, ys]))).area) / 1e4
    else:
        hull_ha = len(rr) * 0.04
    return dmax, hull_ha


def section_b_front_timeseries() -> None:
    print("\n=== BÖLÜM B: ZAMAN DAMGALI CEPHE KONUMU (BUCA & YAKAKÖY, k=1) ===")
    v3 = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_v3.csv")

    # --- BUCA ---
    ctx_b = m22.prepare_area_context("buca")
    tr_b, (rb, cb) = ctx_b["transform"], ctx_b["shape"]
    pts_b = pd.read_csv(VAL_DIR / "buca_2025_aday_noktalar.csv")
    edf_b = pd.read_csv(VAL_DIR / "era5_buca_20250703_04.csv")
    day_df, ngt_df = edf_b.iloc[0:10], edf_b.iloc[10:21]
    u_day = float(day_df["u10_kmh"].mean())
    dir_day = (math.degrees(math.atan2(-float(day_df["u10"].mean()), -float(day_df["v10"].mean())))) % 360.0
    u_ngt = float(ngt_df["u10_kmh"].mean())
    dir_ngt = (math.degrees(math.atan2(-float(ngt_df["u10"].mean()), -float(ngt_df["v10"].mean())))) % 360.0

    bc_m = v3[v3["mahalle"] == "Zafer"][["period", "moisture_level", "mc1_pct", "mc10_pct", "mc100_pct", "m_herb_pct", "m_wood_pct"]].drop_duplicates().groupby(["period", "moisture_level"]).first()
    mr_d, mr_n = bc_m.loc[("Gunduz", "kuru")], bc_m.loc[("Gece", "kuru")]

    buca_t_arrs = {}
    for waf in [0.15, 1.00]:
        csr_d = m34.build_custom_graph(ctx_b, "yuksek", mr_d, u_day, dir_day, waf, use_slope=True)
        csr_n = m34.build_custom_graph(ctx_b, "yuksek", mr_n, u_ngt, dir_ngt, waf, use_slope=True)
        buca_t_arrs[waf] = [
            m37.two_phase_dijkstra(csr_d, csr_n, int(pr.row) * cb + int(pr.col), 360.0, (rb, cb))
            for pr in pts_b.itertuples(index=False)
        ]

    firms_b = pd.read_csv(VAL_DIR / "firms_buca_2025.csv")
    firms_b = firms_b[firms_b["in_effis"]].copy()
    fgdf = gpd.GeoDataFrame(firms_b, geometry=gpd.points_from_xy(firms_b["longitude"], firms_b["latitude"]), crs="EPSG:4326").to_crs("EPSG:5253")
    fgdf["trt_dt"] = pd.to_datetime(fgdf["trt"])
    pass_times = sorted(fgdf["trt_dt"].unique())

    b_rows = []
    for pt_time in pass_times:
        sub_det = fgdf[fgdf["trt_dt"] <= pt_time]
        det_xy = [(float(g.x), float(g.y)) for g in sub_det.geometry]
        obs_dists, obs_hulls = [], []
        for pr in pts_b.itertuples(index=False):
            dm, hh = _front_metrics_obs(det_xy, (float(pr.x_5253), float(pr.y_5253)))
            obs_dists.append(dm)
            obs_hulls.append(hh)
        obs_d_med = float(np.median(obs_dists))
        obs_h_med = float(np.median(obs_hulls))

        for start_hr in [12, 13, 14]:
            t_start = pd.Timestamp(f"2025-07-03 {start_hr:02d}:00:00")
            T_min = (pt_time - t_start).total_seconds() / 60.0
            row_d = {
                "olay": "Buca", "gecis_trt": pt_time.strftime("%m-%d %H:%M"),
                "baslangic_trt": f"07-03 {start_hr:02d}:00", "T_dk": int(round(T_min)),
                "n_tespit_kum": len(det_xy),
                "obs_maks_mesafe_km": round(obs_d_med, 2),
                "obs_zarf_ha": round(obs_h_med, 1),
            }
            for waf in [0.15, 1.00]:
                mds, mhs = [], []
                for pr, t_arr in zip(pts_b.itertuples(index=False), buca_t_arrs[waf]):
                    dm, hh = _front_metrics_mod(t_arr, T_min, tr_b, (float(pr.x_5253), float(pr.y_5253)))
                    mds.append(dm)
                    mhs.append(hh)
                row_d[f"mod_w{waf}_km"] = round(float(np.median(mds)), 2)
                row_d[f"mod_w{waf}_ha"] = round(float(np.median(mhs)), 1)
                row_d[f"k_gereken_w{waf}"] = round(obs_d_med / float(np.median(mds)), 2) if np.median(mds) > 0 else np.nan
            b_rows.append(row_d)

    # --- YAKAKÖY ---
    ctx_y = m22.prepare_area_context("bornova_yakakoy")
    tr_y, (ry, cy) = ctx_y["transform"], ctx_y["shape"]
    pts_y = pd.read_csv(VAL_DIR / "yakakoy_2025_aday_noktalar.csv")
    era_y = pd.read_csv(VAL_DIR / "era5_yakakoy_20250627.csv").iloc[9:18]
    u_yk = float(era_y["u10_kmh"].mean())
    dir_yk = (math.degrees(math.atan2(-float(era_y["u10"].mean()), -float(era_y["v10"].mean())))) % 360.0
    yk_m = v3[(v3["mahalle"] == "Yakaköy") & (v3["period"] == "Gunduz")][["moisture_level", "mc1_pct", "mc10_pct", "mc100_pct", "m_herb_pct", "m_wood_pct"]].drop_duplicates().set_index("moisture_level").loc["kuru"]

    yk_t_arrs = {}
    for waf in [0.15, 1.00]:
        csr_y = m34.build_custom_graph(ctx_y, "yuksek", yk_m, u_yk, dir_yk, waf, use_slope=True)
        yk_t_arrs[waf] = [
            dijkstra(csgraph=csr_y, directed=True, indices=[int(pr.row) * cy + int(pr.col)], min_only=True).reshape((ry, cy))
            for pr in pts_y.itertuples(index=False)
        ]

    modis_yk = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(
            [27.3364, 27.3103, 27.3343, 27.3090, 27.3267, 27.3013],
            [38.4814, 38.4793, 38.4942, 38.4921, 38.4947, 38.4929],
        ),
        crs="EPSG:4326",
    ).to_crs("EPSG:5253")
    det_yk_xy = [(float(g.x), float(g.y)) for g in modis_yk.geometry]
    yk_obs_d = float(np.median([_front_metrics_obs(det_yk_xy, (float(pr.x_5253), float(pr.y_5253)))[0] for pr in pts_y.itertuples(index=False)]))
    yk_obs_h = float(np.median([_front_metrics_obs(det_yk_xy, (float(pr.x_5253), float(pr.y_5253)))[1] for pr in pts_y.itertuples(index=False)]))

    y_rows = []
    for s_lbl, T_min in [("06-27 12:00", 240.0), ("06-27 13:06", 174.0)]:
        row_d = {
            "olay": "Yakaköy", "gecis_trt": "06-27 16:00",
            "baslangic_trt": s_lbl, "T_dk": int(T_min),
            "n_tespit_kum": 6, "obs_maks_mesafe_km": round(yk_obs_d, 2), "obs_zarf_ha": round(yk_obs_h, 1),
        }
        for waf in [0.15, 1.00]:
            mds, mhs = [], []
            for pr, t_arr in zip(pts_y.itertuples(index=False), yk_t_arrs[waf]):
                dm, hh = _front_metrics_mod(t_arr, T_min, tr_y, (float(pr.x_5253), float(pr.y_5253)))
                mds.append(dm)
                mhs.append(hh)
            row_d[f"mod_w{waf}_km"] = round(float(np.median(mds)), 2)
            row_d[f"mod_w{waf}_ha"] = round(float(np.median(mhs)), 1)
            row_d[f"k_gereken_w{waf}"] = round(yk_obs_d / float(np.median(mds)), 2) if np.median(mds) > 0 else np.nan
        y_rows.append(row_d)

    all_b = pd.DataFrame(b_rows + y_rows)
    all_b.to_csv(TAB_DIR / "cephe_zaman_serisi_p.csv", index=False)
    print(all_b[all_b["baslangic_trt"].isin(["07-03 13:00", "06-27 12:00", "06-27 13:06"])].to_string(index=False))

    # Çizgi grafik (Buca 13:00 TRT başlangıç için FIRMS vs waf=0.15 / waf=1.00)
    b13 = all_b[(all_b["olay"] == "Buca") & (all_b["baslangic_trt"] == "07-03 13:00")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
    for ax, col_obs, col_w15, col_w100, ylab in [
        (axes[0], "obs_maks_mesafe_km", "mod_w0.15_km", "mod_w1.0_km", "En uzak yayılma mesafesi (km)"),
        (axes[1], "obs_zarf_ha", "mod_w0.15_ha", "mod_w1.0_ha", "Dışbükey zarf alanı (ha)"),
    ]:
        ax.plot(b13["T_dk"], b13[col_obs], "ko-", linewidth=2, label="FIRMS Gözlenen")
        ax.plot(b13["T_dk"], b13[col_w15], "s--", color="#1f78b4", linewidth=1.6, label="Model waf=0.15 (k=1)")
        ax.plot(b13["T_dk"], b13[col_w100], "^-", color="#e31a1c", linewidth=1.6, label="Model waf=1.00 (k=1)")
        ax.set_xlabel("Geçen süre T (dk, 07-03 13:00 TRT başlangıç)")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.suptitle("Buca 2025 — Zaman Damgalı Cephe Konumu: FIRMS vs MTT (yuksek_kuru, k=1)", fontweight="bold")
    plt.tight_layout()
    out_png = FIG_DIR / "cephe_zaman_serisi_buca_p.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Grafik kaydedildi: {out_png}")


def main() -> None:
    section_a_audit()
    section_b_front_timeseries()


if __name__ == "__main__":
    main()
