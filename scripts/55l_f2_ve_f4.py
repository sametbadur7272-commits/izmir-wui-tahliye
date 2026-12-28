"""GOREV 55 (4. kisim) - F2 & F4:
- F2: Buca (Kuzey 8 nokta & Olduruk 25 nokta) ve Menderes 272681 (9 nokta) icin
  (a) sabit ortalama ruzgar, (b) saatlik, (c) saatlik x2, (d) saatlik x3 (waf=1.0)
  ile FIRMS tabanli k alt siniri ve sacilim grafigi.
- F4: Buca ve Menderes-Seferihisar dNBR>0.27 kopuk yamalarin ana EFFIS poligonuna
  mesafe (m), alan (ha), ruzgar yonu konumu, ilk FIRMS zamani ve dagilim ozeti.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_GEO = ROOT / "data" / "processed" / "dogrulama_2025"
OUT_TBL = ROOT / "outputs" / "tables"
OUT_FIG = ROOT / "outputs" / "figures"

_spec34 = importlib.util.spec_from_file_location("m34", ROOT / "scripts" / "34_yakakoy_sekil_ve_47_stres.py")
m34 = importlib.util.module_from_spec(_spec34)
assert _spec34.loader is not None
_spec34.loader.exec_module(m34)

_spec55d = importlib.util.spec_from_file_location("m55d", ROOT / "scripts" / "55d_hazirlik_ve_maliyet.py")
m55d = importlib.util.module_from_spec(_spec55d)
assert _spec55d.loader is not None
_spec55d.loader.exec_module(m55d)

_spec55e = importlib.util.spec_from_file_location("m55e", ROOT / "scripts" / "55e_baslangic_ve_kiyas.py")
m55e = importlib.util.module_from_spec(_spec55e)
assert _spec55e.loader is not None
_spec55e.loader.exec_module(m55e)


def run_hourly_k1(
    ctx: dict,
    mr: pd.Series,
    phases: list[tuple[float, float, float]],
    ign_nodes: list[int],
    wind_mult: float,
) -> np.ndarray:
    """k=1, waf=1.0 ile saatlik ruzgar fazlari boyunca tum cikis noktalari icin varis suresi (n_pts x n_nodes)."""
    rows, cols = ctx["shape"]
    n_nodes = rows * cols
    n_pts = len(ign_nodes)
    t_cums = np.full((n_pts, n_nodes), np.inf, dtype=np.float64)
    for i, ign in enumerate(ign_nodes):
        t_cums[i, ign] = 0.0

    # Tum noktalari kapsayan tum saatler boyunca ilerle (maks t_obs icin 24h / 38h)
    # Not: k=1 model suresi t_obs'tan buyuk olabilecegi icin k=1 ile sinirlama yok:
    # Her fazin sonunda o ana kadar ulasilan dugumler degil, sadece aktif saatte ruzgar degisir.
    # Ancak t_obs icinde k=1 ile ilerlerken t_cum > t_end olan yerlere de bir sonraki saatte gidilir.
    # Burada her saatlik fazda, o ana kadar ulasilan frontier'dan 1 saatlik ruzgarla yayilim yapiyoruz;
    # 24h/38h sonrasinda ise son saatin ruzgariyla tum kalan hucrelere ulasiyoruz ki t_model(k=1) sonlu olsun.
    t_elapsed = 0.0
    for idx_p, (dt_min, u10, wdir) in enumerate(phases):
        csr_g = m34.build_custom_graph(ctx, "dusuk", mr, u10 * wind_mult, wdir, 1.00, use_slope=True)
        coo = csr_g.tocoo()
        br, bc, bd = coo.row.astype(np.int32), coo.col.astype(np.int32), coo.data
        is_last = (idx_p == len(phases) - 1)
        t_end = t_elapsed + dt_min

        for i in range(n_pts):
            tc = t_cums[i]
            frontier = np.where(np.isfinite(tc) & (tc <= t_elapsed + 1e-9))[0]
            if len(frontier) == 0:
                continue
            sup_src = np.full(len(frontier), n_nodes, dtype=np.int32)
            aug = csr_matrix(
                (np.concatenate([bd, tc[frontier]]), (np.concatenate([br, sup_src]), np.concatenate([bc, frontier.astype(np.int32)]))),
                shape=(n_nodes + 1, n_nodes + 1),
            )
            t_new = dijkstra(csgraph=aug, directed=True, indices=[n_nodes], min_only=True)[:n_nodes]
            if is_last:
                upd = np.isfinite(t_new) & (t_new < tc)
            else:
                upd = np.isfinite(t_new) & (t_new <= t_end) & (t_new < tc)
            tc[upd] = t_new[upd]
        t_elapsed = t_end

    return t_cums


def run_f2(mr: pd.Series) -> None:
    t0 = time.perf_counter()
    ctx_buca = m55e.load_ctx("buca2025")
    tr_b, (rb, cb) = ctx_buca["transform"], ctx_buca["shape"]
    duy = pd.read_csv(OUT_TBL / "dogrulama_buca_cikis_duyarlilik.csv")
    pts_b_kuz = duy[duy["grup"] == "EFFIS_Kuzey_1km"].copy()
    pts_b_kuz["col"] = np.floor((pts_b_kuz["x_5253"] - tr_b.c) / tr_b.a).astype(int)
    pts_b_kuz["row"] = np.floor((pts_b_kuz["y_5253"] - tr_b.f) / tr_b.e).astype(int)
    pts_b_old = pd.read_csv(OUT_TBL / "dogrulama_cikis_noktalari_buca2025_olduruk.csv")
    firms_b = m55e.prepare_firms_points(OUT_TBL / "firms_buca2025.csv", "2025-07-03 16:00:00", tr_b, (rb, cb))

    ctx_mend = m55e.load_ctx("menderes2025")
    tr_m, (rm, cm) = ctx_mend["transform"], ctx_mend["shape"]
    pts_m = pd.read_csv(OUT_TBL / "dogrulama_cikis_noktalari_menderes2025.csv")
    firms_m = m55e.prepare_firms_points(OUT_TBL / "firms_menderes_seferihisar2025.csv", "2025-06-29 13:00:00", tr_m, (rm, cm))
    eff_m = gpd.read_file(OUT_GEO / "effis_menderes_seferihisar2025.gpkg").to_crs("EPSG:5253")
    g_m272681 = eff_m[eff_m["id"] == "272681"].geometry.iloc[0]
    fg_m = gpd.GeoSeries.from_xy(firms_m["x_5253"], firms_m["y_5253"], crs="EPSG:5253")
    firms_m = firms_m[fg_m.within(g_m272681).values].copy()

    def hourly_phases(csv_p: Path, start: str, nh: int):
        df = pd.read_csv(csv_p)
        df["dt"] = pd.to_datetime(df["time"])
        w = df[df["dt"] >= pd.Timestamp(start)].head(nh)
        return [(60.0, float(r["wind_speed_10m"]), float(r["wind_direction_10m"])) for _, r in w.iterrows()]

    ph_b = hourly_phases(OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00", 24)
    ph_m = hourly_phases(OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00", 38)
    wb, db = m55d.vector_mean_wind(OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00", 24)
    wm, dm = m55d.vector_mean_wind(OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00", 24)

    rows_out = []
    scatter_pts = []

    datasets = [
        ("Buca_Kuzey_8", ctx_buca, pts_b_kuz, firms_b, wb, db, ph_b),
        ("Buca_Olduruk_25", ctx_buca, pts_b_old, firms_b, wb, db, ph_b),
        ("Menderes_272681", ctx_mend, pts_m, firms_m, wm, dm, ph_m),
    ]

    for lbl, ctx, pts, fdf, w0, d0, ph in datasets:
        tr, (rows, cols) = ctx["transform"], ctx["shape"]
        ign_nodes = [int(r.row) * cols + int(r.col) for r in pts.itertuples(index=False)]
        rr_f = fdf["row"].to_numpy()
        cc_f = fdf["col"].to_numpy()
        t_obs = fdf["t_obs_min"].to_numpy()

        # (a) Sabit ortalama
        csr_c = m34.build_custom_graph(ctx, "dusuk", mr, w0, d0, 1.00, use_slope=True)
        t_const = dijkstra(csgraph=csr_c, directed=True, indices=ign_nodes, min_only=False)

        conds = [
            ("a_Sabit_ort", t_const),
            ("b_Saatlik_x1", run_hourly_k1(ctx, mr, ph, ign_nodes, 1.0)),
            ("c_Saatlik_x2", run_hourly_k1(ctx, mr, ph, ign_nodes, 2.0)),
            ("d_Saatlik_x3", run_hourly_k1(ctx, mr, ph, ign_nodes, 3.0)),
        ]
        for cname, t_mat in conds:
            k_meds = []
            t_mod_per_firms = []
            for i in range(len(ign_nodes)):
                tk1 = t_mat[i].reshape((rows, cols))[rr_f, cc_f]
                t_mod_per_firms.append(tk1)
                ok = np.isfinite(tk1) & (t_obs > 0)
                if np.any(ok):
                    k_meds.append(float(np.median(tk1[ok] / t_obs[ok])))
            rows_out.append({
                "olay": lbl,
                "ruzgar_kosulu": cname,
                "n_nokta": len(ign_nodes),
                "n_firms": len(fdf),
                "k_alt_medyan": float(np.median(k_meds)),
                "k_alt_min": float(np.min(k_meds)),
                "k_alt_max": float(np.max(k_meds)),
            })
            if lbl in ("Buca_Kuzey_8", "Menderes_272681"):
                med_t_mod = np.nanmedian(np.vstack(t_mod_per_firms), axis=0)
                for to_m, tm_m in zip(t_obs, med_t_mod):
                    scatter_pts.append({"olay": lbl, "kosul": cname, "t_obs_h": to_m / 60.0, "t_mod_h": tm_m / 60.0})

    df_res = pd.DataFrame(rows_out)
    df_res.to_csv(OUT_TBL / "dogrulama_f2_zaman_ruzgar.csv", index=False)
    print(f"\n=== F2 ZAMAN OLCEGI & RUZGAR (sure={time.perf_counter()-t0:.1f}s) ===")
    print(df_res.to_string(index=False))

    # F2 Sacilim grafigi
    sdf = pd.DataFrame(scatter_pts)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=200)
    colors_c = {"a_Sabit_ort": "#7f7f7f", "b_Saatlik_x1": "#1f78b4", "c_Saatlik_x2": "#33a02c", "d_Saatlik_x3": "#e31a1c"}
    labels_c = {"a_Sabit_ort": "Sabit ort.", "b_Saatlik_x1": "Saatlik ×1", "c_Saatlik_x2": "Saatlik ×2", "d_Saatlik_x3": "Saatlik ×3"}

    for ax, olay in zip(axes, ["Buca_Kuzey_8", "Menderes_272681"]):
        sub = sdf[sdf["olay"] == olay]
        mx = float(sub["t_obs_h"].max())
        for cname in ["a_Sabit_ort", "b_Saatlik_x1", "c_Saatlik_x2", "d_Saatlik_x3"]:
            sc = sub[sub["kosul"] == cname]
            kmed = df_res[(df_res["olay"] == olay) & (df_res["ruzgar_kosulu"] == cname)]["k_alt_medyan"].iloc[0]
            ax.scatter(sc["t_obs_h"], sc["t_mod_h"], s=14, alpha=0.55, c=colors_c[cname], label=f"{labels_c[cname]} (k_alt={kmed:.2f})")
        xs = np.linspace(0, mx, 50)
        ax.plot(xs, xs, "k-", lw=1.5, label="k = 1 (t_mod = t_göz)")
        ax.set_xlabel("FIRMS gözlenen süre (saat)", fontsize=9)
        ax.set_ylabel("Model varış süresi (saat, k=1, waf=1.0)", fontsize=9)
        ax.set_title(olay, fontsize=10, fontweight="bold")
        ax.set_xlim(0, mx * 1.05)
        ax.set_ylim(0, min(float(sub["t_mod_h"].quantile(0.96)) * 1.1, mx * 4.5))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("F2: Rüzgâr Büyüdükçe FIRMS Tabanlı k Alt Sınırının Değişimi (waf = 1.0)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "dogrulama_firms_ruzgar_k.png", dpi=200)
    plt.close(fig)
    print("Saved dogrulama_firms_ruzgar_k.png")


def run_f4() -> None:
    rows_out = []
    # Ruzgar yonu: Buca to_deg = (354.7 + 180) % 360 = 174.7 deg (Guney); Menderes to_deg = (15.3 + 180) % 360 = 195.3 deg (GGD)
    events = [
        ("Buca 2025", OUT_GEO / "effis_buca2025.gpkg", None, OUT_GEO / "dnbr_buca2025.gpkg", OUT_TBL / "firms_buca2025.csv", "2025-07-03 16:00:00", 174.7),
        ("Menderes-Seferihisar 2025", OUT_GEO / "effis_menderes_seferihisar2025.gpkg", "272681", OUT_GEO / "dnbr_menderes_seferihisar2025.gpkg", OUT_TBL / "firms_menderes_seferihisar2025.csv", "2025-06-29 13:00:00", 195.3),
    ]

    for lbl, eff_p, main_id, dnbr_p, f_csv, t0_str, spread_deg in events:
        eff = gpd.read_file(eff_p).to_crs("EPSG:5253")
        main_poly = eff[eff["id"] == main_id].geometry.iloc[0] if main_id else eff.geometry.union_all()
        mc = main_poly.centroid

        dnbr = gpd.read_file(dnbr_p).to_crs("EPSG:5253")
        firms = pd.read_csv(f_csv)
        firms["dt_trt"] = pd.to_datetime(firms["datetime_trt"])
        firms = firms[firms["dt_trt"] >= pd.Timestamp(t0_str)].copy()
        fgdf = gpd.GeoDataFrame(firms, geometry=gpd.points_from_xy(firms["longitude"], firms["latitude"]), crs="EPSG:4326").to_crs("EPSG:5253")

        # Kopuk yamalar: ana EFFIS poligonuyla kesisimi olmayan dNBR>0.27 poligonlari
        detached = dnbr[~dnbr.intersects(main_poly)].copy()
        for idx, r in detached.iterrows():
            g = r.geometry
            dist_m = float(g.distance(main_poly))
            area_ha = float(g.area / 1e4)
            pc = g.centroid
            ang = (math.degrees(math.atan2(pc.x - mc.x, pc.y - mc.y))) % 360.0
            diff = abs(((ang - spread_deg + 180.0) % 360.0) - 180.0)
            if diff <= 60.0:
                pos = "ruzgar_alti"
            elif diff >= 120.0:
                pos = "ruzgar_ustu"
            else:
                pos = "yan"

            # Yamadaki (veya 375 m yaricaptaki) ilk FIRMS tespiti
            f_sub = fgdf[fgdf.distance(g) <= 375.0]
            first_firms = str(f_sub["dt_trt"].min()) if len(f_sub) else "yok"
            rows_out.append({
                "olay": lbl,
                "yama_tipi": "dNBR_kopuk_yama",
                "yama_id": f"patch_{idx}",
                "alan_ha": round(area_ha, 2),
                "ana_effis_mesafe_m": round(dist_m, 1),
                "konum_ruzgar": pos,
                "ilk_firms_trt": first_firms,
            })

        # Menderes'te Seferihisar (272706) poligonunu ayri kopuk yama olarak ekle
        if main_id == "272681":
            sef_poly = eff[eff["id"] == "272706"].geometry.iloc[0]
            sc = sef_poly.centroid
            ang = (math.degrees(math.atan2(sc.x - mc.x, sc.y - mc.y))) % 360.0
            diff = abs(((ang - spread_deg + 180.0) % 360.0) - 180.0)
            pos = "ruzgar_alti" if diff <= 60.0 else ("ruzgar_ustu" if diff >= 120.0 else "yan")
            rows_out.append({
                "olay": lbl,
                "yama_tipi": "EFFIS_272706_Seferihisar",
                "yama_id": "272706",
                "alan_ha": round(float(sef_poly.area / 1e4), 1),
                "ana_effis_mesafe_m": round(float(sef_poly.distance(main_poly)), 1),
                "konum_ruzgar": pos,
                "ilk_firms_trt": "2025-06-29 14:54:00 (+100 dk; merkez-merkez ~7.6-8.7 km)",
            })

    df_f4 = pd.DataFrame(rows_out)
    df_f4.to_csv(OUT_TBL / "dogrulama_f4_sicrama.csv", index=False)
    print("\n=== F4 SICRAMA MESAFE DAGILIMI (AMPIRIK, SINIRLI ORNEK) ===")
    for olay, grp in df_f4[df_f4["yama_tipi"] == "dNBR_kopuk_yama"].groupby("olay", sort=False):
        d = grp["ana_effis_mesafe_m"]
        ra_pct = 100.0 * (grp["konum_ruzgar"] == "ruzgar_alti").mean()
        print(f"  {olay}: n={len(grp)} kopuk yama, toplam={grp['alan_ha'].sum():.1f} ha | "
              f"mesafe medyan={d.median():.0f} m, P90={d.quantile(0.9):.0f} m, maks={d.max():.0f} m | "
              f"ruzgar_alti={ra_pct:.1f}% | FIRMS tespitli={(grp['ilk_firms_trt']!='yok').sum()}")
    sef_row = df_f4[df_f4["yama_tipi"] == "EFFIS_272706_Seferihisar"]
    if len(sef_row):
        print("  Seferihisar 272706:", sef_row.to_dict(orient="records")[0])


def main() -> None:
    v3 = pd.read_csv(OUT_TBL / "mtt_kosu_matrisi_v3.csv")
    mr = v3[(v3["mahalle"] == "Zafer") & (v3["period"] == "Gunduz") & (v3["moisture_level"] == "tipik")].iloc[0]
    run_f4()
    run_f2(mr)


if __name__ == "__main__":
    main()
