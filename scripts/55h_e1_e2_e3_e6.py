"""GOREV 55 (3. kisim) - E1, E2, E3, E6:
- E6: Buca x=518000 bati siniri tanisi
- E1: Menderes (272681) ve Seferihisar (272706) ayri ve birlikte -> dogrulama_menderes_ayri.csv
- E2: Buca Olduruk (OSM 38.356419, 27.229169) 1 km 25 nokta + EFFIS kuzey yarisi ~1 km izgara duyarliligi -> dogrulama_buca_cikis_duyarlilik.csv
- E3: FIRMS uydu gecis araliklari, gozlenen/model oranindan k alt siniri, zamanli kapsama egrileri -> dogrulama_zaman_olcegi.csv
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import geometry_mask
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_GEO = ROOT / "data" / "processed" / "dogrulama_2025"
OUT_TBL = ROOT / "outputs" / "tables"

_spec32 = importlib.util.spec_from_file_location("m32", ROOT / "scripts" / "32_yakakoy_tani_ve_carpan_k.py")
m32 = importlib.util.module_from_spec(_spec32)
assert _spec32.loader is not None
_spec32.loader.exec_module(m32)

_spec34 = importlib.util.spec_from_file_location("m34", ROOT / "scripts" / "34_yakakoy_sekil_ve_47_stres.py")
m34 = importlib.util.module_from_spec(_spec34)
assert _spec34.loader is not None
_spec34.loader.exec_module(m34)

_spec55d = importlib.util.spec_from_file_location("m55d", ROOT / "scripts" / "55d_hazirlik_ve_maliyet.py")
m55d = importlib.util.module_from_spec(_spec55d)
assert _spec55d.loader is not None
_spec55d.loader.exec_module(m55d)

_spec55e = importlib.util.spec_from_file_location("m55e", ROOT / "scripts" / "55e_baslangic_ve_kiyas.py")
m55e = importlib.util.module_from_file_location(_spec55e) if False else importlib.util.module_from_spec(_spec55e)
assert _spec55e.loader is not None
_spec55e.loader.exec_module(m55e)


def check_e6_west_edge(ctx_buca: dict, mr: pd.Series) -> None:
    tr, (rows, cols) = ctx_buca["transform"], ctx_buca["shape"]
    pts = pd.read_csv(OUT_TBL / "dogrulama_cikis_noktalari_buca2025.csv")
    pr = pts[pts["id"] == "buca2025_ign_4"].iloc[0]
    wm, dm = m55d.vector_mean_wind(OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00", 24)
    g = m34.build_custom_graph(ctx_buca, "dusuk", mr, wm, dm, 1.5, use_slope=True)
    ts = dijkstra(csgraph=g, directed=True, indices=[int(pr["row"]) * cols + int(pr["col"])], min_only=True).reshape((rows, cols)) / 2.0
    m = np.isfinite(ts) & (ts <= 1440.0)
    print("\n=== E6 BUCA BATI SINIRI (x~518000) TANISI ===")
    # Check min_x along y=4239000..4244000
    for y_chk in [4244000, 4243000, 4242000, 4241000, 4240000, 4239000]:
        r_idx = int((y_chk - tr.f) / tr.e)
        cols_m = np.where(m[r_idx])[0]
        if len(cols_m):
            xmin = tr.c + (cols_m.min() + 0.5) * tr.a
            xmax = tr.c + (cols_m.max() + 0.5) * tr.a
            # Fuel just west of xmin (5 pixels)
            f_west = ctx_buca["fuels"]["dusuk"][r_idx, max(0, cols_m.min() - 5):cols_m.min()].tolist()
            print(f"  y={y_chk}: mod_x=[{xmin:.0f}, {xmax:.0f}], hemen batisindaki 5 px yakit={f_west}")


def run_e1(mr: pd.Series) -> None:
    ctx = m55e.load_ctx("menderes2025")
    tr, (rows, cols) = ctx["transform"], ctx["shape"]
    eff = gpd.read_file(OUT_GEO / "effis_menderes_seferihisar2025.gpkg").to_crs("EPSG:5253")
    g_mend = eff[eff["id"] == "272681"].geometry.iloc[0]
    g_sef = eff[eff["id"] == "272706"].geometry.iloc[0]
    g_all = eff.geometry.union_all()

    m_mend = ~geometry_mask([g_mend], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
    m_sef = ~geometry_mask([g_sef], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
    m_all = ~geometry_mask([g_all], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)

    wm, dm = m55d.vector_mean_wind(OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00", 24)
    csr_g = m34.build_custom_graph(ctx, "dusuk", mr, wm, dm, 1.00, use_slope=True)

    # E1a: Menderes 272681 (9 nokta mevcut)
    pts_m = pd.read_csv(OUT_TBL / "dogrulama_cikis_noktalari_menderes2025.csv")
    ign_m = [int(r.row) * cols + int(r.col) for r in pts_m.itertuples(index=False)]
    t_m_all = dijkstra(csgraph=csr_g, directed=True, indices=ign_m, min_only=False)

    # E1b: Seferihisar 272706 ilk FIRMS (38.1826, 26.8651, 14:54 TRT) + 8 nokta (500 m)
    pts_s = m55d.sample_ignition_points("seferihisar2025", ctx, 38.1826, 26.8651, 500.0, 8, include_nearest=True, seed=42)
    ign_s = [int(r.row) * cols + int(r.col) for r in pts_s.itertuples(index=False)]
    t_s_all = dijkstra(csgraph=csr_g, directed=True, indices=ign_s, min_only=False)

    out_rows = []
    T_min = 72 * 60.0
    for tag, t_arrs, pts_df, obs_m, t_offset in [
        ("E1a_Yalniz_Menderes_272681", t_m_all, pts_m, m_mend, 0.0),
        ("E1b_Yalniz_Seferihisar_272706", t_s_all, pts_s, m_sef, 100.0),
    ]:
        ocx, ocy, oang, _ = m32._shape_metrics(obs_m, tr)
        for i in range(len(pts_df)):
            ts = t_arrs[i].reshape((rows, cols)) / 1.5 + t_offset
            mod_m = np.isfinite(ts) & (ts <= T_min)
            met = m55e.compute_metrics(mod_m, obs_m, tr, ocx, ocy, oang)
            out_rows.append({"senaryo": tag, "ign_id": pts_df.iloc[i]["id"], "T_saat": 72, "waf": 1.0, "k": 1.5, **met})

    # E1c: Birlikte (Menderes t=0 + Seferihisar t=100 dk) -> birlesik poligona karsi
    ocx, ocy, oang, _ = m32._shape_metrics(m_all, tr)
    for i in range(min(len(pts_m), len(pts_s))):
        ts_m = t_m_all[i].reshape((rows, cols)) / 1.5
        ts_s = t_s_all[i].reshape((rows, cols)) / 1.5 + 100.0
        ts_c = np.minimum(ts_m, ts_s)
        mod_m = np.isfinite(ts_c) & (ts_c <= T_min)
        met = m55e.compute_metrics(mod_m, m_all, tr, ocx, ocy, oang)
        out_rows.append({"senaryo": "E1c_Birlikte_2_Cikis", "ign_id": f"pair_{i}", "T_saat": 72, "waf": 1.0, "k": 1.5, **met})

    df = pd.DataFrame(out_rows)
    df.to_csv(OUT_TBL / "dogrulama_menderes_ayri.csv", index=False)
    print("\n=== E1 MENDERES - SEFERIHISAR AYRIMI (T=72s, waf=1.0, k=1.5) ===")
    for sen, grp in df.groupby("senaryo", sort=False):
        print(f"  {sen} (n={len(grp)}): area_ratio={grp['area_ratio'].median():.3f} [{grp['area_ratio'].min():.3f}-{grp['area_ratio'].max():.3f}], "
              f"Dice={grp['dice'].median():.3f} [{grp['dice'].min():.3f}-{grp['dice'].max():.3f}], "
              f"Prec={grp['precision'].median():.3f}, Rec={grp['recall'].median():.3f}")


def run_e2(ctx_buca: dict, mr: pd.Series) -> pd.DataFrame:
    tr, (rows, cols) = ctx_buca["transform"], ctx_buca["shape"]
    eff = gpd.read_file(OUT_GEO / "effis_buca2025.gpkg").to_crs("EPSG:5253")
    eff_u = eff.geometry.union_all()
    obs_m = ~geometry_mask([eff_u], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
    ocx, ocy, oang, _ = m32._shape_metrics(obs_m, tr)
    wm, dm = m55d.vector_mean_wind(OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00", 24)
    firms_df = m55e.prepare_firms_points(OUT_TBL / "firms_buca2025.csv", "2025-07-03 16:00:00", tr, (rows, cols))

    # 1) Olduruk (OSM Nominatim: 38.3564190, 27.2291686) -> 1 km yaricaptan 25 nokta
    pts_old = m55d.sample_ignition_points("buca2025_olduruk", ctx_buca, 38.3564190, 27.2291686, 1000.0, 25, include_nearest=False, seed=42)

    # 2) EFFIS kuzey yarisi ~1 km aralikli izgara noktalari
    bnds = eff_u.bounds
    y_mid = 0.5 * (bnds[1] + bnds[3])
    xs_g = np.arange(bnds[0] + 200.0, bnds[2], 1000.0)
    ys_g = np.arange(y_mid, bnds[3], 1000.0)
    grid_pts = []
    bmask = ctx_buca["burn_mask"]
    gid = 0
    for yg in ys_g:
        for xg in xs_g:
            pt = gpd.points_from_xy([xg], [yg])[0]
            if eff_u.contains(pt):
                c = int((xg - tr.c) / tr.a)
                r = int((yg - tr.f) / tr.e)
                if 0 <= r < rows and 0 <= c < cols and bmask[r, c]:
                    grid_pts.append({"grup": "EFFIS_Kuzey_1km", "id": f"kuzey_g_{gid}", "row": r, "col": c, "x_5253": tr.c + (c + 0.5) * tr.a, "y_5253": tr.f + (r + 0.5) * tr.e})
                    gid += 1

    pts_old["grup"] = "Olduruk_OSM_1km"
    all_pts = pd.concat([pts_old[["grup", "id", "row", "col", "x_5253", "y_5253"]], pd.DataFrame(grid_pts)], ignore_index=True)

    csr_g = m34.build_custom_graph(ctx_buca, "dusuk", mr, wm, dm, 1.00, use_slope=True)
    ign_nodes = [int(r.row) * cols + int(r.col) for r in all_pts.itertuples(index=False)]
    t_all = dijkstra(csgraph=csr_g, directed=True, indices=ign_nodes, min_only=False)

    out = []
    T_min = 24 * 60.0
    for i, r in all_pts.iterrows():
        ts = t_all[i].reshape((rows, cols)) / 1.5
        mod_m = np.isfinite(ts) & (ts <= T_min)
        met = m55e.compute_metrics(mod_m, obs_m, tr, ocx, ocy, oang, ts, firms_df, T_min)
        out.append({"grup": r["grup"], "id": r["id"], "x_5253": r["x_5253"], "y_5253": r["y_5253"], **met})

    df_out = pd.DataFrame(out)
    df_out.to_csv(OUT_TBL / "dogrulama_buca_cikis_duyarlilik.csv", index=False)
    print("\n=== E2 BUCA CIKIS DUYARLILIGI (T=24s, waf=1.0, k=1.5) ===")
    for grp_name, gdf in df_out.groupby("grup", sort=False):
        print(f"  {grp_name} (n={len(gdf)}): Dice={gdf['dice'].median():.3f} [{gdf['dice'].min():.3f}-{gdf['dice'].max():.3f}], "
              f"area_ratio={gdf['area_ratio'].median():.3f} [{gdf['area_ratio'].min():.3f}-{gdf['area_ratio'].max():.3f}]")
    top3 = df_out.sort_values("dice", ascending=False).head(3)
    print("  En yuksek Dice 3 nokta:\n", top3[["grup", "id", "x_5253", "y_5253", "dice", "area_ratio"]].to_string(index=False))
    return pts_old


def run_e3(ctx_buca: dict, ctx_mend: dict, mr: pd.Series, pts_old: pd.DataFrame) -> None:
    ks = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    rows_out = []

    events = [
        ("Buca 2025", ctx_buca, OUT_GEO / "effis_buca2025.gpkg", None, OUT_TBL / "firms_buca2025.csv", OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00:00", pts_old),
        ("Menderes_272681", ctx_mend, OUT_GEO / "effis_menderes_seferihisar2025.gpkg", "272681", OUT_TBL / "firms_menderes_seferihisar2025.csv", OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00:00", pd.read_csv(OUT_TBL / "dogrulama_cikis_noktalari_menderes2025.csv")),
    ]

    for lbl, ctx, eff_p, pid, f_csv, w_csv, t0_str, pts in events:
        tr, (rows, cols) = ctx["transform"], ctx["shape"]
        eff = gpd.read_file(eff_p).to_crs("EPSG:5253")
        if pid is not None:
            eff = eff[eff["id"] == pid].copy()
        eff_u = eff.geometry.union_all()

        firms_df = m55e.prepare_firms_points(f_csv, t0_str, tr, (rows, cols))
        # Eger Menderes_272681 ise yalnizca 272681 icindeki FIRMS
        if pid is not None:
            fg = gpd.GeoSeries.from_xy(firms_df["x_5253"], firms_df["y_5253"], crs="EPSG:5253")
            firms_df = firms_df[fg.within(eff_u).values].copy()

        # (i) Uydu gecis araliklari
        passes = firms_df.groupby(["dt_trt", "product", "daynight"], as_index=False).agg(n=("frp", "count"), t_obs_min=("t_obs_min", "first")).sort_values("dt_trt")
        passes["gap_prev_h"] = passes["dt_trt"].diff().dt.total_seconds() / 3600.0
        print(f"\n=== E3 ({lbl}) UYDU GECISLERI (n_firms={len(firms_df)}) ===")
        print(passes.to_string(index=False))

        wm, dm = m55d.vector_mean_wind(w_csv, t0_str[:16], 24)
        csr_g = m34.build_custom_graph(ctx, "dusuk", mr, wm, dm, 1.00, use_slope=True)
        ign_nodes = [int(r.row) * cols + int(r.col) for r in pts.itertuples(index=False)]
        t_all = dijkstra(csgraph=csr_g, directed=True, indices=ign_nodes, min_only=False)

        # (ii) k_implied = t_model_k1 / t_obs_min (medyan nokta uzerinden veya tum noktalar medyani)
        rr_f = firms_df["row"].to_numpy()
        cc_f = firms_df["col"].to_numpy()
        t_obs = firms_df["t_obs_min"].to_numpy()

        k_meds = []
        for i in range(len(ign_nodes)):
            t_k1 = t_all[i].reshape((rows, cols))[rr_f, cc_f]
            ok = np.isfinite(t_k1) & (t_obs > 0)
            if np.any(ok):
                k_imp = t_k1[ok] / t_obs[ok]
                k_meds.append(float(np.median(k_imp)))
        print(f"  k_alt_sinir (t_model_k1 / t_obs_min) cikis noktalari medyani: {np.median(k_meds):.3f} [{np.min(k_meds):.3f}-{np.max(k_meds):.3f}]")

        # (iii) Zamanli kapsama egrileri: her gecis aninda t_model_k1 / k <= t_pass
        for _, prow in passes.iterrows():
            tp = float(prow["t_obs_min"])
            cum_mask = firms_df["t_obs_min"].to_numpy() <= tp + 1e-6
            n_cum = int(cum_mask.sum())
            rr_c = rr_f[cum_mask]
            cc_c = cc_f[cum_mask]
            for k in ks:
                covs = []
                for i in range(len(ign_nodes)):
                    ts = t_all[i].reshape((rows, cols)) / k
                    cov = float(np.mean(np.isfinite(ts[rr_c, cc_c]) & (ts[rr_c, cc_c] <= tp)))
                    covs.append(cov)
                rows_out.append({
                    "olay": lbl,
                    "dt_trt": str(prow["dt_trt"]),
                    "product": prow["product"],
                    "t_obs_min": tp,
                    "n_firms_kum": n_cum,
                    "k": k,
                    "kapsama_med": float(np.median(covs)),
                    "kapsama_min": float(np.min(covs)),
                    "kapsama_max": float(np.max(covs)),
                    "k_alt_sinir_med": float(np.median(k_meds)),
                    "k_alt_sinir_min": float(np.min(k_meds)),
                    "k_alt_sinir_max": float(np.max(k_meds)),
                })

    pd.DataFrame(rows_out).to_csv(OUT_TBL / "dogrulama_zaman_olcegi.csv", index=False)
    print("\nSaved dogrulama_zaman_olcegi.csv")


def main() -> None:
    v3 = pd.read_csv(OUT_TBL / "mtt_kosu_matrisi_v3.csv")
    mr = v3[(v3["mahalle"] == "Zafer") & (v3["period"] == "Gunduz") & (v3["moisture_level"] == "tipik")].iloc[0]
    ctx_buca = m55e.load_ctx("buca2025")
    ctx_mend = m55e.load_ctx("menderes2025")

    check_e6_west_edge(ctx_buca, mr)
    run_e1(mr)
    pts_old = run_e2(ctx_buca, mr)
    run_e3(ctx_buca, ctx_mend, mr, pts_old)


if __name__ == "__main__":
    main()
