"""GOREV 55 (2. kisim) - D1 saatlik ruzgar duyarliligi + D9 iki sekil:
1) outputs/figures/dogrulama_harita_iki_olay.png (200 dpi)
2) outputs/figures/dogrulama_dice_isi_haritasi.png (200 dpi)
3) outputs/tables/dogrulama_saatlik_ruzgar_farki.csv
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.features import geometry_mask
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_GEO = ROOT / "data" / "processed" / "dogrulama_2025"
OUT_TBL = ROOT / "outputs" / "tables"
OUT_FIG = ROOT / "outputs" / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)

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
m55e = importlib.util.module_from_spec(_spec55e)
assert _spec55e.loader is not None
_spec55e.loader.exec_module(m55e)


def multi_phase_dijkstra(
    ctx: dict,
    mr: pd.Series,
    wind_phases: list[tuple[float, float, float]],  # (dt_min, u10_kmh, dir_from_deg)
    ign_node: int,
    waf: float = 1.00,
    k: float = 1.5,
) -> np.ndarray:
    """Ardışık rüzgâr fazları boyunca sanal süper-kaynak düğümüyle en kısa varış süresi (dk)."""
    rows, cols = ctx["shape"]
    n_nodes = rows * cols
    t_cum = np.full(n_nodes, np.inf, dtype=np.float64)
    t_cum[ign_node] = 0.0
    t_elapsed = 0.0

    for idx_p, (dt_min, u10, wdir) in enumerate(wind_phases):
        csr_g = m34.build_custom_graph(ctx, "dusuk", mr, u10, wdir, waf, use_slope=True)
        # k olceklemesi: kenar surelerini k'ya bol
        csr_scaled = csr_g / float(k)

        t_end = t_elapsed + dt_min
        frontier = np.where(np.isfinite(t_cum) & (t_cum <= t_elapsed + 1e-9))[0]
        if len(frontier) == 0:
            break

        sup_src = np.full(len(frontier), n_nodes, dtype=np.int32)
        sup_dst = frontier.astype(np.int32)
        sup_w = t_cum[frontier]

        coo = csr_scaled.tocoo()
        all_src = np.concatenate([coo.row.astype(np.int32), sup_src])
        all_dst = np.concatenate([coo.col.astype(np.int32), sup_dst])
        all_w = np.concatenate([coo.data, sup_w])
        aug = csr_matrix((all_w, (all_src, all_dst)), shape=(n_nodes + 1, n_nodes + 1))

        t_new = dijkstra(csgraph=aug, directed=True, indices=[n_nodes], min_only=True)[:n_nodes]
        # Bu fazda [t_elapsed, t_end] icinde ulasilan yeni dugumleri guncelle
        reached_now = np.isfinite(t_new) & (t_new <= t_end) & (t_new < t_cum)
        t_cum[reached_now] = t_new[reached_now]
        t_elapsed = t_end

    return t_cum.reshape((rows, cols))


def wind_blocks(csv_path: Path, t_start: str, n_hours: int, block_h: int) -> list[tuple[float, float, float]]:
    df = pd.read_csv(csv_path)
    df["dt"] = pd.to_datetime(df["time"])
    w = df[df["dt"] >= pd.Timestamp(t_start)].head(n_hours).reset_index(drop=True)
    phases = []
    for i in range(0, len(w), block_h):
        sub = w.iloc[i:i + block_h]
        spd = sub["wind_speed_10m"].to_numpy(dtype=float)
        d_rad = np.radians(sub["wind_direction_10m"].to_numpy(dtype=float))
        u_m = float(np.mean(-spd * np.sin(d_rad)))
        v_m = float(np.mean(-spd * np.cos(d_rad)))
        wm = math.hypot(u_m, v_m)
        df_deg = (math.degrees(math.atan2(-u_m, -v_m))) % 360.0
        phases.append((len(sub) * 60.0, wm, df_deg))
    return phases


def run_hourly_sensitivity(mr: pd.Series) -> None:
    rows_out = []
    configs = [
        ("Buca 2025", "buca2025", OUT_GEO / "effis_buca2025.gpkg", OUT_TBL / "firms_buca2025.csv", OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00:00", 24, 1),
        ("Menderes-Seferihisar 2025", "menderes2025", OUT_GEO / "effis_menderes_seferihisar2025.gpkg", OUT_TBL / "firms_menderes_seferihisar2025.csv", OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00:00", 72, 3),
    ]
    for lbl, ekey, eff_p, f_csv, w_csv, t0_str, T_h, blk_h in configs:
        ctx = m55e.load_ctx(ekey)
        tr, (rows, cols) = ctx["transform"], ctx["shape"]
        eff = gpd.read_file(eff_p).to_crs("EPSG:5253")
        obs_mask = ~geometry_mask([eff.geometry.union_all()], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
        obs_cx, obs_cy, obs_ang, _ = m32._shape_metrics(obs_mask, tr)
        pts = pd.read_csv(OUT_TBL / f"dogrulama_cikis_noktalari_{ekey}.csv")
        firms_df = m55e.prepare_firms_points(f_csv, t0_str, tr, (rows, cols))

        # Temsili nokta: Buca icin baslangic T24h'ta medyan Dice'a en yakin nokta; Menderes icin ign_0
        base_df = pd.read_csv(OUT_TBL / "dogrulama_baslangic_metrikleri.csv")
        sub_b = base_df[(base_df["olay"] == lbl) & (base_df["model"] == f"MTT_T{T_h}h")].copy()
        med_d = sub_b["dice"].median()
        rep_id = str(sub_b.iloc[(sub_b["dice"] - med_d).abs().argmin()]["ign_id"]) if ekey == "buca2025" else "menderes2025_ign_0"
        pr = pts[pts["id"] == rep_id].iloc[0]
        ign_node = int(pr["row"]) * cols + int(pr["col"])

        # Sabit 24h ortalama ruzgar
        wm, dm = m55d.vector_mean_wind(w_csv, t0_str[:16], 24)
        csr_const = m34.build_custom_graph(ctx, "dusuk", mr, wm, dm, 1.00, use_slope=True)
        ts_const = dijkstra(csgraph=csr_const, directed=True, indices=[ign_node], min_only=True).reshape((rows, cols)) / 1.5
        m_const = m55e.compute_metrics(np.isfinite(ts_const) & (ts_const <= T_h * 60.0), obs_mask, tr, obs_cx, obs_cy, obs_ang, ts_const, firms_df, T_h * 60.0)
        rows_out.append({"olay": lbl, "ruzgar_tipi": "Sabit_24h_ort", "ign_id": rep_id, "T_saat": T_h, **m_const})

        # Zamanla degisen ruzgar (Buca 1h adim, Menderes 3h blok)
        phases = wind_blocks(w_csv, t0_str[:16], T_h, blk_h)
        ts_var = multi_phase_dijkstra(ctx, mr, phases, ign_node, waf=1.00, k=1.5)
        m_var = m55e.compute_metrics(np.isfinite(ts_var) & (ts_var <= T_h * 60.0), obs_mask, tr, obs_cx, obs_cy, obs_ang, ts_var, firms_df, T_h * 60.0)
        rows_out.append({"olay": lbl, "ruzgar_tipi": f"Saatlik_{blk_h}h_blok", "ign_id": rep_id, "T_saat": T_h, **m_var})

    df_out = pd.DataFrame(rows_out)
    df_out.to_csv(OUT_TBL / "dogrulama_saatlik_ruzgar_farki.csv", index=False)
    print("\n=== D1 ZAMANLA DEGISEN RUZGAR DUYARLILIGI (waf=1.00, k=1.5) ===")
    print(df_out[["olay", "ruzgar_tipi", "ign_id", "area_ratio", "dice", "jaccard", "spearman_rho"]].to_string(index=False))


def plot_maps(mr: pd.Series) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), dpi=200)
    grid_df = pd.read_csv(OUT_TBL / "dogrulama_izgara.csv")
    base_df = pd.read_csv(OUT_TBL / "dogrulama_baslangic_metrikleri.csv")

    panels = [
        ("Buca 2025", "buca2025", OUT_GEO / "effis_buca2025.gpkg", OUT_GEO / "dnbr_buca2025.gpkg", OUT_TBL / "firms_buca2025.csv", OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00:00", 24),
        ("Menderes-Seferihisar 2025", "menderes2025", OUT_GEO / "effis_menderes_seferihisar2025.gpkg", OUT_GEO / "dnbr_menderes_seferihisar2025.gpkg", OUT_TBL / "firms_menderes_seferihisar2025.csv", OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00:00", 72),
    ]

    for ax, (lbl, ekey, eff_p, dnbr_p, f_csv, w_csv, t0_str, T_h) in zip(axes, panels):
        ctx = m55e.load_ctx(ekey)
        tr, (rows, cols) = ctx["transform"], ctx["shape"]
        extent = [tr.c, tr.c + cols * tr.a, tr.f + rows * tr.e, tr.f]

        eff = gpd.read_file(eff_p).to_crs("EPSG:5253")
        dnbr = gpd.read_file(dnbr_p).to_crs("EPSG:5253")
        firms = m55e.prepare_firms_points(f_csv, t0_str, tr, (rows, cols))

        pts = pd.read_csv(OUT_TBL / f"dogrulama_cikis_noktalari_{ekey}.csv")
        sub_b = base_df[(base_df["olay"] == lbl) & (base_df["model"] == f"MTT_T{T_h}h")]
        med_d = sub_b["dice"].median()
        rep_id = str(sub_b.iloc[(sub_b["dice"] - med_d).abs().argmin()]["ign_id"]) if ekey == "buca2025" else "menderes2025_ign_0"
        pr = pts[pts["id"] == rep_id].iloc[0]
        ign_node = int(pr["row"]) * cols + int(pr["col"])

        wm, dm = m55d.vector_mean_wind(w_csv, t0_str[:16], 24)
        # Baslangic (1.00, 1.5)
        g_base = m34.build_custom_graph(ctx, "dusuk", mr, wm, dm, 1.00, use_slope=True)
        ts_base = dijkstra(csgraph=g_base, directed=True, indices=[ign_node], min_only=True).reshape((rows, cols)) / 1.5
        m_base = (np.isfinite(ts_base) & (ts_base <= T_h * 60.0)).astype(float)

        # Kalibre (en yuksek medyan Dice)
        sub_g = grid_df[grid_df["olay"] == lbl]
        best = sub_g.loc[sub_g["dice_med"].idxmax()]
        bwaf, bk = float(best["waf"]), float(best["k"])
        g_cal = m34.build_custom_graph(ctx, "dusuk", mr, wm, dm, bwaf, use_slope=True)
        ts_cal = dijkstra(csgraph=g_cal, directed=True, indices=[ign_node], min_only=True).reshape((rows, cols)) / bk
        m_cal = (np.isfinite(ts_cal) & (ts_cal <= T_h * 60.0)).astype(float)

        # Arka plan yanabilir/yanmaz
        ax.imshow(ctx["burn_mask"], extent=extent, origin="upper", cmap="Greys", alpha=0.15, vmin=0, vmax=2)
        # Modellenen alanlar
        ax.contour(np.flipud(m_base), levels=[0.5], extent=extent, colors=["#2b83ba"], linewidths=1.6, linestyles="--")
        ax.contourf(np.flipud(m_cal), levels=[0.5, 1.5], extent=extent, colors=["#4daf4a"], alpha=0.28)
        ax.contour(np.flipud(m_cal), levels=[0.5], extent=extent, colors=["#2ca25f"], linewidths=1.6)

        # dNBR > 0.27 ve EFFIS
        dnbr.plot(ax=ax, facecolor="#ff7f00", edgecolor="none", alpha=0.35)
        eff.boundary.plot(ax=ax, color="black", linewidth=1.8)
        ax.scatter(firms["x_5253"], firms["y_5253"], s=10, c="#e41a1c", alpha=0.75, zorder=5)
        ax.scatter([pr["x_5253"]], [pr["y_5253"]], s=110, marker="*", c="yellow", edgecolor="black", zorder=6)

        bnds = eff.total_bounds
        pad = 3500.0 if ekey == "menderes2025" else 2200.0
        ax.set_xlim(bnds[0] - pad, bnds[2] + pad)
        ax.set_ylim(bnds[1] - pad, bnds[3] + pad)
        ax.set_title(f"{lbl} (T={T_h} saat)\nBaşlangıç (1.0, 1.5) vs Kalibre ({bwaf}, {bk})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Doğu (m, EPSG:5253)", fontsize=8)
        ax.set_ylabel("Kuzey (m, EPSG:5253)", fontsize=8)
        ax.tick_params(labelsize=7)

    handles = [
        Line2D([0], [0], color="black", lw=1.8, label="EFFIS poligonu (birincil)"),
        Patch(facecolor="#ff7f00", alpha=0.4, label="Sentinel-2 dNBR > 0.27"),
        Line2D([0], [0], color="#2b83ba", lw=1.6, ls="--", label="Model başlangıç (1.0, 1.5)"),
        Patch(facecolor="#4daf4a", alpha=0.35, edgecolor="#2ca25f", label="Model kalibre (en iyi Dice)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e41a1c", markersize=6, label="FIRMS (EFFIS içi)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="yellow", markeredgecolor="black", markersize=10, label="Temsili çıkış noktası"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, fontsize=8, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    out_p = OUT_FIG / "dogrulama_harita_iki_olay.png"
    fig.savefig(out_p, dpi=200)
    plt.close(fig)
    print(f"Saved {out_p}")


def plot_heatmaps() -> None:
    gdf = pd.read_csv(OUT_TBL / "dogrulama_izgara.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=200)
    wafs = sorted(gdf["waf"].unique())
    ks = sorted(gdf["k"].unique())

    for ax, olay in zip(axes, ["Buca 2025", "Menderes-Seferihisar 2025"]):
        sub = gdf[gdf["olay"] == olay]
        piv_d = sub.pivot(index="waf", columns="k", values="dice_med").loc[wafs, ks]
        piv_a = sub.pivot(index="waf", columns="k", values="area_ratio_med").loc[wafs, ks]
        piv_ok = sub.pivot(index="waf", columns="k", values="alan_orani_08_125").loc[wafs, ks]

        im = ax.imshow(piv_d.values, cmap="YlGnBu", vmin=0.05, vmax=0.75, aspect="auto")
        ax.set_xticks(range(len(ks)), [str(x) for x in ks])
        ax.set_yticks(range(len(wafs)), [str(x) for x in wafs])
        ax.set_xlabel("ROS çarpanı k", fontsize=9)
        ax.set_ylabel("Orman rüzgâr azaltma faktörü (waf)", fontsize=9)
        T_h = int(sub["T_saat"].iloc[0])
        ax.set_title(f"{olay} (T={T_h} saat)\nMedyan Dice (kalın çerçeve: 0.8 ≤ alan oranı ≤ 1.25)", fontsize=9.5, fontweight="bold")

        best_val = piv_d.values.max()
        for i in range(len(wafs)):
            for j in range(len(ks)):
                val = piv_d.values[i, j]
                ar = piv_a.values[i, j]
                ok = bool(piv_ok.values[i, j])
                txt_col = "white" if val > 0.45 else "black"
                star = "★" if abs(val - best_val) < 1e-6 else ""
                ax.text(j, i, f"{val:.2f}{star}\n({ar:.2f}x)", ha="center", va="center", color=txt_col, fontsize=7.5)
                if ok:
                    rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#d95f02", linewidth=2.0)
                    ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.03)
    cbar.set_label("Medyan Sørensen (Dice)", fontsize=9)
    fig.suptitle("Kalibrasyon Izgarası: Dice Isı Haritası ve Alan Oranı Kontrolü", fontsize=11, fontweight="bold", y=0.98)
    out_p = OUT_FIG / "dogrulama_dice_isi_haritasi.png"
    fig.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}")


def main() -> None:
    v3 = pd.read_csv(OUT_TBL / "mtt_kosu_matrisi_v3.csv")
    mr = v3[(v3["mahalle"] == "Zafer") & (v3["period"] == "Gunduz") & (v3["moisture_level"] == "tipik")].iloc[0]

    plot_heatmaps()
    plot_maps(mr)
    run_hourly_sensitivity(mr)


if __name__ == "__main__":
    main()
