"""GOREV 55 (3. kisim) - E7 Sekilleri (200 dpi, Turkce etiketler):
1) dogrulama_firms_sacilim.png
2) dogrulama_zamanli_kapsama.png
3) dogrulama_dice_isi_genis.png
4) dogrulama_buca_cikis_duyarlilik.png
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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


def fig1_firms_scatter(mr: pd.Series) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=200)
    duy = pd.read_csv(OUT_TBL / "dogrulama_buca_cikis_duyarlilik.csv")
    pts_b = duy[duy["grup"] == "EFFIS_Kuzey_1km"].copy()
    pts_m = pd.read_csv(OUT_TBL / "dogrulama_cikis_noktalari_menderes2025.csv")

    configs = [
        ("Buca 2025 (Kuzey 1 km, n=8)", "buca2025", None, OUT_TBL / "firms_buca2025.csv", OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00:00", pts_b),
        ("Menderes 272681 (n=9)", "menderes2025", "272681", OUT_TBL / "firms_menderes_seferihisar2025.csv", OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00:00", pts_m),
    ]

    for ax, (lbl, ekey, pid, f_csv, w_csv, t0_str, pts) in zip(axes, configs):
        ctx = m55e.load_ctx(ekey)
        tr, (rows, cols) = ctx["transform"], ctx["shape"]
        if "row" not in pts.columns:
            pts["col"] = np.floor((pts["x_5253"] - tr.c) / tr.a).astype(int)
            pts["row"] = np.floor((pts["y_5253"] - tr.f) / tr.e).astype(int)
        firms_df = m55e.prepare_firms_points(f_csv, t0_str, tr, (rows, cols))
        if pid is not None:
            eff = gpd.read_file(OUT_GEO / "effis_menderes_seferihisar2025.gpkg").to_crs("EPSG:5253")
            g_u = eff[eff["id"] == pid].geometry.iloc[0]
            fg = gpd.GeoSeries.from_xy(firms_df["x_5253"], firms_df["y_5253"], crs="EPSG:5253")
            firms_df = firms_df[fg.within(g_u).values].copy()

        wm, dm = m55d.vector_mean_wind(w_csv, t0_str[:16], 24)
        csr_g = m34.build_custom_graph(ctx, "dusuk", mr, wm, dm, 1.00, use_slope=True)
        ign_nodes = [int(r.row) * cols + int(r.col) for r in pts.itertuples(index=False)]
        t_all = dijkstra(csgraph=csr_g, directed=True, indices=ign_nodes, min_only=False)

        rr_f, cc_f = firms_df["row"].to_numpy(), firms_df["col"].to_numpy()
        t_mat = np.vstack([t_all[i].reshape((rows, cols))[rr_f, cc_f] for i in range(len(ign_nodes))])
        t_mod_med_h = np.nanmedian(t_mat, axis=0) / 60.0
        t_obs_h = firms_df["t_obs_min"].to_numpy() / 60.0

        ok = np.isfinite(t_mod_med_h)
        ax.scatter(t_obs_h[ok], t_mod_med_h[ok], s=18, alpha=0.65, c="#1f78b4", edgecolor="none")
        mx = max(float(t_obs_h[ok].max()), 25.0)
        xs = np.linspace(0, mx, 100)
        for k_ref, ls, col in [(1.0, "-", "black"), (2.0, "--", "#33a02c"), (4.0, ":", "#e31a1c")]:
            ax.plot(xs, xs * k_ref, ls=ls, c=col, lw=1.4, label=f"k = {k_ref:.0f} (t_mod = {k_ref:.0f}×t_göz)")
        ax.set_xlabel("FIRMS gözlenen süre (saat, t_tespit − t_çıkış)", fontsize=9)
        ax.set_ylabel("Model varış süresi (saat, k=1, waf=1.0, medyan)", fontsize=9)
        ax.set_title(lbl, fontsize=10, fontweight="bold")
        ax.set_xlim(0, mx * 1.05)
        ax.set_ylim(0, min(float(np.nanpercentile(t_mod_med_h[ok], 98)) * 1.15, mx * 5.5))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("FIRMS Gözlenen Tespit Zamanı ↔ Model Varış Süresi (Kaba Sıralama, 375 m)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "dogrulama_firms_sacilim.png", dpi=200)
    plt.close(fig)
    print("Saved dogrulama_firms_sacilim.png")


def fig2_timed_containment() -> None:
    df = pd.read_csv(OUT_TBL / "dogrulama_zaman_olcegi.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200, sharey=True)
    ks = sorted(df["k"].unique())
    cmap = plt.get_cmap("viridis", len(ks))

    for ax, (olay, title) in zip(axes, [("Buca 2025", "Buca 2025 (Olduruk 1 km; ilk tespit +6,35s)"), ("Menderes_272681", "Menderes 272681 (9 nokta)")]):
        sub = df[df["olay"] == olay]
        for idx, k in enumerate(ks):
            sk = sub[sub["k"] == k].sort_values("t_obs_min")
            ax.plot(sk["t_obs_min"] / 60.0, sk["kapsama_med"] * 100.0, marker="o", ms=4, lw=1.7, color=cmap(idx), label=f"k = {k}")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Yangın başlangıcından geçen süre (saat)", fontsize=9)
        ax.grid(alpha=0.25)
        ax.set_ylim(-3, 105)
    axes[0].set_ylabel("Model içi FIRMS kapsama oranı (%)", fontsize=9)
    axes[1].legend(title="ROS çarpanı k", fontsize=8, title_fontsize=8, loc="lower right")
    fig.suptitle("Uydu Geçiş Anlarına Göre Zamanlı Kapsama Eğrileri (waf = 1.0)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "dogrulama_zamanli_kapsama.png", dpi=200)
    plt.close(fig)
    print("Saved dogrulama_zamanli_kapsama.png")


def fig3_wide_heatmaps() -> None:
    gdf = pd.read_csv(OUT_TBL / "dogrulama_izgara_genis.csv")
    panels = [
        ("Buca_Kuzey_1km", 24, "Buca (Kuzey 1 km, T=24s)"),
        ("Menderes_272681", 38, "Menderes 272681 (T_FIRMS=38s)"),
        ("Menderes_272681", 72, "Menderes 272681 (T_göz=72s)"),
    ]
    wafs = sorted(gdf["waf"].unique())
    ks = sorted(gdf["k"].unique())

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=200)
    for ax, (olay, Th, title) in zip(axes, panels):
        sub = gdf[(gdf["olay"] == olay) & (gdf["T_saat"] == Th)]
        piv_d = sub.pivot(index="waf", columns="k", values="dice_med").loc[wafs, ks]
        piv_a = sub.pivot(index="waf", columns="k", values="area_ratio_med").loc[wafs, ks]
        piv_ok = sub.pivot(index="waf", columns="k", values="alan_orani_08_125").loc[wafs, ks]

        im = ax.imshow(piv_d.values, cmap="YlGnBu", vmin=0.05, vmax=0.80, aspect="auto")
        ax.set_xticks(range(len(ks)), [str(x) for x in ks])
        ax.set_yticks(range(len(wafs)), [str(x) for x in wafs])
        ax.set_xlabel("ROS çarpanı k", fontsize=8.5)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        best_val = piv_d.values.max()
        for i in range(len(wafs)):
            for j in range(len(ks)):
                val = piv_d.values[i, j]
                ar = piv_a.values[i, j]
                ok = bool(piv_ok.values[i, j])
                col = "white" if val > 0.45 else "black"
                star = "★" if abs(val - best_val) < 1e-6 else ""
                ax.text(j, i, f"{val:.2f}{star}\n({ar:.2f}x)", ha="center", va="center", color=col, fontsize=7)
                if ok:
                    ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#d95f02", lw=1.8))
    axes[0].set_ylabel("Orman rüzgâr azaltma faktörü (waf)", fontsize=8.5)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
    cbar.set_label("Medyan Dice", fontsize=9)
    fig.suptitle("Genişletilmiş Kalibrasyon Izgarası (kalın çerçeve: 0,8 ≤ alan oranı ≤ 1,25)", fontsize=11, fontweight="bold", y=0.99)
    fig.savefig(OUT_FIG / "dogrulama_dice_isi_genis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved dogrulama_dice_isi_genis.png")


def fig4_buca_ign_sensitivity() -> None:
    duy = pd.read_csv(OUT_TBL / "dogrulama_buca_cikis_duyarlilik.csv")
    eff = gpd.read_file(OUT_GEO / "effis_buca2025.gpkg").to_crs("EPSG:5253")
    old_pt = gpd.GeoSeries([gpd.points_from_xy([27.2291686], [38.3564190])[0]], crs="EPSG:4326").to_crs("EPSG:5253").iloc[0]

    fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=200)
    eff.plot(ax=ax, facecolor="#fdb863", edgecolor="black", alpha=0.35, lw=1.6)
    eff.boundary.plot(ax=ax, color="black", lw=1.6, label="EFFIS Buca 2025")

    sub_old = duy[duy["grup"] == "Olduruk_OSM_1km"]
    sub_kuz = duy[duy["grup"] == "EFFIS_Kuzey_1km"]

    sc = ax.scatter(sub_old["x_5253"], sub_old["y_5253"], c=sub_old["dice"], cmap="viridis", vmin=0.0, vmax=0.80, s=55, marker="o", edgecolor="black", lw=0.6, label="Olduruk OSM 1 km (n=25)")
    ax.scatter(sub_kuz["x_5253"], sub_kuz["y_5253"], c=sub_kuz["dice"], cmap="viridis", vmin=0.0, vmax=0.80, s=110, marker="s", edgecolor="black", lw=0.9, label="EFFIS kuzey 1 km ızgara (n=8)")
    ax.scatter([old_pt.x], [old_pt.y], s=180, marker="*", c="red", edgecolor="black", zorder=6, label="OSM Olduruk konumu")

    for _, r in sub_kuz.iterrows():
        ax.annotate(f"{r['dice']:.2f}", (r["x_5253"], r["y_5253"]), xytext=(5, 4), textcoords="offset points", fontsize=7.5, fontweight="bold")

    cbar = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("Sørensen (Dice) [T=24s, waf=1.0, k=1.5]", fontsize=9)
    ax.set_title("Buca 2025 Çıkış Noktası Duyarlılık Haritası", fontsize=11, fontweight="bold")
    ax.set_xlabel("Doğu (m, EPSG:5253)", fontsize=9)
    ax.set_ylabel("Kuzey (m, EPSG:5253)", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "dogrulama_buca_cikis_duyarlilik.png", dpi=200)
    plt.close(fig)
    print("Saved dogrulama_buca_cikis_duyarlilik.png")


def main() -> None:
    v3 = pd.read_csv(OUT_TBL / "mtt_kosu_matrisi_v3.csv")
    mr = v3[(v3["mahalle"] == "Zafer") & (v3["period"] == "Gunduz") & (v3["moisture_level"] == "tipik")].iloc[0]

    fig1_firms_scatter(mr)
    fig2_timed_containment()
    fig3_wide_heatmaps()
    fig4_buca_ign_sensitivity()


if __name__ == "__main__":
    main()
