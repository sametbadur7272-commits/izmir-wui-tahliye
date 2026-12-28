"""GOREV 55 (4. kisim) - F3:
Olduruk Nominatim (38.3564, 27.2292) cevresinde 2.5 km yaricap, 250 m aralikli izgara
(yanabilir hucreler), saatlik ruzgar, waf=1.0, k in {1.5, 3.0, 4.5}, T=24 saat.
Cikti:
- outputs/tables/dogrulama_f3_buca_250m.csv
- outputs/figures/dogrulama_f3_buca_250m_harita.png
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import sys
import time
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rasterio.features import geometry_mask
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_GEO = ROOT / "data" / "processed" / "dogrulama_2025"
OUT_TBL = ROOT / "outputs" / "tables"
OUT_FIG = ROOT / "outputs" / "figures"

_spec32 = importlib.util.spec_from_file_location("m32", ROOT / "scripts" / "32_yakakoy_tani_ve_carpan_k.py")
m32 = importlib.util.module_from_spec(_spec32)
assert _spec32.loader is not None
_spec32.loader.exec_module(m32)

_spec34 = importlib.util.spec_from_file_location("m34", ROOT / "scripts" / "34_yakakoy_sekil_ve_47_stres.py")
m34 = importlib.util.module_from_spec(_spec34)
assert _spec34.loader is not None
_spec34.loader.exec_module(m34)

_spec55e = importlib.util.spec_from_file_location("m55e", ROOT / "scripts" / "55e_baslangic_ve_kiyas.py")
m55e = importlib.util.module_from_spec(_spec55e)
assert _spec55e.loader is not None
_spec55e.loader.exec_module(m55e)


def worker_chunk(chunk_pts: list[dict]) -> list[dict]:
    v3 = pd.read_csv(OUT_TBL / "mtt_kosu_matrisi_v3.csv")
    mr = v3[(v3["mahalle"] == "Zafer") & (v3["period"] == "Gunduz") & (v3["moisture_level"] == "tipik")].iloc[0]

    ctx = m55e.load_ctx("buca2025")
    tr, (rows, cols) = ctx["transform"], ctx["shape"]
    n_nodes = rows * cols
    eff = gpd.read_file(OUT_GEO / "effis_buca2025.gpkg").to_crs("EPSG:5253")
    obs_m = ~geometry_mask([eff.geometry.union_all()], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
    ocx, ocy, oang, _ = m32._shape_metrics(obs_m, tr)

    hdf = pd.read_csv(OUT_TBL / "hava_buca2025.csv")
    hdf["dt"] = pd.to_datetime(hdf["time"])
    w = hdf[hdf["dt"] >= pd.Timestamp("2025-07-03 16:00")].head(24)
    phases = [(60.0, float(r["wind_speed_10m"]), float(r["wind_direction_10m"])) for _, r in w.iterrows()]

    # Build 24 base graphs (k=1, waf=1.0) once per worker
    base_coos = []
    for _, u10, wdir in phases:
        g = m34.build_custom_graph(ctx, "dusuk", mr, u10, wdir, 1.00, use_slope=True).tocoo()
        base_coos.append((g.row.astype(np.int32), g.col.astype(np.int32), g.data))

    ks = [1.5, 3.0, 4.5]
    n_pts = len(chunk_pts)
    ign_nodes = [int(p["row"]) * cols + int(p["col"]) for p in chunk_pts]
    out_rows = []

    for k in ks:
        t_cums = np.full((n_pts, n_nodes), np.inf, dtype=np.float64)
        for i, ign in enumerate(ign_nodes):
            t_cums[i, ign] = 0.0

        t_elapsed = 0.0
        for br, bc, bd in base_coos:
            bd_k = bd / float(k)
            t_end = t_elapsed + 60.0
            for i in range(n_pts):
                tc = t_cums[i]
                frontier = np.where(np.isfinite(tc) & (tc <= t_elapsed + 1e-9))[0]
                if len(frontier) == 0:
                    continue
                sup_src = np.full(len(frontier), n_nodes, dtype=np.int32)
                aug = csr_matrix(
                    (np.concatenate([bd_k, tc[frontier]]), (np.concatenate([br, sup_src]), np.concatenate([bc, frontier.astype(np.int32)]))),
                    shape=(n_nodes + 1, n_nodes + 1),
                )
                t_new = dijkstra(csgraph=aug, directed=True, indices=[n_nodes], min_only=True)[:n_nodes]
                upd = np.isfinite(t_new) & (t_new <= t_end) & (t_new < tc)
                tc[upd] = t_new[upd]
            t_elapsed = t_end

        for i, p in enumerate(chunk_pts):
            ts = t_cums[i].reshape((rows, cols))
            mod_m = np.isfinite(ts) & (ts <= 1440.0)
            met = m55e.compute_metrics(mod_m, obs_m, tr, ocx, ocy, oang)
            out_rows.append({
                "id": p["id"],
                "row": p["row"],
                "col": p["col"],
                "x_5253": p["x_5253"],
                "y_5253": p["y_5253"],
                "dist_olduruk_m": p["dist_olduruk_m"],
                "k": k,
                **met,
            })
    return out_rows


def plot_f3(df: pd.DataFrame) -> None:
    eff = gpd.read_file(OUT_GEO / "effis_buca2025.gpkg").to_crs("EPSG:5253")
    old_pt = gpd.GeoSeries([gpd.points_from_xy([27.2291686], [38.3564190])[0]], crs="EPSG:4326").to_crs("EPSG:5253").iloc[0]

    ks = [1.5, 3.0, 4.5]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.0), dpi=200, sharex=True, sharey=True)

    for j, k in enumerate(ks):
        sub = df[df["k"] == k]
        # Ust satir: Dice
        ax1 = axes[0, j]
        eff.plot(ax=ax1, facecolor="#fdb863", edgecolor="black", alpha=0.25, lw=1.4)
        eff.boundary.plot(ax=ax1, color="black", lw=1.4)
        sc1 = ax1.scatter(sub["x_5253"], sub["y_5253"], c=sub["dice"], cmap="viridis", vmin=0.0, vmax=0.80, s=28, edgecolor="none")
        ax1.scatter([old_pt.x], [old_pt.y], s=140, marker="*", c="red", edgecolor="black", zorder=6)
        zero_n = int((sub["dice"] < 0.05).sum())
        high_n = int((sub["dice"] >= 0.60).sum())
        ax1.set_title(f"k = {k} | Dice (maks={sub['dice'].max():.2f})\n≥0,60: {high_n} nokta | <0,05: {zero_n} nokta", fontsize=9.5, fontweight="bold")
        ax1.grid(alpha=0.2)

        # Alt satir: EFFIS ile ortusme (Duyarlilik = recall) ve alan orani
        ax2 = axes[1, j]
        eff.plot(ax=ax2, facecolor="#fdb863", edgecolor="black", alpha=0.25, lw=1.4)
        eff.boundary.plot(ax=ax2, color="black", lw=1.4)
        sc2 = ax2.scatter(sub["x_5253"], sub["y_5253"], c=sub["recall"], cmap="magma", vmin=0.0, vmax=1.0, s=28, edgecolor="none")
        ax2.scatter([old_pt.x], [old_pt.y], s=140, marker="*", c="cyan", edgecolor="black", zorder=6)
        ax2.set_title(f"k = {k} | EFFIS Örtüşme (Duyarlılık)\nAlan oranı medyan={sub['area_ratio'].median():.2f}×", fontsize=9.5, fontweight="bold")
        ax2.set_xlabel("Doğu (m, EPSG:5253)", fontsize=8.5)
        ax2.grid(alpha=0.2)

    axes[0, 0].set_ylabel("Kuzey (m, EPSG:5253)", fontsize=8.5)
    axes[1, 0].set_ylabel("Kuzey (m, EPSG:5253)", fontsize=8.5)
    fig.colorbar(sc1, ax=axes[0, :].ravel().tolist(), shrink=0.85, pad=0.02, label="Sørensen (Dice)")
    fig.colorbar(sc2, ax=axes[1, :].ravel().tolist(), shrink=0.85, pad=0.02, label="EFFIS Örtüşme Payı (Duyarlılık)")
    fig.suptitle("F3: Olduruk (2,5 km yarıçap, 250 m ızgara) Çıkış Noktası Duyarlılığı (Saatlik Rüzgâr, waf=1,0, T=24s)", fontsize=11.5, fontweight="bold", y=0.98)
    fig.savefig(OUT_FIG / "dogrulama_f3_buca_250m_harita.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved dogrulama_f3_buca_250m_harita.png")


def main() -> None:
    t0 = time.perf_counter()
    ctx = m55e.load_ctx("buca2025")
    tr, (rows, cols) = ctx["transform"], ctx["shape"]
    bmask = ctx["burn_mask"]
    old_pt = gpd.GeoSeries([gpd.points_from_xy([27.2291686], [38.3564190])[0]], crs="EPSG:4326").to_crs("EPSG:5253").iloc[0]
    ox, oy = old_pt.x, old_pt.y

    pts = []
    pid = 0
    for dx in np.arange(-2500.0, 2500.1, 250.0):
        for dy in np.arange(-2500.0, 2500.1, 250.0):
            dist = float(np.hypot(dx, dy))
            if dist > 2500.0:
                continue
            xg, yg = ox + dx, oy + dy
            c = int((xg - tr.c) / tr.a)
            r = int((yg - tr.f) / tr.e)
            if 0 <= r < rows and 0 <= c < cols and bmask[r, c]:
                pts.append({
                    "id": f"f3_{pid}",
                    "row": r,
                    "col": c,
                    "x_5253": float(tr.c + (c + 0.5) * tr.a),
                    "y_5253": float(tr.f + (r + 0.5) * tr.e),
                    "dist_olduruk_m": round(dist, 1),
                })
                pid += 1

    print(f"F3: {len(pts)} yanabilir izgara noktasi secildi (6 isci ile calisiyor)...", flush=True)
    n_workers = 6
    chunks = [pts[i::n_workers] for i in range(n_workers) if pts[i::n_workers]]
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(worker_chunk, chunks):
            all_rows.extend(res)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_TBL / "dogrulama_f3_buca_250m.csv", index=False)
    print(f"F3 tamamlandi ({time.perf_counter()-t0:.1f}s), {len(df)} satir kaydedildi.")
    for k, grp in df.groupby("k"):
        print(f"  k={k}: Dice medyan={grp['dice'].median():.3f} [{grp['dice'].min():.3f}-{grp['dice'].max():.3f}], "
              f"≥0.60: {(grp['dice']>=0.60).sum()}, <0.05: {(grp['dice']<0.05).sum()}, "
              f"area_ratio medyan={grp['area_ratio'].median():.3f}")
    plot_f3(df)


if __name__ == "__main__":
    main()
