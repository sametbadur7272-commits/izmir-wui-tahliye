"""GOREV 56 - G2 & G3:
- G2: 4 mahalle x 100 cikis noktasi (mevcut S5E_f noktalari dahil, mahalle siniri + 3 km icinden yanabilir hucreler, seed=42),
  waf=1.0, Gunduz, dusuk yakit, tipik nem, ERA5_P95 ve LTBJ_P95, k in {1.5, 3.0, 4.5},
  t0 in {15, 20, ..., 90} dk (16 deger) -> 4.8 modeli cikamayan nufus % (medyan, P90, P95; kosullu ve kosulsuz) + ulasma payi.
  Cikti: outputs/tables/karar_g2_topluluk_ozet.csv, outputs/tables/karar_g2_noktalar.csv
- G3: P90 <= 5% ve <= 10% icin en buyuk guvenli t0 esigi -> outputs/tables/karar_t0_esik.csv
  ve mahalle basina (k x t0) isi haritasi -> outputs/figures/karar_t0_k_isi_haritasi.png
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from rasterio.features import geometry_mask
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

_spec22 = importlib.util.spec_from_file_location("m22", ROOT / "scripts" / "22_mtt_kosu.py")
m22 = importlib.util.module_from_spec(_spec22)
assert _spec22.loader is not None
_spec22.loader.exec_module(m22)

_spec26 = importlib.util.spec_from_file_location("m26", ROOT / "scripts" / "26_waset_wrset_hane.py")
m26 = importlib.util.module_from_spec(_spec26)
assert _spec26.loader is not None
_spec26.loader.exec_module(m26)

_spec27 = importlib.util.spec_from_file_location("m27", ROOT / "scripts" / "27_dinamik_yeniden_yonlendirme.py")
m27 = importlib.util.module_from_spec(_spec27)
assert _spec27.loader is not None
_spec27.loader.exec_module(m27)

_spec44 = importlib.util.spec_from_file_location("m44", ROOT / "scripts" / "44_sumo_olcekleme_s5e.py")
m44 = importlib.util.module_from_spec(_spec44)
assert _spec44.loader is not None
_spec44.loader.exec_module(m44)

MAHS = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
MAH_GPKG_NAME = {
    "Yakaköy": "Yakaköy Mahallesi",
    "Zafer": "Zafer Mahallesi",
    "Kaynaklar": "Kaynaklar Merkez Mahallesi",
    "Yıldızlar": "Yıldızlar Mahallesi",
}
KS = [1.5, 3.0, 4.5]
T0S = list(range(15, 95, 5))


def main() -> None:
    t0_wall = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv")
    mah_gdf = gpd.read_file(PROC_DIR / "study_areas.gpkg", layer="mahalleler").to_crs("EPSG:5253")

    area_cache = {}
    for area in ["bornova_yakakoy", "buca"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        hdf, _ = m26.build_area_household_routes(area)
        area_cache[area] = {"ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "hdf": hdf}

    # 1) Her mahalle icin 100 cikis noktasi (mevcut S5E_f noktalari + 3 km cevresinden rastgele, seed=42)
    rng = np.random.default_rng(42)
    pts_rows = []
    for mah in MAHS:
        area = str(mat_f[mat_f["mahalle"] == mah]["area"].iloc[0])
        ctx = area_cache[area]["ctx"]
        tr, (rows, cols) = ctx["transform"], ctx["shape"]
        bmask = ctx["burn_by_set"]["dusuk"]

        mpoly = mah_gdf[mah_gdf["name"] == MAH_GPKG_NAME[mah]].geometry.iloc[0].buffer(3000.0)
        buf_mask = ~geometry_mask([mpoly], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
        cand_mask = bmask & buf_mask

        existing = ign_f[ign_f["mahalle"] == mah].copy()
        used_rc = set()
        for r in existing.itertuples(index=False):
            rr, cc = int(r.row), int(r.col)
            used_rc.add((rr, cc))
            pts_rows.append({
                "mahalle": mah, "area": area, "ign_id": str(r.point_id), "kaynak": "mevcut_S5E_f",
                "row": rr, "col": cc,
                "x_5253": float(tr.c + (cc + 0.5) * tr.a),
                "y_5253": float(tr.f + (rr + 0.5) * tr.e),
            })

        rr_all, cc_all = np.where(cand_mask)
        avail = [(int(r), int(c)) for r, c in zip(rr_all, cc_all) if (int(r), int(c)) not in used_rc]
        need = 100 - len(used_rc)
        chosen_idx = rng.choice(len(avail), size=need, replace=False)
        for j, idx in enumerate(chosen_idx):
            rr, cc = avail[int(idx)]
            pts_rows.append({
                "mahalle": mah, "area": area, "ign_id": f"{mah[:2].upper()}_ENS_{j+1:03d}", "kaynak": "rastgele_3km",
                "row": rr, "col": cc,
                "x_5253": float(tr.c + (cc + 0.5) * tr.a),
                "y_5253": float(tr.f + (rr + 0.5) * tr.e),
            })

    pts_df = pd.DataFrame(pts_rows)
    pts_df.to_csv(TAB_DIR / "karar_g2_noktalar.csv", index=False)
    print(f"G2: {len(pts_df)} cikis noktasi olusturuldu ({time.perf_counter()-t0_wall:.1f}s).", flush=True)

    # 2) Sure tahmini & MTT kosulari (8 grafik x 100 Dijkstra)
    t_mtt_start = time.perf_counter()
    summary_rows = []
    esik_rows = []
    d_cache = {}

    for mah in MAHS:
        sub_pts = pts_df[pts_df["mahalle"] == mah].reset_index(drop=True)
        area = str(sub_pts["area"].iloc[0])
        ac = area_cache[area]
        ctx, D, D_rev, sinks = ac["ctx"], ac["D"], ac["D_rev"], ac["sinks"]
        rs, cs = ctx["shape"]
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        egress_dusuk = [x for x in ctx["egress_pix"]["dusuk"] if x[6]]
        ign_nodes = [int(r.row) * cs + int(r.col) for r in sub_pts.itertuples(index=False)]

        for wsrc in ["ERA5_P95", "LTBJ_P95"]:
            rcfg = mat_f[
                (mat_f["mahalle"] == mah)
                & (mat_f["period"] == "Gunduz")
                & (mat_f["wind_source"] == wsrc)
                & (mat_f["fuel_set"] == "dusuk")
                & (mat_f["moisture_level"] == "tipik")
            ].iloc[0].to_dict()
            rcfg["forest_waf"] = 1.00

            tg0 = time.perf_counter()
            csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)
            t_all_k1 = dijkstra(csgraph=csr_g, directed=True, indices=ign_nodes, min_only=False)
            if mah == "Yakaköy" and wsrc == "ERA5_P95":
                dt_one = time.perf_counter() - tg0
                print(f"G2 sure tahmini: 1 mahalle x 1 ruzgar (100 nokta) = {dt_one:.1f}s -> 8 kombinasyon ~ {8*dt_one:.1f}s (~{8*dt_one/60:.2f} dk)", flush=True)

            # Her nokta icin k=1 kenar varis haritasi
            vmaps_k1 = []
            for i in range(len(ign_nodes)):
                tk1 = t_all_k1[i].reshape((rs, cs))
                vm1: dict[tuple[int, int], float] = {}
                for u, v, _, _, _, _, _, bufs in egress_dusuk:
                    v30, _ = m22._min_arrival_horizon(tk1, bufs[30.0], 90.0 * 4.5)
                    if math.isfinite(v30):
                        ui, vi = int(u), int(v)
                        vm1[(ui, vi)] = min(vm1.get((ui, vi), 1e18), v30)
                vmaps_k1.append(vm1)

            for k_val in KS:
                for t0 in T0S:
                    ab_vals = []
                    for vm1 in vmaps_k1:
                        vmap_k = {uv: vt / k_val for uv, vt in vm1.items() if (vt / k_val) <= 720.0}
                        vbi = dict(vmap_k)
                        for (u, v), vt in list(vmap_k.items()):
                            if D.has_edge(v, u):
                                vbi[(v, u)] = min(vbi.get((v, u), 1e18), vt)
                        closed = frozenset(uv for uv, vt in vbi.items() if vt <= t0 and D.has_edge(uv[0], uv[1]))
                        ckey = (area, closed)
                        if ckey not in d_cache:
                            if not closed:
                                dists, paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
                            else:
                                Dr = D_rev.copy()
                                for u, v in closed:
                                    if Dr.has_edge(v, u):
                                        Dr.remove_edge(v, u)
                                dists, paths = nx.multi_source_dijkstra(Dr, sinks, weight="travel_time_s")
                            if len(d_cache) > 2000:
                                d_cache.clear()
                            d_cache[ckey] = (dists, paths)
                        dists, paths = d_cache[ckey]

                        tot_pop = float(mah_df["pop_area_bina"].sum())
                        pop_fail = 0.0
                        for sr in mah_df.itertuples(index=False):
                            sn = int(sr.snap_node)
                            if sn not in dists:
                                pop_fail += float(sr.pop_area_bina)
                            else:
                                p = paths[sn]
                                t_cum = float(t0)
                                cut = False
                                for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                                    t_cum += float(D[a][b]["travel_time_s"]) / 60.0
                                    vt = vbi.get((a, b))
                                    if vt is not None and vt <= t_cum:
                                        cut = True
                                        break
                                if cut:
                                    pop_fail += float(sr.pop_area_bina)
                        ab_vals.append(100.0 * pop_fail / tot_pop)

                    arr = np.array(ab_vals, dtype=float)
                    pos = arr[arr > 0.0]
                    ulasma_pct = 100.0 * len(pos) / len(arr)
                    summary_rows.append({
                        "mahalle": mah,
                        "k": k_val,
                        "ruzgar": wsrc,
                        "t0_min": t0,
                        "n_nokta": len(arr),
                        "ulasma_payi_pct": ulasma_pct,
                        "kosulsuz_medyan": float(np.median(arr)),
                        "kosulsuz_p90": float(np.percentile(arr, 90)),
                        "kosulsuz_p95": float(np.percentile(arr, 95)),
                        "kosullu_n": int(len(pos)),
                        "kosullu_medyan": float(np.median(pos)) if len(pos) else 0.0,
                        "kosullu_p90": float(np.percentile(pos, 90)) if len(pos) else 0.0,
                        "kosullu_p95": float(np.percentile(pos, 95)) if len(pos) else 0.0,
                    })

                # G3 esikleri (kosulsuz P90 <= 5 ve <= 10)
                sub_g = [r for r in summary_rows if r["mahalle"] == mah and r["k"] == k_val and r["ruzgar"] == wsrc]
                t0_5 = max([r["t0_min"] for r in sub_g if r["kosulsuz_p90"] <= 5.0], default=0)
                t0_10 = max([r["t0_min"] for r in sub_g if r["kosulsuz_p90"] <= 10.0], default=0)
                esik_rows.append({
                    "mahalle": mah,
                    "k": k_val,
                    "ruzgar": wsrc,
                    "kume": "100 nokta (mahalle+3km, dusuk/tipik/Gunduz/waf=1.0)",
                    "t0_max_p90_le_5pct": t0_5,
                    "t0_max_p90_le_10pct": t0_10,
                })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(TAB_DIR / "karar_g2_topluluk_ozet.csv", index=False)
    df_esik = pd.DataFrame(esik_rows)
    df_esik.to_csv(TAB_DIR / "karar_t0_esik.csv", index=False)
    print(f"\nG2+G3 tamamlandi ({time.perf_counter()-t_mtt_start:.1f}s).")
    print("\n=== G3 GUVENLI UYARI ESIGI (karar_t0_esik.csv) ===")
    print(df_esik[["mahalle", "k", "ruzgar", "t0_max_p90_le_5pct", "t0_max_p90_le_10pct"]].to_string(index=False))

    # G3 Isi haritasi (4 mahalle x 2 ruzgar, k x t0)
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 13.0), dpi=200, sharex=True, sharey=True)
    for i, mah in enumerate(MAHS):
        for j, wsrc in enumerate(["ERA5_P95", "LTBJ_P95"]):
            ax = axes[i, j]
            sub = df_sum[(df_sum["mahalle"] == mah) & (df_sum["ruzgar"] == wsrc)]
            piv = sub.pivot(index="k", columns="t0_min", values="kosulsuz_p90").loc[KS, T0S]
            im = ax.imshow(piv.values, cmap="RdYlGn_r", vmin=0, vmax=60, aspect="auto")
            ax.set_xticks(range(len(T0S)), [str(t) for t in T0S], fontsize=7.5)
            ax.set_yticks(range(len(KS)), [str(k) for k in KS], fontsize=8)
            if i == 0:
                ax.set_title(f"{wsrc} (100 nokta, mahalle+3 km, Gündüz/tipik/waf=1.0)", fontsize=9.5, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{mah}\nk", fontsize=9, fontweight="bold")
            if i == 3:
                ax.set_xlabel("Uyarı süresi t0 (dk)", fontsize=9)
            for r_i in range(len(KS)):
                for c_i in range(len(T0S)):
                    v = piv.values[r_i, c_i]
                    col = "white" if v > 35 else "black"
                    ax.text(c_i, r_i, f"{v:.0f}", ha="center", va="center", color=col, fontsize=6.8)
                    if v <= 5.0:
                        ax.add_patch(plt.Rectangle((c_i - 0.48, r_i - 0.48), 0.96, 0.96, fill=False, edgecolor="#1b7837", lw=1.3))

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
    cbar.set_label("Koşulsuz P90 Çıkamayan Nüfus % (4.8 modeli)", fontsize=9)
    fig.suptitle("G3: (k × t0) Düzleminde P90 Çıkamayan Nüfus % (yeşil çerçeve: P90 ≤ %5 güvenli bölge)", fontsize=11.5, fontweight="bold", y=0.99)
    fig.savefig(FIG_DIR / "karar_t0_k_isi_haritasi.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved karar_t0_k_isi_haritasi.png")


if __name__ == "__main__":
    main()
