"""GOREV 56 (2. kisim) - H1, H2, H3:
- H2: Tampon duyarliligi (1.5 km, 3.0 km [karar_g2_noktalar.csv], 5.0 km), seed=42, 100 nokta/mahalle,
  Gunduz / dusuk / tipik / waf=1.0, ERA5_P95 & LTBJ_P95, k in {1.5, 3.0, 4.5}, t0 in {15..90}.
- H1: 3.0 km kumesinde kosullu esik (n_tehdit = t0=90 dk'da A+B>0 veren noktalar; n_tehdit<10 -> yetersiz ornek),
  P90<=5% ve P90<=10% esikleri, >=90 sagdan sansurlu, 1000 bootstrap %90 GA.
- H3: A_init ve A+B (4.8) ayri esikler.
Ciktilar:
- outputs/tables/karar_h1_kosullu_esik.csv
- outputs/tables/karar_h2_tampon_duyarlilik.csv
- outputs/tables/karar_h1_3km_nokta_sonuclari.csv (H4 secimi icin)
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from rasterio.features import geometry_mask
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"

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

MAHS = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
MAH_GPKG_NAME = {
    "Yakaköy": "Yakaköy Mahallesi",
    "Zafer": "Zafer Mahallesi",
    "Kaynaklar": "Kaynaklar Merkez Mahallesi",
    "Yıldızlar": "Yıldızlar Mahallesi",
}
KS = [1.5, 3.0, 4.5]
T0S = list(range(15, 95, 5))


def sample_points_for_buffer(buf_m: float, area_cache: dict, mat_f: pd.DataFrame, ign_f: pd.DataFrame, mah_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    if abs(buf_m - 3000.0) < 1e-6 and (TAB_DIR / "karar_g2_noktalar.csv").exists():
        return pd.read_csv(TAB_DIR / "karar_g2_noktalar.csv")

    rng = np.random.default_rng(42)
    pts_rows = []
    for mah in MAHS:
        area = str(mat_f[mat_f["mahalle"] == mah]["area"].iloc[0])
        ctx = area_cache[area]["ctx"]
        tr, (rows, cols) = ctx["transform"], ctx["shape"]
        bmask = ctx["burn_by_set"]["dusuk"]
        mpoly = mah_gdf[mah_gdf["name"] == MAH_GPKG_NAME[mah]].geometry.iloc[0].buffer(buf_m)
        buf_mask = ~geometry_mask([mpoly], out_shape=(rows, cols), transform=tr, invert=False, all_touched=True)
        cand_mask = bmask & buf_mask

        existing = ign_f[ign_f["mahalle"] == mah].copy()
        used_rc = set()
        for r in existing.itertuples(index=False):
            rr, cc = int(r.row), int(r.col)
            if buf_mask[rr, cc]:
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
                "mahalle": mah, "area": area, "ign_id": f"{mah[:2].upper()}_B{int(buf_m)}_{j+1:03d}", "kaynak": f"rastgele_{int(buf_m)}m",
                "row": rr, "col": cc,
                "x_5253": float(tr.c + (cc + 0.5) * tr.a),
                "y_5253": float(tr.f + (rr + 0.5) * tr.e),
            })
    return pd.DataFrame(pts_rows)


def eval_48_fast(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vmap_k: dict, t0: float, d_cache: dict, area: str) -> tuple[float, float]:
    """(A_init_pop_pct, AB_pop_pct) dondurur."""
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
        # Pre-extract edge list + cumulative travel times (min) for all nodes in paths
        edge_routes = {}
        for sn in dists:
            p = paths[sn]
            e_list = []
            t_rel = 0.0
            for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                t_rel += float(D[a][b]["travel_time_s"]) / 60.0
                e_list.append((a, b, t_rel))
            edge_routes[sn] = e_list
        if len(d_cache) > 2500:
            d_cache.clear()
        d_cache[ckey] = edge_routes
    edge_routes = d_cache[ckey]

    a_pop = 0.0
    b_pop = 0.0
    for sn, pop_b in zip(mah_nodes, mah_pops):
        er = edge_routes.get(sn)
        if er is None:
            a_pop += pop_b
        elif er and vbi.get((er[0][0], er[0][1]), 1e18) <= t0:
            a_pop += pop_b
        else:
            for a, b, t_rel in er:
                vt = vbi.get((a, b))
                if vt is not None and vt <= t0 + t_rel:
                    b_pop += pop_b
                    break
    return 100.0 * a_pop / tot_pop, 100.0 * (a_pop + b_pop) / tot_pop


def threshold_from_matrix(mat: np.ndarray, pct_limit: float) -> tuple[float, bool]:
    """mat: (n_tehdit, len(T0S)). Returns (t0_max, is_right_censored)."""
    p90s = np.percentile(mat, 90, axis=0)
    ok = [T0S[j] for j in range(len(T0S)) if p90s[j] <= pct_limit]
    if not ok:
        return 0.0, False
    tmax = float(max(ok))
    return tmax, (tmax >= 90.0)


def bootstrap_ci(mat: np.ndarray, pct_limit: float, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = mat.shape[0]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        t_b, _ = threshold_from_matrix(mat[idx], pct_limit)
        vals.append(t_b)
    return float(np.percentile(vals, 5)), float(np.percentile(vals, 95))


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

    d_cache = {}
    h1_rows = []
    h2_rows = []
    pts3km_rows = []

    for buf_m in [1500.0, 3000.0, 5000.0]:
        pts_df = sample_points_for_buffer(buf_m, area_cache, mat_f, ign_f, mah_gdf)
        print(f"\n=== TAMPON {int(buf_m)} m ({len(pts_df)} nokta) ===", flush=True)

        for mah in MAHS:
            sub_pts = pts_df[pts_df["mahalle"] == mah].reset_index(drop=True)
            area = str(sub_pts["area"].iloc[0])
            ac = area_cache[area]
            ctx, D, D_rev, sinks = ac["ctx"], ac["D"], ac["D_rev"], ac["sinks"]
            rs, cs = ctx["shape"]
            mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
            mah_agg = mah_df.groupby("snap_node", as_index=False)["pop_area_bina"].sum()
            mah_nodes = mah_agg["snap_node"].astype(int).tolist()
            mah_pops = mah_agg["pop_area_bina"].astype(float).tolist()
            tot_pop = float(sum(mah_pops))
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
                csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)
                t_all_k1 = dijkstra(csgraph=csr_g, directed=True, indices=ign_nodes, min_only=False)

                t_all_3d = t_all_k1.reshape((len(ign_nodes), rs, cs))
                horizon_1 = 90.0 * 4.5
                vmaps_k1 = [{} for _ in range(len(ign_nodes))]
                for u, v, _, _, _, _, _, bufs in egress_dusuk:
                    rr_e, cc_e = bufs[30.0]
                    if len(rr_e) == 0:
                        continue
                    mins_e = np.min(t_all_3d[:, rr_e, cc_e], axis=1)
                    hit_idx = np.where(np.isfinite(mins_e) & (mins_e <= horizon_1))[0]
                    if len(hit_idx) == 0:
                        continue
                    ui, vi = int(u), int(v)
                    for i in hit_idx:
                        vt = float(mins_e[i])
                        vm = vmaps_k1[int(i)]
                        if vt < vm.get((ui, vi), 1e18):
                            vm[(ui, vi)] = vt

                for k_val in KS:
                    mat_a = np.zeros((len(ign_nodes), len(T0S)), dtype=float)
                    mat_ab = np.zeros((len(ign_nodes), len(T0S)), dtype=float)
                    for i, vm1 in enumerate(vmaps_k1):
                        vmap_k = {uv: vt / k_val for uv, vt in vm1.items() if (vt / k_val) <= 720.0}
                        min_vt = min(vmap_k.values()) if vmap_k else 1e18
                        if min_vt > 90.0 + 60.0:
                            continue
                        # Monotonluk: once t0=90 (son sutun) kontrol et; 0 ise tum kucuk t0'lar da 0'dir
                        a90, ab90 = eval_48_fast(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vmap_k, 90.0, d_cache, area)
                        mat_a[i, -1] = a90
                        mat_ab[i, -1] = ab90
                        if ab90 <= 0.0:
                            continue
                        for j, t0 in enumerate(T0S[:-1]):
                            if min_vt > float(t0) + 60.0:
                                continue
                            a_pct, ab_pct = eval_48_fast(D, D_rev, sinks, mah_nodes, mah_pops, tot_pop, vmap_k, float(t0), d_cache, area)
                            mat_a[i, j] = a_pct
                            mat_ab[i, j] = ab_pct

                    # Tehdit eden tutusma: t0=90 dk'da A+B > 0
                    thr_mask = mat_ab[:, -1] > 0.0
                    n_tehdit = int(thr_mask.sum())
                    ulasma_payi_pct = 100.0 * n_tehdit / len(ign_nodes)

                    # H1 / H3 kosullu esik
                    if n_tehdit < 10:
                        esik_ab_5_str = "yetersiz ornek"
                        esik_ab_10_str = "yetersiz ornek"
                        esik_a_5_str = "yetersiz ornek"
                        ci_5_lo = ci_5_hi = float("nan")
                        t5_ab = t10_ab = t5_a = float("nan")
                        med_t45 = p75_t45 = p90_t45 = p95_t45 = float("nan")
                    else:
                        sub_ab = mat_ab[thr_mask]
                        sub_a = mat_a[thr_mask]
                        t5_ab, c5 = threshold_from_matrix(sub_ab, 5.0)
                        t10_ab, c10 = threshold_from_matrix(sub_ab, 10.0)
                        t5_a, c5a = threshold_from_matrix(sub_a, 5.0)
                        ci_5_lo, ci_5_hi = bootstrap_ci(sub_ab, 5.0, 1000, 42)
                        esik_ab_5_str = f">={int(t5_ab)} (sagdan sansurlu)" if c5 else (f"{int(t5_ab)}" if t5_ab > 0 else "<15")
                        esik_ab_10_str = f">={int(t10_ab)} (sagdan sansurlu)" if c10 else (f"{int(t10_ab)}" if t10_ab > 0 else "<15")
                        esik_a_5_str = f">={int(t5_a)} (sagdan sansurlu)" if c5a else (f"{int(t5_a)}" if t5_a > 0 else "<15")
                        j45 = T0S.index(45)
                        med_t45 = float(np.median(sub_ab[:, j45]))
                        p75_t45 = float(np.percentile(sub_ab[:, j45], 75))
                        p90_t45 = float(np.percentile(sub_ab[:, j45], 90))
                        p95_t45 = float(np.percentile(sub_ab[:, j45], 95))

                    h2_rows.append({
                        "tampon_m": int(buf_m), "mahalle": mah, "k": k_val, "ruzgar": wsrc,
                        "n_tehdit": n_tehdit, "ulasma_payi_pct": ulasma_payi_pct,
                        "kosullu_esik_ab_5pct": esik_ab_5_str,
                        "kosullu_esik_ab_5pct_num": t5_ab,
                    })

                    if int(buf_m) == 3000:
                        h1_rows.append({
                            "mahalle": mah, "k": k_val, "ruzgar": wsrc,
                            "n_tehdit": n_tehdit, "ulasma_payi_pct": ulasma_payi_pct,
                            "t45_kosullu_medyan": med_t45, "t45_kosullu_p75": p75_t45,
                            "t45_kosullu_p90": p90_t45, "t45_kosullu_p95": p95_t45,
                            "esik_ab_5pct": esik_ab_5_str, "esik_ab_5pct_num": t5_ab,
                            "ci90_lo": ci_5_lo, "ci90_hi": ci_5_hi,
                            "esik_ab_10pct": esik_ab_10_str, "esik_ab_10pct_num": t10_ab,
                            "esik_ainit_5pct": esik_a_5_str, "esik_ainit_5pct_num": t5_a,
                        })
                        if k_val == 3.0 and wsrc == "LTBJ_P95":
                            for i in range(len(ign_nodes)):
                                if thr_mask[i]:
                                    pts3km_rows.append({
                                        "mahalle": mah,
                                        "ign_id": str(sub_pts.iloc[i]["ign_id"]),
                                        "row": int(sub_pts.iloc[i]["row"]),
                                        "col": int(sub_pts.iloc[i]["col"]),
                                        "ab_t90_pct": float(mat_ab[i, -1]),
                                        "ab_t45_pct": float(mat_ab[i, T0S.index(45)]),
                                    })

    df_h1 = pd.DataFrame(h1_rows)
    df_h1.to_csv(TAB_DIR / "karar_h1_kosullu_esik.csv", index=False)
    df_h2 = pd.DataFrame(h2_rows)
    df_h2.to_csv(TAB_DIR / "karar_h2_tampon_duyarlilik.csv", index=False)
    pd.DataFrame(pts3km_rows).to_csv(TAB_DIR / "karar_h1_3km_nokta_sonuclari.csv", index=False)

    print(f"\n=== H1 & H3 KOSULLU ESIK (3.0 km, sure={time.perf_counter()-t0_wall:.1f}s) ===")
    print(df_h1[["mahalle", "k", "ruzgar", "n_tehdit", "esik_ab_5pct", "ci90_lo", "ci90_hi", "esik_ab_10pct", "esik_ainit_5pct"]].to_string(index=False))

    print("\n=== H2 TAMPON DUYARLILIGI (k=3.0, LTBJ_P95) ===")
    print(df_h2[(df_h2["k"] == 3.0) & (df_h2["ruzgar"] == "LTBJ_P95")][["tampon_m", "mahalle", "n_tehdit", "ulasma_payi_pct", "kosullu_esik_ab_5pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
