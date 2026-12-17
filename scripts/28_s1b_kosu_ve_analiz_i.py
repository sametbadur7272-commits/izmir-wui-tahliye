"""4.8-A: S1B (12 bağlı nokta x 16 koşul = 192 koşu, _i) MTT + 4.7/4.8 (t0=0..90 dk) analizi."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MTT_DIR = ROOT / "data" / "processed" / "mtt"
TAB_DIR = ROOT / "outputs" / "tables"
RASTER_OUT_DIR = ROOT / "outputs" / "mtt_rasters" / "tam_i"

_spec_22 = importlib.util.spec_from_file_location("m22", ROOT / "scripts" / "22_mtt_kosu.py")
m22 = importlib.util.module_from_spec(_spec_22)
assert _spec_22.loader is not None
_spec_22.loader.exec_module(m22)

_spec_26 = importlib.util.spec_from_file_location("m26", ROOT / "scripts" / "26_waset_wrset_hane.py")
m26 = importlib.util.module_from_spec(_spec_26)
assert _spec_26.loader is not None
_spec_26.loader.exec_module(m26)

_spec_27 = importlib.util.spec_from_file_location("m27", ROOT / "scripts" / "27_dinamik_yeniden_yonlendirme.py")
m27 = importlib.util.module_from_spec(_spec_27)
assert _spec_27.loader is not None
_spec_27.loader.exec_module(m27)


def build_s1b_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    s1b = pd.read_csv(TAB_DIR / "atesleme_s1_bagli_oneri_h.csv")
    rows_col = []
    for area in ["bornova_yakakoy", "buca"]:
        with rasterio.open(MTT_DIR / f"fuel_dusuk_20m_{area}_v2.tif") as ds:
            tr = ds.transform
        sub = s1b[s1b["area"] == area].copy()
        rr, cc = rasterio.transform.rowcol(tr, sub["x_5253"].values, sub["y_5253"].values)
        sub["row"] = np.asarray(rr, dtype=int)
        sub["col"] = np.asarray(cc, dtype=int)
        sub["scenario"] = "S1B"
        rows_col.append(sub)
    ign_i = pd.concat(rows_col, ignore_index=True)
    ign_i.to_csv(TAB_DIR / "atesleme_s1_bagli_i.csv", index=False)

    v3 = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_v3.csv")
    ign_v3 = pd.read_csv(TAB_DIR / "atesleme_noktalari_v3.csv")
    s1_v3 = ign_v3[ign_v3["scenario"] == "S1"]
    cond_cols = [
        "period", "wind_source", "u10_kmh", "wind_from_deg",
        "fuel_set", "moisture_level", "mc1_pct", "mc10_pct", "mc100_pct",
        "m_herb_pct", "m_wood_pct", "forest_waf", "neighbors", "wind_limit",
    ]
    mat_rows = []
    rid = 0
    for _, ip in ign_i.iterrows():
        mah = str(ip["mahalle"])
        cand = s1_v3[s1_v3["mahalle"] == mah]
        dists = np.hypot(cand["x_5253"].values - float(ip["x_5253"]), cand["y_5253"].values - float(ip["y_5253"]))
        ref_pid = str(cand.iloc[int(np.argmin(dists))]["point_id"])
        conds = v3[v3["point_id"] == ref_pid][cond_cols].reset_index(drop=True)
        assert len(conds) == 16
        for _, cr in conds.iterrows():
            rid += 1
            mat_rows.append({
                "run_id": f"I{rid:03d}",
                "sensitivity_case": "s1_bagli",
                "area": ip["area"],
                "mahalle": mah,
                "point_id": ip["point_id"],
                "scenario": "S1B",
                **cr.to_dict(),
            })
    mat_i = pd.DataFrame(mat_rows)
    mat_i.to_csv(TAB_DIR / "mtt_kosu_matrisi_i.csv", index=False)
    return ign_i, mat_i


def analyze_s1b_47_48(ign_i: pd.DataFrame) -> None:
    t0_list = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0]
    ozet = pd.read_csv(TAB_DIR / "mtt_ozet_i.csv")
    ozet = ozet.merge(ign_i[["point_id", "dist_core_m"]], on="point_id", how="left")
    rota = pd.read_csv(TAB_DIR / "mtt_rota_varis_i.csv", usecols=["run_id", "area", "u", "v", "varis_30m_dk"])

    area_data = {}
    for area in ["bornova_yakakoy", "buca"]:
        G, all_sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        hdf, snap_paths = m26.build_area_household_routes(area)

        sub_r = rota[rota["area"] == area][["u", "v"]].drop_duplicates()
        emap = {(int(r.u), int(r.v)): idx for idx, r in enumerate(sub_r.itertuples(index=False))}
        sn_eidx = {sn: np.array([emap[e] for e in edges if e in emap], dtype=np.int32) for sn, edges in snap_paths.items()}

        mah_groups = {}
        for mah, mdf in hdf.groupby("mahalle"):
            agg = mdf.groupby("snap_node", as_index=False).agg(
                n_hane=("t_seyahat_dk", "count"),
                t_base=("t_seyahat_dk", "first"),
                pop=("pop_area_bina", "sum"),
            )
            mah_groups[str(mah)] = {
                "agg": agg,
                "tot_hane": int(agg["n_hane"].sum()),
                "tot_pop": float(agg["pop"].sum()),
            }
        area_data[area] = {"D": D, "D_rev": D_rev, "sinks": all_sinks, "emap": emap, "sn_eidx": sn_eidx, "mah_groups": mah_groups}

    rota_groups = {str(rid): g for rid, g in rota.groupby("run_id", sort=False)}
    dijkstra_cache: dict[tuple[str, frozenset], tuple[dict, dict]] = {}

    rec_rows = []
    for row in ozet.itertuples(index=False):
        rid = str(row.run_id)
        area = str(row.area)
        mah = str(row.mahalle)
        pid = str(row.point_id)
        ad = area_data[area]
        D, D_rev, sinks = ad["D"], ad["D_rev"], ad["sinks"]
        emap, sn_eidx = ad["emap"], ad["sn_eidx"]
        mg = ad["mah_groups"][mah]
        agg = mg["agg"]

        rg = rota_groups[rid]
        e_arr = np.full(len(emap), np.nan, dtype=np.float64)
        varis_map: dict[tuple[int, int], float] = {}
        for rr in rg.itertuples(index=False):
            if pd.notna(rr.varis_30m_dk):
                vt = float(rr.varis_30m_dk)
                u, v = int(rr.u), int(rr.v)
                ei = emap.get((u, v))
                if ei is not None:
                    e_arr[ei] = vt
                varis_map[(u, v)] = min(varis_map.get((u, v), 1e18), vt)
                if D.has_edge(v, u):
                    varis_map[(v, u)] = min(varis_map.get((v, u), 1e18), vt)

        waset_sn = np.array([m26.compute_household_waset(sn_eidx.get(int(sn), np.empty(0, dtype=np.int32)), e_arr) for sn in agg["snap_node"]])
        has_waset = np.isfinite(waset_sn)

        for t0 in t0_list:
            # Tek-yol 4.7
            wrset_sn = t0 + agg["t_base"].values
            valid_1 = has_waset & np.isfinite(wrset_sn)
            fail_1 = valid_1 & (waset_sn < wrset_sn)
            tek_hane = int(agg["n_hane"].values[fail_1].sum())
            tek_pop_pct = 100.0 * float(agg["pop"].values[fail_1].sum()) / mg["tot_pop"]

            # Dinamik 4.8
            closed = frozenset(uv for uv, vt in varis_map.items() if vt <= t0 and D.has_edge(uv[0], uv[1]))
            ckey = (area, closed)
            if ckey not in dijkstra_cache:
                if not closed:
                    dists, paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
                else:
                    Dr_open = D_rev.copy()
                    for u, v in closed:
                        if Dr_open.has_edge(v, u):
                            Dr_open.remove_edge(v, u)
                    dists, paths = nx.multi_source_dijkstra(Dr_open, sinks, weight="travel_time_s")
                if len(dijkstra_cache) > 300:
                    dijkstra_cache.clear()
                dijkstra_cache[ckey] = (dists, paths)
            dists, paths = dijkstra_cache[ckey]

            n_cik = n_yok = n_yol = 0
            pop_fail = 0.0
            ek_vals, ek_ws = [], []
            for sr in agg.itertuples(index=False):
                sn = int(sr.snap_node)
                if sn not in dists:
                    n_yok += int(sr.n_hane)
                    pop_fail += float(sr.pop)
                else:
                    p = paths[sn]
                    t_alt_dk = float(dists[sn]) / 60.0
                    t_cum = t0
                    cut = False
                    for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                        t_cum += float(D[a][b]["travel_time_s"]) / 60.0
                        vt = varis_map.get((a, b))
                        if vt is not None and vt <= t_cum:
                            cut = True
                            break
                    if cut:
                        n_yol += int(sr.n_hane)
                        pop_fail += float(sr.pop)
                    else:
                        n_cik += int(sr.n_hane)
                        ek = max(0.0, t_alt_dk - float(sr.t_base))
                        if ek > 1e-6:
                            ek_vals.append(ek)
                            ek_ws.append(int(sr.n_hane))

            if ek_vals:
                rep_ek = np.repeat(ek_vals, ek_ws)
                ek_med, ek_p90, ek_max = float(np.median(rep_ek)), float(np.percentile(rep_ek, 90)), float(np.max(rep_ek))
            else:
                ek_med = ek_p90 = ek_max = np.nan

            rec_rows.append({
                "run_id": rid, "mahalle": mah, "point_id": pid,
                "dist_core_m": float(row.dist_core_m),
                "period": str(row.period), "wind_source": str(row.wind_source),
                "fuel_set": str(row.fuel_set), "moisture_level": str(row.moisture_level),
                "core_30m_dk": row.core_30m_dk, "core_durum_30m": str(row.core_durum_30m),
                "t0_min": int(t0),
                "tekyol_hane": tek_hane, "tekyol_nufus_pct": round(tek_pop_pct, 2),
                "dyn_cikamadi": n_yok, "dyn_yolda_kesildi": n_yol,
                "dyn_hane": n_yok + n_yol,
                "dyn_nufus_pct": round(100.0 * pop_fail / mg["tot_pop"], 2),
                "ek_medyan_dk": ek_med, "ek_p90_dk": ek_p90, "ek_maks_dk": ek_max,
            })

    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv(TAB_DIR / "waset_wrset_s1b_kosu_i.csv", index=False)

    # t0 özet tablosu (medyan, P90, maks — ortalama yok)
    t0_rows = []
    for t0, g in rec_df.groupby("t0_min"):
        ek_m = g["ek_medyan_dk"].dropna()
        t0_rows.append({
            "t0_min": t0,
            "tekyol_hane_kosul": int(g["tekyol_hane"].sum()),
            "tekyol_nufus_pct_medyan": round(float(g["tekyol_nufus_pct"].median()), 2),
            "tekyol_nufus_pct_p90": round(float(np.percentile(g["tekyol_nufus_pct"], 90)), 2),
            "tekyol_nufus_pct_maks": round(float(g["tekyol_nufus_pct"].max()), 2),
            "dyn_hane_kosul": int(g["dyn_hane"].sum()),
            "dyn_cikamadi": int(g["dyn_cikamadi"].sum()),
            "dyn_yolda_kesildi": int(g["dyn_yolda_kesildi"].sum()),
            "dyn_nufus_pct_medyan": round(float(g["dyn_nufus_pct"].median()), 2),
            "dyn_nufus_pct_p90": round(float(np.percentile(g["dyn_nufus_pct"], 90)), 2),
            "dyn_nufus_pct_maks": round(float(g["dyn_nufus_pct"].max()), 2),
            "ek_gecikme_medyan_dk": round(float(ek_m.median()), 2) if len(ek_m) else 0.0,
            "ek_gecikme_p90_dk": round(float(np.percentile(ek_m, 90)), 2) if len(ek_m) else 0.0,
            "ek_gecikme_maks_dk": round(float(g["ek_maks_dk"].max()), 2) if g["ek_maks_dk"].notna().any() else 0.0,
        })
    t0_tbl = pd.DataFrame(t0_rows)
    t0_tbl.to_csv(TAB_DIR / "waset_wrset_s1b_t0_ozet_i.csv", index=False)
    print("\n=== A1) S1B t0=0..90 dk ÖZETİ (MEDYAN / P90 / MAKS, ORTALAMA YOK) ===")
    print(t0_tbl.to_string(index=False))

    # Nokta bazlı tablo (t0=45 dk için)
    sub45 = rec_df[rec_df["t0_min"] == 45].copy()
    pt_rows = []
    for pid, g in sub45.groupby("point_id", sort=False):
        c30 = g["core_30m_dk"].dropna()
        wrow = g.loc[g["dyn_nufus_pct"].idxmax()]
        worst_cond = f"{wrow['period']}/{wrow['wind_source']}/{wrow['fuel_set']}/{wrow['moisture_level']}"
        pt_rows.append({
            "point_id": pid, "mahalle": g["mahalle"].iloc[0],
            "dist_core_m": g["dist_core_m"].iloc[0],
            "ulasti": int((g["core_durum_30m"] == "ulasti").sum()),
            "ufuk": int((g["core_durum_30m"] == "ufukta_ulasmadi").sum()),
            "yanmaz": int((g["core_durum_30m"] == "yanmaz_erisilemez").sum()),
            "en_erken_core_dk": round(float(c30.min()), 2) if len(c30) else np.nan,
            "core_medyan_dk": round(float(c30.median()), 2) if len(c30) else np.nan,
            "t45_dyn_nufus_medyan": round(float(g["dyn_nufus_pct"].median()), 2),
            "t45_dyn_nufus_p90": round(float(np.percentile(g["dyn_nufus_pct"], 90)), 2),
            "t45_dyn_nufus_maks": round(float(g["dyn_nufus_pct"].max()), 2),
            "en_agir_kosu": worst_cond,
        })
    pt_tbl = pd.DataFrame(pt_rows).sort_values("dist_core_m")
    pt_tbl.to_csv(TAB_DIR / "waset_wrset_s1b_nokta_i.csv", index=False)
    print("\n=== A2) S1B NOKTA BAZLI ÖZET (t0=45 dk) ===")
    print(pt_tbl.to_string(index=False))

    # Spearman korelasyonları ve mesafe sınıfı bazında dağılım
    fin_c = sub45.dropna(subset=["core_30m_dk"])
    rho_c, p_c = spearmanr(fin_c["dist_core_m"], fin_c["core_30m_dk"])
    rho_n, p_n = spearmanr(sub45["dist_core_m"], sub45["dyn_nufus_pct"])
    print(f"\n=== A3) SPEARMAN KORELASYONU (n_core={len(fin_c)}, n_dyn={len(sub45)}, t0=45) ===")
    print(f"  dist_core_m vs core_30m_dk: rho={rho_c:.4f}, p={p_c:.3e}")
    print(f"  dist_core_m vs t45_dyn_nufus_pct: rho={rho_n:.4f}, p={p_n:.3e}")

    sub45["mesafe_sinif"] = pd.cut(sub45["dist_core_m"], bins=[0, 700, 1200, 2000], labels=["300-700 m", "700-1200 m", "1200-1500 m"])
    cls_rows = []
    for cls, g in sub45.groupby("mesafe_sinif", observed=False):
        c30 = g["core_30m_dk"].dropna()
        cls_rows.append({
            "mesafe_sinif": str(cls), "n_kosu": len(g),
            "core_ulasti": int((g["core_durum_30m"] == "ulasti").sum()),
            "core_medyan_dk": round(float(c30.median()), 2) if len(c30) else np.nan,
            "core_p90_dk": round(float(np.percentile(c30, 90)), 2) if len(c30) else np.nan,
            "core_maks_dk": round(float(c30.max()), 2) if len(c30) else np.nan,
            "t45_dyn_nufus_medyan": round(float(g["dyn_nufus_pct"].median()), 2),
            "t45_dyn_nufus_p90": round(float(np.percentile(g["dyn_nufus_pct"], 90)), 2),
            "t45_dyn_nufus_maks": round(float(g["dyn_nufus_pct"].max()), 2),
        })
    print("\n=== A4) MESAFE SINIFI DAĞILIMI (t0=45 dk) ===")
    print(pd.DataFrame(cls_rows).to_string(index=False))


def main() -> None:
    t0 = time.perf_counter()
    ign_i, mat_i = build_s1b_inputs()
    print(f"S1B girdi hazır: {len(ign_i)} nokta, {len(mat_i)} koşu")
    m22.run_batch(
        mat_i, ign_i,
        TAB_DIR / "mtt_ozet_i.csv",
        TAB_DIR / "mtt_rota_varis_i.csv",
        RASTER_OUT_DIR,
        horizon_min=720.0,
    )
    analyze_s1b_47_48(ign_i)
    print(f"\n4.8-A TOPLAM SÜRE: {time.perf_counter() - t0:.2f} sn")


if __name__ == "__main__":
    main()
