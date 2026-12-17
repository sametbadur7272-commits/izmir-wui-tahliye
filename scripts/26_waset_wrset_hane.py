"""Aşama 4.7: Hane bazlı WASET ve WRSET karşılaştırması (kapasite/kuyruk YOK — SUMO öncesi).

Girdiler:
  - config.yaml (evacuation.t_uyari_min, evacuation.t_prep_min)
  - data/processed/buildings_{area}.gpkg (eligible_pop konutlar, pop_area_bina / pop_eq_bina)
  - data/processed/roads_{area}.graphml & .gpkg
  - outputs/tables/mtt_ozet_{e,f}.csv ve mtt_rota_varis_{e,f}.csv

Çıktılar (_g soneki, eski dosyalara dokunmaz):
  - outputs/tables/waset_wrset_ozet_nokta_g.csv
  - outputs/tables/waset_wrset_ozet_kosul_g.csv
  - outputs/tables/waset_wrset_hane_seyahat_g.csv
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"

_spec_v2 = importlib.util.spec_from_file_location(
    "mtt_v2_mod", ROOT / "scripts" / "21_mtt_izgara_ve_atesleme_v2.py"
)
v2 = importlib.util.module_from_spec(_spec_v2)
assert _spec_v2.loader is not None
_spec_v2.loader.exec_module(v2)


def compute_household_waset(
    path_edge_indices: np.ndarray,
    edge_varis_30m: np.ndarray,
) -> float:
    """Tek bir hanenin çıkış yolundaki segmentlerden en erken 30 m varış süresini (WASET, dk) döndürür."""
    if len(path_edge_indices) == 0:
        return float("nan")
    vals = edge_varis_30m[path_edge_indices]
    fin = vals[np.isfinite(vals)]
    if len(fin) == 0:
        return float("nan")
    return float(np.min(fin))


def compute_household_wrset(
    t_uyari_min: float,
    t_prep_min: float,
    t_seyahat_min: float,
) -> float:
    """WRSET = t_uyari + t_prep + serbest akış seyahat süresi (kapasite/kuyruk yok)."""
    return float(t_uyari_min) + float(t_prep_min) + float(t_seyahat_min)


def build_area_household_routes(area_key: str) -> tuple[pd.DataFrame, dict[int, list[tuple[int, int]]]]:
    """Her eligible_pop konut için kendi en kısa çıkış yolunu (snap_node -> nearest sink) ve serbest akış süresini çıkarır."""
    nbs = CFG["study_areas"][area_key]["neighborhoods"]
    bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
    konut = bld[bld["eligible_pop"] & bld["neighborhood"].isin(nbs)].copy().reset_index(drop=True)

    G = ox.load_graphml(PROC_DIR / f"roads_{area_key}.graphml")
    for _, _, _, data in G.edges(keys=True, data=True):
        hw = v2._clean_hw(data.get("highway", "unclassified"))
        sp = data.get("maxspeed")
        try:
            sp_val = float(str(sp).split()[0]) if sp else None
        except ValueError:
            sp_val = None
        if sp_val is None or sp_val <= 0:
            sp_val = float(v2.DEFAULT_SPEED.get(hw, 30.0))
        data["travel_time_s"] = float(data.get("length", 0.0)) / (sp_val / 3.6)

    study_gpkg = PROC_DIR / "study_areas.gpkg"
    cal_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")
    wui_gdf = gpd.read_file(study_gpkg, layer="wui_aday_bandi")
    nodes_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="nodes")
    edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="edges")

    cal_poly = cal_gdf[cal_gdf["study_area"] == area_key].geometry.iloc[0]
    wui_500 = wui_gdf[wui_gdf["study_area"] == area_key].geometry.iloc[0].buffer(500.0)
    outside_nodes = set(nodes_gdf[~nodes_gdf.within(wui_500)]["osmid"])
    cross_edges = edges_gdf[edges_gdf.intersects(wui_500.boundary)]
    e2b = (set(cross_edges["u"]).union(set(cross_edges["v"]))) & outside_nodes

    all_sinks = set(e2b)
    if area_key == "buca":
        b_edges = edges_gdf[edges_gdf.intersects(cal_poly.boundary) & edges_gdf["highway"].apply(lambda x: v2._clean_hw(x) in v2.ARTERIAL_HW)]
        e1 = set(b_edges["u"]).union(set(b_edges["v"]))
        c_art = cross_edges[cross_edges["highway"].apply(lambda x: v2._clean_hw(x) in v2.ARTERIAL_HW)]
        e2a = (set(c_art["u"]).union(set(c_art["v"]))) & outside_nodes
        all_sinks |= e1 | e2a | v2.E3_SINKS

    pts = konut.geometry.representative_point()
    snap_nodes = ox.distance.nearest_nodes(G, pts.x.values, pts.y.values)

    G_rev = G.reverse(copy=False)
    dists, paths = nx.multi_source_dijkstra(G_rev, all_sinks, weight="travel_time_s")

    snap_paths: dict[int, list[tuple[int, int]]] = {}
    t_seyahat_dk = np.full(len(konut), np.nan, dtype=np.float64)
    for i, sn in enumerate(snap_nodes):
        sn_i = int(sn)
        if sn_i in dists:
            t_seyahat_dk[i] = float(dists[sn_i]) / 60.0
            if sn_i not in snap_paths:
                p = paths[sn_i]
                snap_paths[sn_i] = [(int(b), int(a)) for a, b in zip(p[:-1], p[1:])]

    df_h = pd.DataFrame({
        "area": area_key,
        "mahalle": konut["neighborhood"].astype(str).values,
        "snap_node": [int(s) for s in snap_nodes],
        "t_seyahat_dk": t_seyahat_dk,
        "pop_area_bina": konut["pop_area_bina"].astype(float).values,
        "pop_eq_bina": konut["pop_eq_bina"].astype(float).values,
    })
    return df_h, snap_paths


def evaluate_dataset(
    tag: str,
    ozet_csv: Path,
    rota_csv: Path,
    area_houses: dict[str, pd.DataFrame],
    area_snap_paths: dict[str, dict[int, list[tuple[int, int]]]],
    t_uyari_list: list[float],
    t_prep_list: list[float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bir MTT çıktı seti (_e veya _f) için hane bazlı WASET vs WRSET hesaplar."""
    ozet = pd.read_csv(ozet_csv)
    if "sensitivity_case" in ozet.columns and tag == "ana_matris_e":
        ozet = ozet[ozet["sensitivity_case"] == "ana"].copy()

    rota = pd.read_csv(
        rota_csv,
        usecols=["run_id", "area", "u", "v", "varis_30m_dk"],
    )

    # Alan bazında benzersiz (u, v) kenar dizini + snap_node -> kenar indeks listesi
    area_edge_idx: dict[str, dict[tuple[int, int], int]] = {}
    area_snap_eidx: dict[str, dict[int, np.ndarray]] = {}
    area_mah_grp: dict[tuple[str, str], dict] = {}

    for area, hdf in area_houses.items():
        sub_r = rota[rota["area"] == area][["u", "v"]].drop_duplicates()
        emap = {(int(r.u), int(r.v)): idx for idx, r in enumerate(sub_r.itertuples(index=False))}
        area_edge_idx[area] = emap
        s_eidx = {}
        for sn, edges in area_snap_paths[area].items():
            idxs = [emap[e] for e in edges if e in emap]
            s_eidx[sn] = np.array(idxs, dtype=np.int32)
        area_snap_eidx[area] = s_eidx

        for mah, mdf in hdf.groupby("mahalle"):
            # Her mahalledeki benzersiz snap_node'ların hane sayısı ve nüfus ağırlıkları
            agg = mdf.groupby("snap_node", as_index=False).agg(
                n_hane=("t_seyahat_dk", "count"),
                t_seyahat_dk=("t_seyahat_dk", "first"),
                pop=("pop_area_bina", "sum"),
            )
            area_mah_grp[(area, str(mah))] = {
                "snap_nodes": agg["snap_node"].values,
                "n_hane": agg["n_hane"].values,
                "t_seyahat_dk": agg["t_seyahat_dk"].values,
                "pop": agg["pop"].values,
                "tot_hane": int(agg["n_hane"].sum()),
                "tot_pop": float(agg["pop"].sum()),
            }

    # run_id -> (edge_idx, varis_30m_dk) gruplaması
    rota_groups = {str(rid): grp for rid, grp in rota.groupby("run_id", sort=False)}
    run_records = []

    for row in ozet.itertuples(index=False):
        rid = str(row.run_id)
        area = str(row.area)
        mah = str(row.mahalle)
        pid = str(row.point_id)
        core_yanmaz = str(row.core_durum_30m) == "yanmaz_erisilemez"

        emap = area_edge_idx[area]
        e_arr = np.full(len(emap), np.nan, dtype=np.float64)
        rg = rota_groups[rid]
        for rr in rg.itertuples(index=False):
            ei = emap.get((int(rr.u), int(rr.v)))
            if ei is not None and pd.notna(rr.varis_30m_dk):
                e_arr[ei] = float(rr.varis_30m_dk)

        mg = area_mah_grp[(area, mah)]
        s_eidx = area_snap_eidx[area]
        waset_sn = np.array([
            compute_household_waset(s_eidx.get(int(sn), np.empty(0, dtype=np.int32)), e_arr)
            for sn in mg["snap_nodes"]
        ])

        has_waset = np.isfinite(waset_sn)
        # Her (t_uyari, t_prep) için hane & nüfus sayımı
        for tu in t_uyari_list:
            for tp in t_prep_list:
                wrset_sn = tu + tp + mg["t_seyahat_dk"]
                valid_both = has_waset & np.isfinite(wrset_sn)
                marj_sn = waset_sn[valid_both] - wrset_sn[valid_both]
                fail_sn = marj_sn < 0.0

                n_ulasan_hane = int(mg["n_hane"][valid_both].sum())
                n_sansurlu_hane = int(mg["n_hane"][~has_waset & np.isfinite(wrset_sn)].sum())
                n_fail_hane = int(mg["n_hane"][valid_both][fail_sn].sum())
                pop_fail = float(mg["pop"][valid_both][fail_sn].sum())
                tot_pop = mg["tot_pop"]

                run_records.append({
                    "veri_seti": tag,
                    "run_id": rid,
                    "mahalle": mah,
                    "point_id": pid,
                    "scenario": str(row.scenario),
                    "period": str(row.period),
                    "wind_source": str(row.wind_source),
                    "fuel_set": str(row.fuel_set),
                    "moisture_level": str(row.moisture_level),
                    "t_uyari_min": tu,
                    "t_prep_min": tp,
                    "cekirdek_yanmaz_sinif": core_yanmaz,
                    "toplam_hane": mg["tot_hane"],
                    "toplam_nufus": round(tot_pop, 1),
                    "waset_ulasan_hane": n_ulasan_hane,
                    "waset_ufuk_sansurlu_hane": n_sansurlu_hane,
                    "saglanmayan_hane": n_fail_hane,
                    "saglanmayan_nufus_oran_pct": round(100.0 * pop_fail / tot_pop, 2) if tot_pop > 0 else 0.0,
                    "marj_medyan_ulasan_dk": round(float(np.median(marj_sn)), 2) if len(marj_sn) else np.nan,
                    "marj_min_dk": round(float(np.min(marj_sn)), 2) if len(marj_sn) else np.nan,
                })

    res_df = pd.DataFrame(run_records)

    # Nokta × (t_uyari, t_prep) özeti (kapasite/kuyruk YOK; sansürlüler medyan marj dışında)
    pt_rows = []
    for (pid, mah, tu, tp), g in res_df.groupby(["point_id", "mahalle", "t_uyari_min", "t_prep_min"], sort=False):
        n_ym_run = int(g["cekirdek_yanmaz_sinif"].sum())
        non_ym = g[~g["cekirdek_yanmaz_sinif"]]
        n_ul_run = int((non_ym["waset_ulasan_hane"] > 0).sum())
        n_uf_run = int((non_ym["waset_ulasan_hane"] == 0).sum())
        ul_g = non_ym[non_ym["waset_ulasan_hane"] > 0]
        pt_rows.append({
            "veri_seti": tag,
            "mahalle": mah,
            "point_id": pid,
            "t_uyari_min": tu,
            "t_prep_min": tp,
            "n_kosu": len(g),
            "kosu_waset_ulasan": n_ul_run,
            "kosu_ufuk_sansurlu": n_uf_run,
            "kosu_yanmaz_sinif": n_ym_run,
            "ort_saglanmayan_hane_ulasan": round(float(ul_g["saglanmayan_hane"].mean()), 1) if len(ul_g) else 0.0,
            "maks_saglanmayan_hane": int(non_ym["saglanmayan_hane"].max()) if len(non_ym) else 0,
            "maks_saglanmayan_nufus_pct": round(float(non_ym["saglanmayan_nufus_oran_pct"].max()), 2) if len(non_ym) else 0.0,
            "medyan_marj_ulasan_dk_sansur_haric": round(float(ul_g["marj_medyan_ulasan_dk"].median()), 2) if len(ul_g) else np.nan,
            "min_marj_dk": round(float(ul_g["marj_min_dk"].min()), 2) if len(ul_g) else np.nan,
        })

    # Koşul × (t_uyari, t_prep) özeti
    cond_rows = []
    for (per, wsrc, fset, mlvl, tu, tp), g in res_df.groupby(
        ["period", "wind_source", "fuel_set", "moisture_level", "t_uyari_min", "t_prep_min"], sort=False
    ):
        n_ym_run = int(g["cekirdek_yanmaz_sinif"].sum())
        non_ym = g[~g["cekirdek_yanmaz_sinif"]]
        n_ul_run = int((non_ym["waset_ulasan_hane"] > 0).sum())
        n_uf_run = int((non_ym["waset_ulasan_hane"] == 0).sum())
        ul_g = non_ym[non_ym["waset_ulasan_hane"] > 0]
        cond_rows.append({
            "veri_seti": tag,
            "period": per, "wind_source": wsrc, "fuel_set": fset, "moisture_level": mlvl,
            "t_uyari_min": tu, "t_prep_min": tp,
            "n_kosu": len(g),
            "kosu_waset_ulasan": n_ul_run,
            "kosu_ufuk_sansurlu": n_uf_run,
            "kosu_yanmaz_sinif": n_ym_run,
            "saglanmayan_hane_kosul_sayisi": int(non_ym["saglanmayan_hane"].sum()),
            "ort_saglanmayan_nufus_pct_ulasan": round(float(ul_g["saglanmayan_nufus_oran_pct"].mean()), 2) if len(ul_g) else 0.0,
            "medyan_marj_ulasan_dk_sansur_haric": round(float(ul_g["marj_medyan_ulasan_dk"].median()), 2) if len(ul_g) else np.nan,
            "min_marj_dk": round(float(ul_g["marj_min_dk"].min()), 2) if len(ul_g) else np.nan,
        })

    return pd.DataFrame(pt_rows), pd.DataFrame(cond_rows), res_df


def main() -> None:
    t0 = time.perf_counter()
    t_uyari_list = [float(x) for x in CFG["evacuation"]["t_uyari_min"]]
    t_prep_list = [float(x) for x in CFG["evacuation"]["t_prep_min"]]

    area_houses: dict[str, pd.DataFrame] = {}
    area_snap_paths: dict[str, dict[int, list[tuple[int, int]]]] = {}
    for area in ["bornova_yakakoy", "buca"]:
        hdf, sp = build_area_household_routes(area)
        area_houses[area] = hdf
        area_snap_paths[area] = sp
        print(f"Hane yolları ({area}): {len(hdf)} hane, {hdf['snap_node'].nunique()} tekil düğüm, medyan t_seyahat={hdf['t_seyahat_dk'].median():.2f} dk")

    pd.concat(area_houses.values(), ignore_index=True).to_csv(TAB_DIR / "waset_wrset_hane_seyahat_g.csv", index=False)

    pt_all, cond_all, run_all = [], [], []
    for tag, o_fn, r_fn in [
        ("ana_matris_e", "mtt_ozet_e.csv", "mtt_rota_varis_e.csv"),
        ("s5_esit_f", "mtt_ozet_f.csv", "mtt_rota_varis_f.csv"),
    ]:
        pt_df, cond_df, res_df = evaluate_dataset(
            tag, TAB_DIR / o_fn, TAB_DIR / r_fn,
            area_houses, area_snap_paths, t_uyari_list, t_prep_list,
        )
        pt_all.append(pt_df)
        cond_all.append(cond_df)
        run_all.append(res_df)

    pt_out = pd.concat(pt_all, ignore_index=True)
    cond_out = pd.concat(cond_all, ignore_index=True)
    run_out = pd.concat(run_all, ignore_index=True)
    pt_out.to_csv(TAB_DIR / "waset_wrset_ozet_nokta_g.csv", index=False)
    cond_out.to_csv(TAB_DIR / "waset_wrset_ozet_kosul_g.csv", index=False)
    run_out.to_csv(TAB_DIR / "waset_wrset_kosu_ozet_g.csv", index=False)

    print("\n=== ÖZET (KAPASİTE/KUYRUK YOK; MEDYAN MARJDA SANSÜRLÜLER DIŞARIDA BIRAKILMIŞTIR) ===")
    for tag in ["ana_matris_e", "s5_esit_f"]:
        sub = cond_out[(cond_out["veri_seti"] == tag) & (cond_out["t_uyari_min"].isin([0, 30, 60])) & (cond_out["t_prep_min"].isin([0, 30]))]
        print(f"\n--- {tag} (seçili t_uyari x t_prep) ---")
        print(sub.groupby(["t_uyari_min", "t_prep_min"])[["kosu_waset_ulasan", "kosu_ufuk_sansurlu", "kosu_yanmaz_sinif", "saglanmayan_hane_kosul_sayisi", "medyan_marj_ulasan_dk_sansur_haric", "min_marj_dk"]].agg({
            "kosu_waset_ulasan": "sum",
            "kosu_ufuk_sansurlu": "sum",
            "kosu_yanmaz_sinif": "sum",
            "saglanmayan_hane_kosul_sayisi": "sum",
            "medyan_marj_ulasan_dk_sansur_haric": "median",
            "min_marj_dk": "min",
        }).round(2).to_string())

    print(f"\n4.7 TOPLAM SÜRE: {time.perf_counter() - t0:.2f} sn")


if __name__ == "__main__":
    main()
