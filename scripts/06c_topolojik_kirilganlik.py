"""Aşama 3: Tüm çıkış tanımları (E1, E2a, E2b, E3) için statik topolojik kırılganlık göstergeleri (a-e)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRS_PROJ = CFG["crs_projected"]
PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"

DEFAULT_SPEED = CFG["roads"]["default_speed_kmh"]
ARTERIAL_HW = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
E3_SINKS = {2212699365, 2566123111, 33083153, 130237642, 130237709, 130237710, 282969187, 358703831}


def _clean(val) -> str:
    if isinstance(val, list):
        return "; ".join(str(x) for x in val if x)
    s = str(val or "").strip()
    return s if s and s.lower() != "nan" else "-"


def weighted_q(vals: np.ndarray, wts: np.ndarray, q: float) -> float:
    m = np.isfinite(vals) & np.isfinite(wts) & (wts > 0)
    if not m.any():
        return float("nan")
    v, w = vals[m], wts[m]
    idx = np.argsort(v)
    v, w = v[idx], w[idx]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def prep_graph(area_key: str) -> tuple[nx.MultiDiGraph, float]:
    G = ox.load_graphml(PROC_DIR / f"roads_{area_key}.graphml")
    imp_cnt = 0
    tot_cnt = 0
    for u, v, k, data in G.edges(keys=True, data=True):
        tot_cnt += 1
        hw = _clean(data.get("highway", "unclassified")).split(";")[0].strip()
        sp = data.get("maxspeed")
        try:
            sp_val = float(str(sp).split()[0]) if sp else None
            imp = False
        except ValueError:
            sp_val = None
            imp = True
        if sp_val is None or sp_val <= 0:
            sp_val = float(DEFAULT_SPEED.get(hw, 30.0))
            imp = True
        if imp:
            imp_cnt += 1
        data["speed_kmh_clean"] = sp_val
        data["travel_time_s"] = float(data.get("length", 0.0)) / (sp_val / 3.6)
    return G, round(imp_cnt / tot_cnt * 100.0, 2) if tot_cnt else 0.0


def get_sinks(area_key: str, calisma_poly, wui_poly, nodes_gdf, edges_gdf) -> dict[str, set]:
    wui_500 = wui_poly.buffer(500.0)
    outside_nodes = set(nodes_gdf[~nodes_gdf.within(wui_500)]["osmid"])
    cross_edges = edges_gdf[edges_gdf.intersects(wui_500.boundary)]
    e2b = (set(cross_edges["u"]).union(set(cross_edges["v"]))) & outside_nodes

    if area_key == "buca":
        b_edges = edges_gdf[edges_gdf.intersects(calisma_poly.boundary) & edges_gdf["highway"].apply(lambda x: _clean(x).split(";")[0] in ARTERIAL_HW)]
        e1 = set(b_edges["u"]).union(set(b_edges["v"]))
        c_art = cross_edges[cross_edges["highway"].apply(lambda x: _clean(x).split(";")[0] in ARTERIAL_HW)]
        e2a = (set(c_art["u"]).union(set(c_art["v"]))) & outside_nodes
        return {"E1_sinir_ana_arter": e1, "E2a_cordon_secondary+": e2a, "E2b_cordon_tum": e2b, "E3_duzeltilmis_8sink": E3_SINKS}
    return {"E2b_cordon_tum": e2b}


def main() -> None:
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")
    wui_gdf = gpd.read_file(study_gpkg, layer="wui_aday_bandi")

    summary_rows = []
    bridge_top10_rows = []
    eb_top15_rows = []

    for _, row in calisma_gdf.iterrows():
        area_key = row["study_area"]
        G, imp_pct = prep_graph(area_key)
        nodes_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="nodes")
        edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="edges")
        bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
        konut = bld[bld["eligible_pop"]].copy()
        pts = konut.geometry.representative_point()
        konut["snap_node"] = ox.distance.nearest_nodes(G, pts.x.values, pts.y.values)

        # B yöntemi P95 tavanlı duyarlılık
        cap = konut["area_m2"].quantile(0.95)
        konut["area_cap"] = konut["area_m2"].clip(upper=cap)
        konut["pop_B_cap"] = 0.0
        for nb in konut["neighborhood"].dropna().unique():
            m = konut["neighborhood"] == nb
            tot_pop = float(konut.loc[m, "pop_eq_bina"].sum())
            konut.loc[m, "pop_B_cap"] = konut.loc[m, "area_cap"] / konut.loc[m, "area_cap"].sum() * tot_pop

        sinks_map = get_sinks(area_key, row.geometry, wui_gdf[wui_gdf["study_area"] == area_key].geometry.iloc[0], nodes_gdf, edges_gdf)
        G_rev = G.reverse(copy=False)
        G_undir = nx.Graph(G.to_undirected())

        # Anlamlı köprüler (min >= 5 düğüm)
        meaningful_bridges = []
        for u, v in nx.bridges(G_undir):
            if G_undir.degree(u) == 1 or G_undir.degree(v) == 1:
                continue
            G_undir.remove_edge(u, v)
            cu = len(nx.node_connected_component(G_undir, u))
            cv = len(nx.node_connected_component(G_undir, v))
            G_undir.add_edge(u, v)
            if min(cu, cv) >= 5:
                meaningful_bridges.append((u, v))

        for sname, snodes in sinks_map.items():
            # (a) En kısa yol süresi (serbest akış, yönlü ağ)
            dists, paths = nx.multi_source_dijkstra(G_rev, snodes, weight="travel_time_s")
            t_sec = np.array([dists.get(n, np.nan) for n in konut["snap_node"]])
            t_min = t_sec / 60.0

            wA = konut["pop_eq_bina"].values
            wB = konut["pop_B_cap"].values
            summary_rows.append({
                "study_area": area_key,
                "cikis_tanimi": sname,
                "sink_sayisi": len(snodes),
                "imputed_hiz_pct": imp_pct,
                "A_medyan_dk": round(weighted_q(t_min, wA, 0.50), 2),
                "A_p95_dk": round(weighted_q(t_min, wA, 0.95), 2),
                "A_maks_dk": round(float(np.nanmax(t_min)), 2),
                "B_cap_medyan_dk": round(weighted_q(t_min, wB, 0.50), 2),
                "B_cap_p95_dk": round(weighted_q(t_min, wB, 0.95), 2),
            })

            # (e) Nüfus ağırlıklı edge betweenness (çıkış yönlü talep — ön gösterge)
            ecount = Counter()
            for sn, pop_val in zip(konut["snap_node"], wA):
                if sn in paths:
                    p = paths[sn]  # sink -> sn
                    for a, b in zip(p[:-1], p[1:]):
                        ecount[(b, a)] += float(pop_val)
            for (u, v), load in ecount.most_common(15):
                ed = min(G.get_edge_data(u, v).values(), key=lambda d: d["travel_time_s"])
                eb_top15_rows.append({
                    "study_area": area_key,
                    "cikis_tanimi": sname,
                    "u": u, "v": v,
                    "ad": _clean(ed.get("name")),
                    "highway": _clean(ed.get("highway")),
                    "talep_kisi_on_gosterge": round(load, 1),
                })

            # (c) Anlamlı köprüler kapatıldığında erişemeyen konut/nüfus (en kötü 10)
            if sname in {"E3_duzeltilmis_8sink", "E2b_cordon_tum"}:
                G_tmp = G_rev.copy()
                for u, v in meaningful_bridges:
                    removed = []
                    for a, b in [(u, v), (v, u)]:
                        if G_tmp.has_edge(a, b):
                            for k, d in list(G_tmp[a][b].items()):
                                removed.append((a, b, k, d))
                            G_tmp.remove_edges_from([(a, b, k) for a, b, k, _ in removed if a == a])
                    reach = set()
                    for sn in snodes:
                        if sn in G_tmp:
                            reach.update(nx.descendants(G_tmp, sn))
                            reach.add(sn)
                    lost_mask = ~konut["snap_node"].isin(reach)
                    n_lost = int(lost_mask.sum())
                    if n_lost > 0:
                        nd = nodes_gdf[nodes_gdf["osmid"] == u].iloc[0]
                        ed = G.get_edge_data(u, v) or G.get_edge_data(v, u)
                        ed0 = next(iter(ed.values()))
                        bridge_top10_rows.append({
                            "study_area": area_key,
                            "cikis_tanimi": sname,
                            "u": u, "v": v,
                            "ad": _clean(ed0.get("name")),
                            "highway": _clean(ed0.get("highway")),
                            "X_5253": round(float(nd.geometry.x), 1),
                            "Y_5253": round(float(nd.geometry.y), 1),
                            "erisim_kaybeden_konut": n_lost,
                            "erisim_kaybeden_nufus_A": round(float(konut.loc[lost_mask, "pop_eq_bina"].sum()), 1),
                        })
                    for a, b, k, d in removed:
                        G_tmp.add_edge(a, b, key=k, **d)

    s_df = pd.DataFrame(summary_rows)
    s_df.to_csv(TAB_DIR / "asama3_kirilganlik_ozet.csv", index=False, encoding="utf-8-sig")
    print("=== (a) ÇIKIŞA EN KISA YOL SÜRESİ (NÜFUS AĞIRLIKLI) ===")
    print(s_df.to_string(index=False))

    if bridge_top10_rows:
        b_df = pd.DataFrame(bridge_top10_rows).sort_values(["study_area", "erisim_kaybeden_nufus_A"], ascending=[True, False])
        b_df.groupby("study_area").head(10).to_csv(TAB_DIR / "kopru_en_kotu_10.csv", index=False, encoding="utf-8-sig")
        print("\n=== (c) EN KÖTÜ KÖPRÜ KENARLAR (İLK 5 / ALAN) ===")
        print(b_df.groupby("study_area").head(5)[["study_area", "ad", "highway", "erisim_kaybeden_konut", "erisim_kaybeden_nufus_A"]].to_string(index=False))

    if eb_top15_rows:
        pd.DataFrame(eb_top15_rows).to_csv(TAB_DIR / "edge_betweenness_ilk15_on_gosterge.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
