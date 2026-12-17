"""E3 düzeltmesi (8 sink, 11 geçiş koridoru, ref temizliği) ve Kaynaklar Merkez -> 2212699365 S2 testi."""

from __future__ import annotations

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

E3_SINKS = {2212699365, 2566123111, 33083153, 130237642, 130237709, 130237710, 282969187, 358703831}
DEFAULT_SPEED = CFG["roads"]["default_speed_kmh"]


def _clean_str(val) -> str:
    if isinstance(val, list):
        return "; ".join(str(x) for x in val if x)
    s = str(val or "").strip()
    if s.startswith("[") and s.endswith("]"):
        s = s.strip("[]").replace("'", "").replace('"', "")
    return s if s and s.lower() != "nan" else "-"


def main() -> None:
    # 1) e3_19_dugum_detay.csv güncelle (rol + ref temizliği)
    e3_csv = TAB_DIR / "e3_19_dugum_detay.csv"
    e3_df = pd.read_csv(e3_csv)
    e3_df["ref"] = e3_df["ref"].apply(_clean_str)
    e3_df["rol"] = e3_df["osmid"].apply(lambda x: "E3_sink" if int(x) in E3_SINKS else "gecis_koridoru")
    e3_df.to_csv(e3_csv, index=False, encoding="utf-8-sig")
    print("=== E3 DÜZELTİLMİŞ ROL DAĞILIMI ===")
    print(e3_df["rol"].value_counts().to_string())

    # 2) Kaynaklar Merkez en yoğun çekirdekten 2212699365'e en kısa yol
    G = ox.load_graphml(PROC_DIR / "roads_buca.graphml")
    for u, v, k, data in G.edges(keys=True, data=True):
        hw = _clean_str(data.get("highway", "unclassified")).split(";")[0].strip()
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
        data["speed_kmh_clean"] = sp_val
        data["speed_imputed"] = imp
        data["travel_time_s"] = float(data.get("length", 0.0)) / (sp_val / 3.6)

    bld = gpd.read_file(PROC_DIR / "buildings_buca.gpkg", layer="buildings")
    kay = bld[(bld["neighborhood"] == "Kaynaklar") & (bld["eligible_pop"])]
    center_pt = kay.geometry.representative_point().unary_union.centroid
    start_node = int(ox.distance.nearest_nodes(G, center_pt.x, center_pt.y))
    target_node = 2212699365

    path_nodes = nx.shortest_path(G, start_node, target_node, weight="travel_time_s")
    path_edges = []
    for u, v in zip(path_nodes[:-1], path_nodes[1:]):
        ed = min(G.get_edge_data(u, v).values(), key=lambda d: d["travel_time_s"])
        path_edges.append({
            "u": u,
            "v": v,
            "ad": _clean_str(ed.get("name")) if _clean_str(ed.get("name")) != "-" else "isimsiz",
            "ref": _clean_str(ed.get("ref")),
            "highway": _clean_str(ed.get("highway")),
            "uzunluk_m": round(float(ed.get("length", 0.0)), 1),
            "hiz_kmh": ed["speed_kmh_clean"],
            "imputed_hiz": ed["speed_imputed"],
        })
    p_df = pd.DataFrame(path_edges)
    p_df.to_csv(TAB_DIR / "kaynaklar_cikis_yolu_kenarlar.csv", index=False, encoding="utf-8-sig")
    print(f"\n=== KAYNAKLAR MERKEZ ({start_node}) -> {target_node} EN KISA YOL ({len(p_df)} KENAR, {p_df['uzunluk_m'].sum():.0f} m) ===")
    print(p_df[["ad", "highway", "uzunluk_m", "hiz_kmh", "imputed_hiz"]].to_string(index=False))

    # Edge-disjoint yol sayısı (yönsüz basit grafta)
    G_undir = nx.Graph(G.to_undirected())
    n_disjoint = nx.edge_connectivity(G_undir, start_node, target_node)
    print(f"\nKaynaklar Merkez -> {target_node} edge-disjoint yol sayısı: {n_disjoint}")

    # 3) S2 senaryosu: bu yolun kenarlarını kapat -> Kaynaklar konutlarının kalan E3 sink'lerine erişimi
    G_s2 = G.copy()
    for u, v in zip(path_nodes[:-1], path_nodes[1:]):
        if G_s2.has_edge(u, v):
            G_s2.remove_edges_from([(u, v, k) for k in list(G_s2[u][v].keys())])
        if G_s2.has_edge(v, u):
            G_s2.remove_edges_from([(v, u, k) for k in list(G_s2[v][u].keys())])

    # Konutların baz ve S2 en kısa süreleri
    pts = kay.geometry.representative_point()
    kay_nodes = ox.distance.nearest_nodes(G, pts.x.values, pts.y.values)

    G_rev = G.reverse(copy=False)
    G_s2_rev = G_s2.reverse(copy=False)
    base_dist = nx.multi_source_dijkstra_path_length(G_rev, E3_SINKS, weight="travel_time_s")
    s2_dist = nx.multi_source_dijkstra_path_length(G_s2_rev, E3_SINKS, weight="travel_time_s")

    t_base = np.array([base_dist.get(n, np.nan) for n in kay_nodes])
    t_s2 = np.array([s2_dist.get(n, np.nan) for n in kay_nodes])
    no_access_s2 = int(np.isnan(t_s2).sum())
    inc_mask = (~np.isnan(t_s2)) & (t_s2 > t_base + 1.0)
    print(f"\n=== S2 TESTİ (KAYNAKLAR YOLU KAPALI, {len(kay)} KONUT) ===")
    print(f"Çıkışa erişemeyen konut: {no_access_s2} | Süresi artan konut: {int(inc_mask.sum())} | "
          f"Medyan süre: {np.nanmedian(t_base)/60:.2f} dk -> {np.nanmedian(t_s2)/60:.2f} dk")


if __name__ == "__main__":
    main()
