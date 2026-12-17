"""Yakaköy düzeltilmiş inceleme: 1000 m tamponlu bina çekimi, okunaklı harita, node/986738401 ve alt ağ metrikleri."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import yaml
from shapely.geometry import Point, box

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRS_PROJ = CFG["crs_projected"]
CRS_GEO = CFG["crs_geographic"]

XLIM = (522000.0, 534000.0)
YLIM = (4256000.0, 4270000.0)


def main() -> None:
    study_gpkg = ROOT / "data" / "processed" / "study_areas.gpkg"
    mahalleler = gpd.read_file(study_gpkg, layer="mahalleler")
    yak = mahalleler[mahalleler["study_area"] == "bornova_yakakoy"].copy()
    yak_geom_proj = yak.geometry.iloc[0]

    # Harita kapsamı (EPSG:5253 -> EPSG:4326)
    map_box_proj = box(XLIM[0], YLIM[0], XLIM[1], YLIM[1])
    map_box_geo = gpd.GeoSeries([map_box_proj], crs=CRS_PROJ).to_crs(CRS_GEO).iloc[0]

    # 1) Çevre mahalleler (sadece admin_level==8 ve alan <= 5000 ha)
    adm_raw = ox.features_from_polygon(
        map_box_geo, tags={"boundary": "administrative", "admin_level": ["8", "9", "10"]}
    )
    adm_poly = adm_raw[adm_raw.geometry.type.isin(["Polygon", "MultiPolygon"])].to_crs(CRS_PROJ)
    adm_poly["area_ha"] = adm_poly.geometry.area / 10000.0

    excluded = adm_poly[adm_poly["area_ha"] > 5000.0]
    print("=== 1) HARİTADAN ÇIKARILAN >5000 HA POLİGONLAR ===")
    for idx, r in excluded.iterrows():
        print(f"  {idx} | name={r.get('name')} | admin_level={r.get('admin_level')} | area_ha={r['area_ha']:.1f}")

    # Sadece mahalle düzeyi (admin_level == "8" ve <= 5000 ha)
    mah_near = adm_poly[(adm_poly["admin_level"].astype(str) == "8") & (adm_poly["area_ha"] <= 5000.0)].copy()

    # Place düğümleri (harita penceresi içinde)
    places = ox.features_from_polygon(
        map_box_geo, tags={"place": ["village", "suburb", "neighbourhood", "quarter", "hamlet"]}
    )
    places_proj = places.to_crs(CRS_PROJ)

    # 2) node/986738401 (Yakaköy köy düğümü)
    yak_node_geo = Point(27.32164, 38.51206)
    if ("node", 986738401) in places_proj.index:
        yak_node_proj = places_proj.loc[("node", 986738401), "geometry"]
    else:
        yak_node_proj = gpd.GeoSeries([yak_node_geo], crs=CRS_GEO).to_crs(CRS_PROJ).iloc[0]

    in_yak = bool(yak_node_proj.within(yak_geom_proj))
    print("\n=== 2) NODE/986738401 KONUM VE POINT-IN-POLYGON ===")
    print(f"EPSG:5253: X={yak_node_proj.x:.2f}, Y={yak_node_proj.y:.2f} | Yakaköy poligonu içinde mi: {in_yak}")

    # 3) Yakaköy poligonu + 1000 m tamponundan binaları çek
    buf1000_proj = yak_geom_proj.buffer(1000.0)
    buf1000_geo = gpd.GeoSeries([buf1000_proj], crs=CRS_PROJ).to_crs(CRS_GEO).iloc[0]
    print("\nYakaköy + 1000 m tamponu için OSM binaları çekiliyor...")
    bld_raw = ox.features_from_polygon(buf1000_geo, tags={"building": True})
    bld = bld_raw[bld_raw.geometry.type.isin(["Polygon", "MultiPolygon"])].to_crs(CRS_PROJ).copy()
    bld_pts = bld.geometry.representative_point()

    in_mask = bld_pts.within(yak_geom_proj)
    n_in = int(in_mask.sum())
    n_out = int((~in_mask).sum())
    print("=== 3) YAKAKÖY + 1000 M TAMPON BİNA SAYILARI ===")
    print(f"Toplam: {len(bld)} | Poligon içi: {n_in} | Poligon dışı (1000 m tampon): {n_out}")

    # Köy düğümüne en yakın 200 bina uzaklığı
    dists = bld_pts.distance(yak_node_proj).sort_values()
    d200 = dists.iloc[:200]
    print(
        f"node/986738401 -> en yakın 200 bina: ort={d200.mean():.1f} m, medyan={d200.median():.1f} m, maks={d200.max():.1f} m"
    )

    # 250 m ızgara
    cell = 250.0
    xs = np.arange(XLIM[0], XLIM[1] + cell, cell)
    ys = np.arange(YLIM[0], YLIM[1] + cell, cell)
    grid_cells = [box(x, y, x + cell, y + cell) for x in xs[:-1] for y in ys[:-1]]
    grid = gpd.GeoDataFrame({"geometry": grid_cells}, crs=CRS_PROJ)
    joined = gpd.sjoin(gpd.GeoDataFrame(geometry=bld_pts, crs=CRS_PROJ), grid, how="inner", predicate="within")
    counts = joined.groupby("index_right").size()
    grid["bina_sayisi"] = grid.index.map(counts).fillna(0)
    grid_nz = grid[grid["bina_sayisi"] > 0].copy()

    max_cell = grid_nz.loc[grid_nz["bina_sayisi"].idxmax()]
    mc = max_cell.geometry.centroid
    print(
        f"En yoğun 250 m hücre: X={mc.x:.1f}, Y={mc.y:.1f} (EPSG:5253), bina sayısı={int(max_cell['bina_sayisi'])}, "
        f"Yakaköy içi mi={bool(mc.within(yak_geom_proj))}, node/986738401'e uzaklık={mc.distance(yak_node_proj):.1f} m"
    )

    # 4) Yalnızca Yakaköy binalarına hizmet eden alt ağ (Kemalpaşa tarafı hariç)
    G_proj = ox.load_graphml(ROOT / "data" / "processed" / "roads_bornova_yakakoy.graphml")
    nodes_gdf, _ = ox.graph_to_gdfs(G_proj)

    # Poligon içindeki düğümler + Yakaköy içi binalara en yakın yol düğümleri
    yak_bld_pts = bld_pts[in_mask]
    nearest_nodes = set(ox.distance.nearest_nodes(G_proj, yak_bld_pts.x.values, yak_bld_pts.y.values))
    poly_nodes = set(nodes_gdf[nodes_gdf.within(yak_geom_proj)].index)
    # Kemalpaşa'ya taşmadan yalnızca Yakaköy poligonu içi + en yakın hizmet düğümleri
    service_nodes = poly_nodes | nearest_nodes

    G_sub = nx.Graph(G_proj.subgraph(service_nodes).to_undirected())
    n_nodes = G_sub.number_of_nodes()
    n_edges = G_sub.number_of_edges()
    comps = sorted([len(c) for c in nx.connected_components(G_sub)], reverse=True)
    deg1 = [n for n, d in G_sub.degree() if d == 1]
    all_bridges = list(nx.bridges(G_sub))
    art_pts = list(nx.articulation_points(G_sub))

    meaningful = []
    for u, v in all_bridges:
        if G_sub.degree(u) == 1 or G_sub.degree(v) == 1:
            continue
        G_sub.remove_edge(u, v)
        cu = len(nx.node_connected_component(G_sub, u))
        cv = len(nx.node_connected_component(G_sub, v))
        G_sub.add_edge(u, v)
        if min(cu, cv) >= 5:
            meaningful.append((u, v, min(cu, cv)))

    print("\n=== 4) YALNIZCA YAKAKÖY HİZMET ALT AĞI (KEMALPAŞA HARİÇ) ===")
    print(
        f"Düğüm: {n_nodes} | Kenar: {n_edges} | Bileşen: {len(comps)} (en büyük %{comps[0]/n_nodes*100:.1f}) | "
        f"Çıkmaz: {len(deg1)} (%{len(deg1)/n_nodes*100:.2f}) | Toplam köprü: {len(all_bridges)} | "
        f"Anlamlı köprü (min>=5): {len(meaningful)} | Eklem noktası: {len(art_pts)}"
    )

    # 1) Yenilenmiş okunaklı harita
    fig, ax = plt.subplots(figsize=(11, 12), dpi=150)
    grid_nz.plot(
        ax=ax,
        column="bina_sayisi",
        cmap="YlOrRd",
        alpha=0.82,
        legend=True,
        legend_kwds={"label": "Bina Sayısı (250×250 m hücre)", "shrink": 0.65},
    )
    mah_near.boundary.plot(ax=ax, color="#1565c0", linewidth=1.1, linestyle="--", label="Çevre Mahalleler (admin_level=8)")
    yak.boundary.plot(ax=ax, color="#b71c1c", linewidth=2.4, label="Yakaköy Poligonu (relation/10357613)")

    # node/986738401 vurgulu
    ax.scatter(yak_node_proj.x, yak_node_proj.y, color="#000000", s=70, marker="*", zorder=8, label="Yakaköy düğümü (node/986738401)")

    # Diğer place düğümleri (çakışmayı azaltmak için harita içi ve min 600 m aralıkla etiketle)
    placed_pts = [(yak_node_proj.x, yak_node_proj.y)]
    ax.annotate(
        "Yakaköy (köy)",
        xy=(yak_node_proj.x, yak_node_proj.y),
        xytext=(6, 8),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#b71c1c", alpha=0.9),
        zorder=9,
    )

    for idx, r in places_proj.iterrows():
        if idx == ("node", 986738401):
            continue
        nm = r.get("name")
        if pd.isna(nm):
            continue
        pt = r.geometry.representative_point()
        if not (XLIM[0] + 300 <= pt.x <= XLIM[1] - 300 and YLIM[0] + 300 <= pt.y <= YLIM[1] - 300):
            continue
        if any(np.hypot(pt.x - px, pt.y - py) < 650 for px, py in placed_pts):
            continue
        placed_pts.append((pt.x, pt.y))
        ax.scatter(pt.x, pt.y, color="#263238", s=22, zorder=7)
        ax.annotate(
            str(nm),
            xy=(pt.x, pt.y),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
            color="#263238",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#90a4ae", alpha=0.85),
            zorder=8,
        )

    ax.set_xlim(XLIM)
    ax.set_ylim(YLIM)
    ax.set_aspect("equal")
    ax.set_title("Yakaköy: Mahalle Sınırları, 250 m Bina Yoğunluğu (1 km Tampon) ve Yerleşimler", fontsize=12, fontweight="bold")
    ax.set_xlabel("Doğu (m, EPSG:5253)")
    ax.set_ylabel("Kuzey (m, EPSG:5253)")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    out_png = ROOT / "outputs" / "maps" / "02e_yakakoy_inceleme.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Yenilenmiş harita kaydedildi: {out_png}")


if __name__ == "__main__":
    main()
