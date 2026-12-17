"""Aşama 2.4 ek analizler: Bina-bazlı WUI, temiz uzunluk-ağırlıklı yol eğimi, Yakaköy dış binalar ve çıkmaz dökümü."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRS_PROJ = CFG["crs_projected"]
CRS_GEO = CFG["crs_geographic"]
PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    idx = np.argsort(values)
    v = values[idx]
    w = weights[idx]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def analyze_wui_buildings() -> pd.DataFrame:
    """(2) Her mahalle için WorldCover yanıcı (10,20,30) 100/200/500 m ve OSM orman 200 m bina sayıları."""
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    mahalleler = gpd.read_file(study_gpkg, layer="mahalleler")
    orman = gpd.read_file(study_gpkg, layer="orman")
    orman_200 = orman.geometry.buffer(200.0).union_all()

    rows = []
    for area_key in CFG["study_areas"].keys():
        bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
        lc_path = PROC_DIR / f"landcover_{area_key}.tif"

        with rasterio.open(lc_path) as src:
            lc = src.read(1)
            tr = src.transform
            px_m = abs(tr.a)
            # Yanıcı arazi örtüsü: 10 (Tree cover), 20 (Shrubland), 30 (Grassland)
            comb_mask = np.isin(lc, [10, 20, 30])
            # En yakın yanıcı piksele Öklid mesafesi (metre)
            dist_m = distance_transform_edt(~comb_mask) * px_m

            pts = bld.geometry.representative_point()
            # Raster indeksleri
            rc = [src.index(pt.x, pt.y) for pt in pts]
            bld_dist_wc = np.array(
                [
                    dist_m[r, c] if (0 <= r < dist_m.shape[0] and 0 <= c < dist_m.shape[1]) else np.nan
                    for r, c in rc
                ]
            )

        bld["dist_wc_m"] = bld_dist_wc
        bld["in_osm_orman_200"] = bld.geometry.representative_point().within(orman_200)

        for nb in mahalleler[mahalleler["study_area"] == area_key]["target_name"].tolist():
            sub = bld[bld["neighborhood"] == nb]
            tot = len(sub)
            d100 = int((sub["dist_wc_m"] <= 100.0).sum())
            d200 = int((sub["dist_wc_m"] <= 200.0).sum())
            d500 = int((sub["dist_wc_m"] <= 500.0).sum())
            osm200 = int(sub["in_osm_orman_200"].sum())
            rows.append(
                {
                    "study_area": area_key,
                    "mahalle": nb,
                    "toplam_bina": tot,
                    "wc_100m_sayi": d100,
                    "wc_100m_oran_pct": round(d100 / tot * 100.0, 2) if tot else 0.0,
                    "wc_200m_sayi": d200,
                    "wc_200m_oran_pct": round(d200 / tot * 100.0, 2) if tot else 0.0,
                    "wc_500m_sayi": d500,
                    "wc_500m_oran_pct": round(d500 / tot * 100.0, 2) if tot else 0.0,
                    "osm_orman_200m_sayi": osm200,
                    "osm_orman_200m_oran_pct": round(osm200 / tot * 100.0, 2) if tot else 0.0,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / "wui_bina_karsilastirma.csv", index=False, encoding="utf-8-sig")
    print("=== (2) BİNA-BAZLI WUI KARŞILAŞTIRMA ===")
    print(df.to_string(index=False))
    return df


def analyze_clean_road_grades() -> pd.DataFrame:
    """(3) <60 m kenarları işaretler/ayırır, bridge/tunnel hariç tutar, uzunluk ağırlıklı eğim verir."""
    rows = []
    for area_key in CFG["study_areas"].keys():
        edges = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="edges")
        for col in ["bridge", "tunnel"]:
            if col not in edges.columns:
                edges[col] = None

        is_bt = edges["bridge"].astype(str).str.lower().eq("yes") | edges["tunnel"].astype(str).str.lower().eq("yes")
        edges["length_m"] = pd.to_numeric(edges["length"], errors="coerce")
        edges["short_lt_60m"] = edges["length_m"] < 60.0

        clean = edges[(~is_bt) & (~edges["short_lt_60m"]) & edges["grade_abs_pct"].notna() & (edges["length_m"] > 0)].copy()
        vals = clean["grade_abs_pct"].values
        wts = clean["length_m"].values

        rows.append(
            {
                "study_area": area_key,
                "toplam_kenar": int(len(edges)),
                "bridge_tunnel_haric": int(is_bt.sum()),
                "kisa_lt60m_haric": int(edges["short_lt_60m"].sum()),
                "temiz_kenar": int(len(clean)),
                "temiz_uzunluk_km": round(float(wts.sum() / 1000.0), 2),
                "uzunluk_ag_ort_egim_pct": round(float(np.average(vals, weights=wts)), 2),
                "uzunluk_ag_medyan_pct": round(weighted_quantile(vals, wts, 0.50), 2),
                "uzunluk_ag_p95_pct": round(weighted_quantile(vals, wts, 0.95), 2),
                "uzunluk_ag_gt10pct_oran": round(float(wts[vals > 10.0].sum() / wts.sum() * 100.0), 2),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / "yol_egimi_temiz_ozet.csv", index=False, encoding="utf-8-sig")
    print("\n=== (3) TEMİZ UZUNLUK AĞIRLIKLI YOL EĞİMİ ===")
    print(df.to_string(index=False))
    return df


def analyze_yakakoy_details() -> None:
    """(4) 833 dış binanın Kemalpaşa mahalleleri içindeki sayısı ve 58 çıkmazın highway dökümü."""
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    mahalleler = gpd.read_file(study_gpkg, layer="mahalleler")
    yak_geom = mahalleler[mahalleler["study_area"] == "bornova_yakakoy"].geometry.iloc[0]

    buf1000_geo = gpd.GeoSeries([yak_geom.buffer(1000.0)], crs=CRS_PROJ).to_crs(CRS_GEO).iloc[0]
    bld_raw = ox.features_from_polygon(buf1000_geo, tags={"building": True})
    bld = bld_raw[bld_raw.geometry.type.isin(["Polygon", "MultiPolygon"])].to_crs(CRS_PROJ).copy()
    bld_pts = bld.geometry.representative_point()
    out_pts = gpd.GeoDataFrame(geometry=bld_pts[~bld_pts.within(yak_geom)], crs=CRS_PROJ)

    # Kemalpaşa mahalleleri (yalnızca Yakaköy+1000 m tamponu içinde)
    kp_adm = ox.features_from_polygon(buf1000_geo, tags={"boundary": "administrative", "admin_level": "8"})
    kp_poly = kp_adm[kp_adm.geometry.type.isin(["Polygon", "MultiPolygon"])].to_crs(CRS_PROJ)
    targets = ["Mustafa Kemal Atatürk Mahallesi", "Cumhuriyet Mahallesi", "İstiklal Mahallesi"]
    kp_sub = kp_poly[kp_poly["name"].isin(targets)]

    joined = gpd.sjoin(out_pts, kp_sub[["name", "geometry"]], how="left", predicate="within")
    print("\n=== (4a) YAKAKÖY DIŞI 833 BİNANIN KEMALPAŞA DAĞILIMI ===")
    print(joined["name"].fillna("Diğer/Bornova sınır dışı").value_counts().to_string())

    # 58 çıkmazın highway sınıfı dökümü
    G_proj = ox.load_graphml(PROC_DIR / "roads_bornova_yakakoy.graphml")
    nodes_gdf, _ = ox.graph_to_gdfs(G_proj)
    in_pts = bld_pts[bld_pts.within(yak_geom)]
    nearest_nodes = set(ox.distance.nearest_nodes(G_proj, in_pts.x.values, in_pts.y.values))
    poly_nodes = set(nodes_gdf[nodes_gdf.within(yak_geom)].index)
    G_sub = nx.Graph(G_proj.subgraph(poly_nodes | nearest_nodes).to_undirected())

    deg1 = [n for n, d in G_sub.degree() if d == 1]
    hw_list = []
    for n in deg1:
        nbr = next(G_sub.neighbors(n))
        edata = G_sub.get_edge_data(n, nbr)
        hw = edata.get("highway", "unknown")
        if isinstance(hw, list):
            hw = hw[0]
        hw_list.append(str(hw))

    s = pd.Series(hw_list).value_counts()
    n_service = int(s.get("service", 0))
    non_service = len(deg1) - n_service
    print("\n=== (4b) YAKAKÖY ALT AĞ 58 ÇIKMAZIN HIGHWAY DÖKÜMÜ ===")
    print(s.to_string())
    print(f"Toplam düğüm: {G_sub.number_of_nodes()} | service hariç çıkmaz: {non_service} (%{non_service/G_sub.number_of_nodes()*100:.2f})")


if __name__ == "__main__":
    analyze_wui_buildings()
    analyze_clean_road_grades()
    analyze_yakakoy_details()
