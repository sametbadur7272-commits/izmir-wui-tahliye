"""Aşama 3 (Düzeltme 3-5): E2a/E2b cordon, E3 19 düğüm tablo+harita ve 50 m yerleşik çekirdekler."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import yaml
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRS_PROJ = CFG["crs_projected"]
PROC_DIR = ROOT / "data" / "processed"
MAP_DIR = ROOT / "outputs" / "maps"
TAB_DIR = ROOT / "outputs" / "tables"

ARTERIAL_HW = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}


def _hw(val) -> str:
    if isinstance(val, list):
        return str(val[0]) if val else ""
    return str(val or "")


def analyze_cordon_and_e3() -> None:
    study_gpkg = PROC_DIR / "study_areas.gpkg"
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")
    wui_gdf = gpd.read_file(study_gpkg, layer="wui_aday_bandi")

    cordon_rows = []
    for _, row in calisma_gdf.iterrows():
        area_key = row["study_area"]
        calisma_poly = row.geometry
        wui_500 = wui_gdf[wui_gdf["study_area"] == area_key].geometry.iloc[0].buffer(500.0)
        cordon_line = wui_500.boundary

        nodes_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="nodes")
        edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="edges")

        outside_nodes = set(nodes_gdf[~nodes_gdf.within(wui_500)]["osmid"])
        cross_edges = edges_gdf[edges_gdf.intersects(cordon_line)].copy()

        # Cordon'u kesen kenarların dışarıdaki ilk geçiş düğümü
        e2b_nodes = (set(cross_edges["u"]).union(set(cross_edges["v"]))) & outside_nodes
        cross_art = cross_edges[cross_edges["highway"].apply(_hw).isin(ARTERIAL_HW)]
        e2a_nodes = (set(cross_art["u"]).union(set(cross_art["v"]))) & outside_nodes

        if area_key == "buca":
            cordon_rows.append({"study_area": area_key, "tanim": "E2a_cordon_secondary+", "dugum_sayisi": len(e2a_nodes)})
            cordon_rows.append({"study_area": area_key, "tanim": "E2b_cordon_tum_siniflar", "dugum_sayisi": len(e2b_nodes)})

            # E3: 19 düğüm detayı
            name_s = edges_gdf["name"].astype(str).str.lower() if "name" in edges_gdf.columns else pd.Series("", index=edges_gdf.index)
            ref_s = edges_gdf["ref"].astype(str).str.lower() if "ref" in edges_gdf.columns else pd.Series("", index=edges_gdf.index)
            hw_s = edges_gdf["highway"].apply(_hw)
            mask_e3 = (
                name_s.str.contains("kaynaklar", na=False)
                | name_s.str.contains("çevre yolu", na=False)
                | name_s.str.contains("otoyol", na=False)
                | ref_s.str.contains("o-30|o-31|e881", regex=True, na=False)
                | hw_s.isin({"motorway", "motorway_link"})
            )
            e3_edges = edges_gdf[mask_e3 & edges_gdf.intersects(calisma_poly.buffer(500.0))].copy()
            e3_nodes = (set(e3_edges["u"]).union(set(e3_edges["v"]))) & outside_nodes

            e3_list = []
            for nid in sorted(e3_nodes):
                nrow = nodes_gdf[nodes_gdf["osmid"] == nid].iloc[0]
                rel_edges = e3_edges[(e3_edges["u"] == nid) | (e3_edges["v"] == nid)]
                ad = "; ".join(sorted(set(rel_edges["name"].dropna().astype(str)))) or "isimsiz"
                rf = "; ".join(sorted(set(rel_edges["ref"].dropna().astype(str)))) or "-"
                hw = "; ".join(sorted(set(rel_edges["highway"].apply(_hw))))
                neden = "Kaynaklar yolu" if "kaynaklar" in ad.lower() else "Otoyol/Çevre Yolu bağlantısı"
                e3_list.append({
                    "osmid": int(nid),
                    "ad": ad,
                    "ref": rf,
                    "highway": hw,
                    "X_5253": round(float(nrow.geometry.x), 1),
                    "Y_5253": round(float(nrow.geometry.y), 1),
                    "neden_secildi": neden,
                })
            e3_df = pd.DataFrame(e3_list)
            e3_df.to_csv(TAB_DIR / "e3_19_dugum_detay.csv", index=False, encoding="utf-8-sig")
            print("=== (4) E3 19 DÜĞÜM DETAYI ===")
            print(e3_df.to_string(index=False))

            # Kaynaklar çevresi yakınlaştırılmış harita
            e3_pts = nodes_gdf[nodes_gdf["osmid"].isin(e3_nodes)]
            xmin, ymin, xmax, ymax = e3_pts.total_bounds
            fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
            edges_gdf.plot(ax=ax, color="#bdbdbd", linewidth=0.6, alpha=0.7)
            e3_edges.plot(ax=ax, color="#1565c0", linewidth=2.0, label="E3 Yolları (Kaynaklar + Otoyol)")
            e3_pts.plot(ax=ax, color="#d32f2f", markersize=45, zorder=6, label=f"E3 Çıkış Düğümleri ({len(e3_pts)})")
            ax.set_xlim(xmin - 800, xmax + 800)
            ax.set_ylim(ymin - 800, ymax + 800)
            ax.set_title("Buca E3: Kaynaklar Yolu ve Çevre Yolu / Otoyol Bağlantıları", fontsize=12, fontweight="bold")
            ax.set_xlabel("Doğu (m, EPSG:5253)")
            ax.set_ylabel("Kuzey (m, EPSG:5253)")
            ax.legend(loc="upper right")
            ax.grid(True, linestyle=":", alpha=0.5)
            plt.tight_layout()
            fig.savefig(MAP_DIR / "05c_e3_kaynaklar_yakin.png", dpi=150)
            plt.close(fig)
        else:
            # Yakaköy için E2b kullan, E1 sil
            cordon_rows.append({"study_area": area_key, "tanim": "E2b_cordon_tum_siniflar", "dugum_sayisi": len(e2b_nodes)})

    c_df = pd.DataFrame(cordon_rows)
    c_df.to_csv(TAB_DIR / "cordon_cikis_ozet.csv", index=False, encoding="utf-8-sig")
    print("\n=== (3) E2a / E2b CORDON ÇIKIŞ SAYILARI ===")
    print(c_df.to_string(index=False))


def analyze_settled_cores() -> None:
    """(5) 50 m tamponla birleştirip 20+ bina içeren kümeleri yerleşik çekirdek sayar."""
    yak_node = gpd.GeoSeries([Point(27.32164, 38.51206)], crs="EPSG:4326").to_crs(CRS_PROJ).iloc[0]
    core_rows = []

    for area_key in CFG["study_areas"].keys():
        bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
        konut = bld[bld["eligible_pop"]].copy()

        # 50 m tamponla birleştirip poligon parçalarına ayır
        buf_union = konut.geometry.buffer(50.0).union_all()
        parts = gpd.GeoDataFrame(geometry=list(buf_union.geoms) if buf_union.geom_type == "MultiPolygon" else [buf_union], crs=CRS_PROJ)
        parts["cluster_id"] = range(len(parts))

        joined = gpd.sjoin(konut[["neighborhood", "pop_eq_bina", "geometry"]], parts, how="left", predicate="intersects")
        grp = joined.groupby("cluster_id").agg(bina_sayisi=("neighborhood", "count")).reset_index()
        valid_cids = set(grp[grp["bina_sayisi"] >= 20]["cluster_id"])

        for nb in konut["neighborhood"].dropna().unique():
            sub_j = joined[joined["neighborhood"] == nb]
            in_core = sub_j[sub_j["cluster_id"].isin(valid_cids)]
            n_cores = int(in_core["cluster_id"].nunique())
            core_rows.append({
                "study_area": area_key,
                "mahalle": nb,
                "cekirdek_sayisi_ge20": n_cores,
                "cekirdekteki_konut": int(len(in_core)),
                "toplam_konut": int(len(sub_j)),
                "cekirdek_nufus_A": round(float(in_core["pop_eq_bina"].sum()), 1),
            })

        if area_key == "bornova_yakakoy":
            hit = parts[parts.contains(yak_node)]
            if not hit.empty:
                cid = int(hit.iloc[0]["cluster_id"])
                n_yak_core = int((joined["cluster_id"] == cid).sum())
                print(f"\n=== (5b) YAKAKÖY KÖY ÇEKİRDEĞİ (node/986738401) ===")
                print(f"Köy düğümünü içeren küme konut sayısı: {n_yak_core} | Haber (455 ev) ile fark: {n_yak_core - 455:+d}")

    df = pd.DataFrame(core_rows)
    df.to_csv(TAB_DIR / "yerlesik_cekirdek_ozet.csv", index=False, encoding="utf-8-sig")
    print("\n=== (5a) YERLEŞİK ÇEKİRDEK ÖZETİ (50 m tampon, >=20 bina) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    analyze_cordon_and_e3()
    analyze_settled_cores()
