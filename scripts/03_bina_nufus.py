"""Aşama 2.3: OSM bina ayak izleri, kat sayısı tahmini, konut ayrımı ve 2 yöntemli dasimetrik nüfus dağıtımı."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import osmnx as ox
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRS_PROJ = CFG["crs_projected"]
CRS_GEO = CFG["crs_geographic"]
MIN_AREA_M2 = 30.0

NON_RESIDENTIAL_TAGS = {
    "industrial", "commercial", "retail", "warehouse", "school", "university",
    "college", "kindergarten", "hospital", "clinic", "mosque", "church", "temple",
    "civic", "public", "government", "garage", "garages", "shed", "barn",
    "farm_auxiliary", "greenhouse", "ruins", "service", "transformer_tower",
    "sports_hall", "stadium",
}


def ensure_population_template(mahalleler: gpd.GeoDataFrame) -> Path:
    csv_path = ROOT / "data" / "raw" / CFG["population"]["fallback"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        df = pd.DataFrame({
            "study_area": mahalleler["study_area"],
            "district": mahalleler["district"],
            "neighborhood": mahalleler["target_name"],
            "year": "",
            "population": "",
            "source": "TUIK_ADNKS",
        })
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return csv_path


def parse_levels(val) -> float | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip().split(";")[0].split(",")[0].replace(",", ".")
    try:
        v = float(s)
        return v if v > 0 else None
    except ValueError:
        return None


def main() -> None:
    study_gpkg = ROOT / "data" / "processed" / "study_areas.gpkg"
    mahalleler = gpd.read_file(study_gpkg, layer="mahalleler")
    calisma_gdf = gpd.read_file(study_gpkg, layer="calisma_alani")

    pop_csv = ensure_population_template(mahalleler)
    pop_df = pd.read_csv(pop_csv)
    pop_df["population_num"] = pd.to_numeric(pop_df["population"], errors="coerce")
    has_pop = pop_df["population_num"].notna().all()

    comp_rows = []
    for _, row in calisma_gdf.iterrows():
        area_key = row["study_area"]
        out_gpkg = ROOT / "data" / "processed" / f"buildings_{area_key}.gpkg"

        if out_gpkg.exists():
            bld = gpd.read_file(out_gpkg, layer="buildings")
        else:
            c_poly_geo = gpd.GeoSeries([row.geometry], crs=CRS_PROJ).to_crs(CRS_GEO).iloc[0]
            bld = ox.features_from_polygon(c_poly_geo, tags={"building": True})
            bld = bld[bld.geometry.type.isin(["Polygon", "MultiPolygon"])].to_crs(CRS_PROJ).copy()
            keep_cols = [c for c in ["building", "building:levels", "name", "geometry"] if c in bld.columns]
            bld = bld[keep_cols].reset_index(drop=True)
            if "building:levels" not in bld.columns:
                bld["building:levels"] = None
            bld["area_m2"] = bld.geometry.area
            bld["building_type"] = bld["building"].astype(str).str.lower()
            bld["is_residential"] = ~bld["building_type"].isin(NON_RESIDENTIAL_TAGS)
            bld_pts = bld.copy()
            bld_pts["geometry"] = bld.geometry.representative_point()
            joined = gpd.sjoin(bld_pts[["geometry"]], mahalleler[["target_name", "geometry"]], how="left", predicate="within")
            bld["neighborhood"] = joined["target_name"].values
            bld["levels_raw"] = bld["building:levels"].apply(parse_levels)
            bld["levels_imputed"] = bld["levels_raw"].isna()
            med_by_nb = bld.groupby("neighborhood")["levels_raw"].median()
            g_med = bld["levels_raw"].median()
            g_med = 1.0 if pd.isna(g_med) else float(g_med)
            bld["levels_clean"] = bld.apply(
                lambda r: r["levels_raw"] if pd.notna(r["levels_raw"]) else (
                    float(med_by_nb[r["neighborhood"]]) if (pd.notna(r["neighborhood"]) and r["neighborhood"] in med_by_nb and pd.notna(med_by_nb[r["neighborhood"]])) else g_med
                ), axis=1
            )
            bld["floor_area_m2"] = bld["area_m2"] * bld["levels_clean"]

        bld["eligible_pop"] = bld["is_residential"] & (bld["area_m2"] >= MIN_AREA_M2)
        bld["pop_eq_bina"] = 0.0
        bld["pop_area_bina"] = 0.0

        if has_pop:
            for _, pr in pop_df[pop_df["study_area"] == area_key].iterrows():
                nb = pr["neighborhood"]
                nb_pop = float(pr["population_num"])
                m_all = bld["neighborhood"] == nb
                m_el = m_all & bld["eligible_pop"]
                n_el = int(m_el.sum())
                tot_area = float(bld.loc[m_el, "area_m2"].sum())

                if n_el > 0:
                    bld.loc[m_el, "pop_eq_bina"] = nb_pop / n_el
                if tot_area > 0:
                    bld.loc[m_el, "pop_area_bina"] = bld.loc[m_el, "area_m2"] / tot_area * nb_pop

                comp_rows.append({
                    "study_area": area_key,
                    "mahalle": nb,
                    "nufus_2025": int(nb_pop),
                    "toplam_bina": int(m_all.sum()),
                    "konut_ge30m2": n_el,
                    "haric_lt30m2_veya_disi": int(m_all.sum() - n_el),
                    "kisi_per_toplam_bina": round(nb_pop / m_all.sum(), 2) if m_all.sum() else 0.0,
                    "A_esit_kisi_per_konut": round(nb_pop / n_el, 2) if n_el else 0.0,
                    "B_alan_medyan_kisi": round(float(bld.loc[m_el, "pop_area_bina"].median()), 2) if n_el else 0.0,
                    "B_alan_p95_kisi": round(float(bld.loc[m_el, "pop_area_bina"].quantile(0.95)), 2) if n_el else 0.0,
                    "B_alan_maks_kisi": round(float(bld.loc[m_el, "pop_area_bina"].max()), 2) if n_el else 0.0,
                })

        if out_gpkg.exists():
            out_gpkg.unlink()
        bld.to_file(out_gpkg, layer="buildings", driver="GPKG")

    if comp_rows:
        df = pd.DataFrame(comp_rows)
        df.to_csv(ROOT / "outputs" / "tables" / "nufus_dagitim_karsilastirma.csv", index=False, encoding="utf-8-sig")
        print("\n=== NÜFUS DAĞITIM KARŞILAŞTIRMASI (A: Eşit vs B: Taban Alanı, >=30 m²) ===")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
