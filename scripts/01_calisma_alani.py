"""Aşama 2.1: Çalışma alanı sınırları, orman alanları ve WUI çeper bandı."""

from __future__ import annotations

import os
import unicodedata
from datetime import date
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import osmnx as ox
import pandas as pd
import requests
import yaml
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def normalize_tr(text: str) -> str:
    """Türkçe karakterleri ve ekleri normalize eder."""
    if not isinstance(text, str):
        return ""
    text = text.strip().lower()
    replacements = {
        "ç": "c",
        "ğ": "g",
        "ı": "i",
        "i̇": "i",
        "ö": "o",
        "ş": "s",
        "ü": "u",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    for suffix in [" mahallesi", " mah.", " mah"]:
        if text.endswith(suffix):
            text = text[: -len(suffix)].strip()
    return text


def fetch_district_neighborhoods(district_name: str, crs_geo: str) -> gpd.GeoDataFrame:
    """Overpass/OSMnx üzerinden ilçe içindeki admin_level 9/10 mahalle sınırlarını alır."""
    query = f"{district_name}, İzmir, Turkey"
    area_gdf = ox.geocode_to_gdf(query)
    if area_gdf.empty:
        raise RuntimeError(f"İlçe geocoding başarısız: {query}")

    poly = area_gdf.geometry.iloc[0]
    tags = {"boundary": "administrative", "admin_level": ["9", "10"]}
    gdf = ox.features_from_polygon(poly, tags=tags)
    if gdf.empty:
        return gpd.GeoDataFrame(columns=["name", "admin_level", "geometry"], crs=crs_geo)

    gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()
    if "name" not in gdf.columns:
        gdf["name"] = ""
    gdf = gdf[["name", "admin_level", "geometry"]].reset_index(drop=True)
    return gdf.to_crs(crs_geo)


def match_neighborhoods(
    candidates: gpd.GeoDataFrame, target_names: list[str], area_key: str, district: str
) -> gpd.GeoDataFrame:
    """Hedef mahalle isimlerini normalize ederek eşleştirir; bulunamazsa adayları raporlar."""
    candidates = candidates.copy()
    candidates["norm_name"] = candidates["name"].astype(str).apply(normalize_tr)

    matched_rows = []
    missing = []
    for target in target_names:
        t_norm = normalize_tr(target)
        exact = candidates[candidates["norm_name"] == t_norm]
        if exact.empty:
            partial = candidates[candidates["norm_name"].str.contains(t_norm, na=False)]
            if partial.empty:
                missing.append(target)
            else:
                row = partial.iloc[[0]].copy()
                row["target_name"] = target
                row["study_area"] = area_key
                row["district"] = district
                matched_rows.append(row)
        else:
            row = exact.iloc[[0]].copy()
            row["target_name"] = target
            row["study_area"] = area_key
            row["district"] = district
            matched_rows.append(row)

    if missing:
        avail = sorted(candidates["name"].dropna().unique().tolist())
        raise RuntimeError(
            f"{district} ({area_key}) için mahalle(ler) bulunamadı: {missing}. "
            f"Mevcut aday isimler: {avail}"
        )

    return pd.concat(matched_rows, ignore_index=True)


def fetch_forests(study_poly_geo, crs_geo: str) -> gpd.GeoDataFrame:
    """Verilen poligon içinde landuse=forest ve natural=wood alanlarını alır."""
    tags = {"landuse": "forest", "natural": "wood"}
    gdf = ox.features_from_polygon(study_poly_geo, tags=tags)
    if gdf.empty:
        return gpd.GeoDataFrame(columns=["landuse", "natural", "geometry"], crs=crs_geo)
    gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()
    cols = [c for c in ["landuse", "natural", "name", "geometry"] if c in gdf.columns]
    return gdf[cols].reset_index(drop=True).to_crs(crs_geo)


def plot_study_area(
    area_key: str,
    mahalleler: gpd.GeoDataFrame,
    orman: gpd.GeoDataFrame,
    wui_bandi: gpd.GeoDataFrame,
    calisma_alani: gpd.GeoDataFrame,
    out_path: Path,
) -> None:
    """Çalışma alanı haritasını PNG olarak kaydeder."""
    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)

    calisma_alani.plot(ax=ax, facecolor="#f5f5f5", edgecolor="#222222", linewidth=1.5, label="Çalışma Alanı")
    if not orman.empty:
        orman.plot(ax=ax, facecolor="#2e7d32", alpha=0.55, edgecolor="none", label="Orman / Ağaçlık")
    if not wui_bandi.empty:
        wui_bandi.plot(ax=ax, facecolor="#ff9800", alpha=0.45, edgecolor="#e65100", linewidth=0.8, label="WUI Bandı")
    mahalleler.boundary.plot(ax=ax, color="#1565c0", linewidth=1.5, linestyle="--", label="Mahalle Sınırları")

    for _, row in mahalleler.iterrows():
        pt = row.geometry.representative_point()
        ax.annotate(
            row["target_name"],
            xy=(pt.x, pt.y),
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#0d47a1",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7),
        )

    ax.set_title(f"İzmir WUI Çalışma Alanı: {area_key}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Doğu (m, EPSG:5253)")
    ax.set_ylabel("Kuzey (m, EPSG:5253)")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    crs_proj = cfg["crs_projected"]
    crs_geo = cfg["crs_geographic"]
    wui_buffer_m = float(cfg["wui"]["wui_buffer_m"])

    all_mahalleler = []
    for area_key, area_cfg in cfg["study_areas"].items():
        district = area_cfg["district"]
        targets = area_cfg["neighborhoods"]
        print(f"[{area_key}] {district} mahalle sınırları çekiliyor...")
        candidates = fetch_district_neighborhoods(district, crs_geo)
        matched = match_neighborhoods(candidates, targets, area_key, district)
        all_mahalleler.append(matched)

    mahalleler_geo = gpd.GeoDataFrame(pd.concat(all_mahalleler, ignore_index=True), crs=crs_geo)
    mahalleler_proj = mahalleler_geo.to_crs(crs_proj)

    # Ormanları çekmek için mahalle sınırlarını wui_buffer_m + 500 m tamponla
    search_poly_proj = mahalleler_proj.geometry.buffer(wui_buffer_m + 500).unary_union
    search_poly_geo = gpd.GeoSeries([search_poly_proj], crs=crs_proj).to_crs(crs_geo).iloc[0]

    print("Orman/ağaçlık alanlar (landuse=forest, natural=wood) çekiliyor...")
    orman_geo = fetch_forests(search_poly_geo, crs_geo)
    orman_proj = orman_geo.to_crs(crs_proj)

    # Her çalışma alanı için WUI bandı ve birleşik çalışma alanı hesapla
    wui_rows = []
    calisma_rows = []
    for area_key in cfg["study_areas"].keys():
        m_sub = mahalleler_proj[mahalleler_proj["study_area"] == area_key]
        m_union = m_sub.geometry.unary_union

        # Ormanların wui_buffer_m tamponu
        if not orman_proj.empty:
            orman_buf = orman_proj.geometry.buffer(wui_buffer_m).unary_union
            wui_geom = m_union.intersection(orman_buf)
            calisma_geom = m_union.union(wui_geom)
        else:
            wui_geom = Polygon()
            calisma_geom = m_union

        wui_rows.append({"study_area": area_key, "wui_buffer_m": wui_buffer_m, "geometry": wui_geom})
        calisma_rows.append({"study_area": area_key, "geometry": calisma_geom})

    wui_proj = gpd.GeoDataFrame(wui_rows, crs=crs_proj)
    calisma_proj = gpd.GeoDataFrame(calisma_rows, crs=crs_proj)

    # GPKG çıktısı
    out_gpkg = ROOT / "data" / "processed" / "study_areas.gpkg"
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    if out_gpkg.exists():
        out_gpkg.unlink()

    mahalleler_proj.to_file(out_gpkg, layer="mahalleler", driver="GPKG")
    orman_proj.to_file(out_gpkg, layer="orman", driver="GPKG")
    wui_proj.to_file(out_gpkg, layer="wui_bandi", driver="GPKG")
    calisma_proj.to_file(out_gpkg, layer="calisma_alani", driver="GPKG")

    # Haritalar
    for area_key in cfg["study_areas"].keys():
        m_sub = mahalleler_proj[mahalleler_proj["study_area"] == area_key]
        c_sub = calisma_proj[calisma_proj["study_area"] == area_key]
        w_sub = wui_proj[wui_proj["study_area"] == area_key]
        c_geom = c_sub.geometry.iloc[0]
        o_sub = orman_proj[orman_proj.intersects(c_geom)] if not orman_proj.empty else orman_proj
        out_png = ROOT / "outputs" / "maps" / f"01_calisma_alani_{area_key}.png"
        plot_study_area(area_key, m_sub, o_sub, w_sub, c_sub, out_png)

    # Özet yazdır
    print("\n--- AŞAMA 2.1 ÖZET ---")
    for _, row in mahalleler_proj.iterrows():
        area_ha = row.geometry.area / 10000.0
        print(f"Mahalle: {row['study_area']} / {row['target_name']} (OSM: {row['name']}) -> {area_ha:.1f} ha")
    print(f"Orman poligon sayısı: {len(orman_proj)}, toplam alan: {orman_proj.geometry.area.sum()/10000.0:.1f} ha")
    for _, row in wui_proj.iterrows():
        print(f"WUI bandı ({row['study_area']}, {wui_buffer_m} m): {row.geometry.area/10000.0:.1f} ha")
    for _, row in calisma_proj.iterrows():
        print(f"Çalışma alanı ({row['study_area']}): {row.geometry.area/10000.0:.1f} ha")
    print(f"Çıktı GPKG: {out_gpkg}")


if __name__ == "__main__":
    main()
