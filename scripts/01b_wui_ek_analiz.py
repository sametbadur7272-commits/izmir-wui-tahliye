"""Aşama 2.1 ek analiz: Yıldızlar yerleşik alan WUI oranı ve orman etiket dökümü."""

from pathlib import Path
import geopandas as gpd
import osmnx as ox
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
CRS_PROJ = CFG["crs_projected"]
CRS_GEO = CFG["crs_geographic"]
WUI_BUF = float(CFG["wui"]["wui_buffer_m"])

gpkg = ROOT / "data" / "processed" / "study_areas.gpkg"
mahalleler = gpd.read_file(gpkg, layer="mahalleler")
orman = gpd.read_file(gpkg, layer="orman")

# 1) Orman etiket dökümü
print("=== ORMAN ETİKET DÖKÜMÜ ===")
orman["area_ha"] = orman.geometry.area / 10000.0
for col in ["landuse", "natural"]:
    if col not in orman.columns:
        orman[col] = None
orman["kaynak_etiket"] = orman.apply(
    lambda r: "landuse=forest & natural=wood"
    if (r["landuse"] == "forest" and r["natural"] == "wood")
    else ("landuse=forest" if r["landuse"] == "forest" else ("natural=wood" if r["natural"] == "wood" else "diger")),
    axis=1,
)
grp = orman.groupby("kaynak_etiket", dropna=False).agg(poligon_sayisi=("area_ha", "count"), toplam_alan_ha=("area_ha", "sum"))
print(grp.to_string())

# 2) Yıldızlar landuse=residential ve ormana 200 m içinde kalan oran
yildizlar = mahalleler[mahalleler["target_name"] == "Yıldızlar"]
y_geo = yildizlar.to_crs(CRS_GEO).geometry.iloc[0]
res = ox.features_from_polygon(y_geo, tags={"landuse": "residential"})
res_poly = res[res.geometry.type.isin(["Polygon", "MultiPolygon"])].to_crs(CRS_PROJ)

if res_poly.empty:
    print("\n=== YILDIZLAR WUI YERLEŞİK ALAN ===")
    print("Yıldızlar içinde OSM landuse=residential poligonu bulunamadı (0 ha).")
else:
    res_union = res_poly.geometry.intersection(yildizlar.geometry.iloc[0]).union_all()
    orman_buf = orman.geometry.buffer(WUI_BUF).union_all()
    res_wui = res_union.intersection(orman_buf)
    res_ha = res_union.area / 10000.0
    wui_ha = res_wui.area / 10000.0
    oran = (wui_ha / res_ha * 100.0) if res_ha > 0 else 0.0
    etiket = "geçiş mahallesi" if oran < 25.0 else "doğrudan WUI"
    print("\n=== YILDIZLAR WUI YERLEŞİK ALAN ===")
    print(f"Toplam landuse=residential: {res_ha:.2f} ha")
    print(f"Ormana {WUI_BUF:.0f} m içinde kalan: {wui_ha:.2f} ha (%{oran:.1f}) -> Etiket: {etiket}")
