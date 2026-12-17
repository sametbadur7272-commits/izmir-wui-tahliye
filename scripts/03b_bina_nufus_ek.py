"""Aşama 2.3 ek kontroller: Zafer maks bina + P95 tavan, building etiket dağılımı, Yakaköy 500 m konut."""

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

b_buca = gpd.read_file("data/processed/buildings_buca.gpkg", layer="buildings")
b_yak = gpd.read_file("data/processed/buildings_bornova_yakakoy.gpkg", layer="buildings")
bld = pd.concat([b_buca.assign(study_area="buca"), b_yak.assign(study_area="bornova_yakakoy")], ignore_index=True)

# 1) Zafer max 68 kişilik bina + P95 tavan
z = b_buca[(b_buca["neighborhood"] == "Zafer") & (b_buca["eligible_pop"])].copy()
mx = z.loc[z["pop_area_bina"].idxmax()]
print("=== 1) ZAFER MAKS BINA ===")
print(mx[["building", "building:levels", "area_m2", "levels_clean", "pop_area_bina"]].to_dict())
cap = z["area_m2"].quantile(0.95)
z["area_cap"] = z["area_m2"].clip(upper=cap)
z["pop_B_cap"] = z["area_cap"] / z["area_cap"].sum() * 1578.0
print(f"Zafer P95 tavan={cap:.1f} m2 -> B_cap medyan={z['pop_B_cap'].median():.2f}, P95={z['pop_B_cap'].quantile(0.95):.2f}, maks={z['pop_B_cap'].max():.2f}")

# 2) building etiket dağılımı
print("\n=== 2) BUILDING ETIKET DAGILIMI ===")
ct = pd.crosstab(bld["neighborhood"], bld["building"].astype(str).str.lower())
top_cols = ct.sum().sort_values(ascending=False).head(8).index
ct_top = ct[top_cols].copy()
ct_top["TOPLAM"] = ct.sum(axis=1)
ct_top["yes_payi_pct"] = (ct.get("yes", 0) / ct_top["TOPLAM"] * 100).round(2)
print(ct_top.to_string())

# 3) Yakaköy node/986738401 500 m içinde konut sayısı
yak_pt = gpd.GeoSeries([Point(27.32164, 38.51206)], crs="EPSG:4326").to_crs("EPSG:5253").iloc[0]
yk_konut = b_yak[b_yak["eligible_pop"]]
n500 = int((yk_konut.geometry.representative_point().distance(yak_pt) <= 500.0).sum())
print("\n=== 3) YAKAKOY 500 M KONUT SAYISI ===")
print(f"node/986738401 (500 m) konut (>=30 m2): {n500} | Haber (455 ev) ile fark: {n500 - 455:+d}")
