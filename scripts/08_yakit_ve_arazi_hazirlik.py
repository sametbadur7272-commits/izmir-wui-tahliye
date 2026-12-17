"""Aşama 4.1a: Yakıt alternatifleri (GR1/GR2, TU5/TL8, SH5/SH7), NoData kapsam kontrolü ve bakı sektörleri."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"

FUEL_NAMES = {
    91: "NB1 (Yerleşim/Yanmaz)",
    98: "NB8 (Su/Yanmaz)",
    99: "NB9 (Çıplak/Yanmaz)",
    101: "GR1 (Kısa ot/Tarım)",
    102: "GR2 (Orta ot/Otlak-Tarım)",
    145: "SH5 (Yüksek çalılık/Maki)",
    147: "SH7 (Çok yüksek çalılık/Maki)",
    165: "TU5 (Orman/Yoğun alt örtü)",
    188: "TL8 (Orman/İbreli döküntü)",
}


def build_fuel_rasters() -> None:
    base_map = {int(k): int(v) for k, v in CFG["fire_hazard"]["fuel_map_base"].items()}
    scenarios = {
        "dusuk_gr1_tl8_sh5": {40: 101, 10: 188, 20: 145},
        "yuksek_gr2_tu5_sh7": {40: 102, 10: 165, 20: 147},
    }
    rows = []
    for area_key in CFG["study_areas"].keys():
        with rasterio.open(PROC_DIR / f"landcover_{area_key}.tif") as src:
            lc = src.read(1)
            meta = src.meta.copy()
            px_ha = abs(src.transform.a * src.transform.e) / 10000.0

        for sname, ov in scenarios.items():
            fmap = {**base_map, **ov}
            fuel = np.zeros_like(lc, dtype=np.uint8)
            for wc_c, f_c in fmap.items():
                fuel[lc == wc_c] = f_c
            out_tif = PROC_DIR / f"fuel_{sname}_{area_key}.tif"
            f_meta = meta.copy()
            f_meta.update(dtype="uint8", nodata=0, compress="deflate")
            with rasterio.open(out_tif, "w", **f_meta) as dst:
                dst.write(fuel, 1)

            vals, cnts = np.unique(fuel[fuel > 0], return_counts=True)
            tot_ha = float(cnts.sum() * px_ha)
            for v, c in zip(vals, cnts):
                ha = float(c * px_ha)
                rows.append({
                    "alan": area_key, "senaryo": sname, "yakit_kodu": int(v),
                    "yakit_adi": FUEL_NAMES.get(int(v), str(v)),
                    "alan_ha": round(ha, 2), "oran_pct": round(ha / tot_ha * 100.0, 2),
                })

    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / "yakit_alternatifleri_dagilimi.csv", index=False, encoding="utf-8-sig")
    print("=== 1) YAKIT ALTERNATİFLERİ (DÜŞÜK vs YÜKSEK) ===")
    print(df.to_string(index=False))


def check_nodata_and_aspect() -> None:
    cal = gpd.read_file(PROC_DIR / "study_areas.gpkg", layer="calisma_alani")
    rows = []
    for area_key in CFG["study_areas"].keys():
        buf_poly = cal[cal["study_area"] == area_key].geometry.iloc[0].buffer(float(CFG["wui"]["network_buffer_m"]))
        bld = gpd.read_file(PROC_DIR / f"buildings_{area_key}.gpkg", layer="buildings")
        bld_pts = bld[bld["eligible_pop"]].geometry.representative_point()

        with rasterio.open(PROC_DIR / f"slope_deg_{area_key}.tif") as s_src, rasterio.open(PROC_DIR / f"aspect_deg_{area_key}.tif") as a_src:
            slp = s_src.read(1)
            asp = a_src.read(1)
            nd = s_src.nodata
            px_w, px_h = abs(s_src.transform.a), abs(s_src.transform.e)

            # Tampon poligonu içi nodata kontrolü
            m_slp, _ = mask(s_src, [buf_poly], crop=False, filled=True, nodata=nd)
            in_poly_valid = (m_slp[0] != nd) & np.isfinite(m_slp[0])
            # Binalarda nodata
            b_vals = [float(v[0]) for v in s_src.sample([(p.x, p.y) for p in bld_pts])]
            b_nodata = sum(1 for v in b_vals if v == nd or not np.isfinite(v))

            valid_mask = (slp != nd) & np.isfinite(slp)
            v_slp = slp[valid_mask]
            v_asp = asp[valid_mask]
            flat_pct = float((v_slp < 1.0).mean() * 100.0)

            non_flat = v_asp[v_slp >= 1.0]
            kuzey = float((((non_flat >= 315) | (non_flat < 45)).mean()) * 100.0)
            dogu = float((((non_flat >= 45) & (non_flat < 135)).mean()) * 100.0)
            guney = float((((non_flat >= 135) & (non_flat < 225)).mean()) * 100.0)
            bati = float((((non_flat >= 225) & (non_flat < 315)).mean()) * 100.0)

            rows.append({
                "study_area": area_key,
                "piksel_m": f"{px_w:.1f}x{px_h:.1f}",
                "bina_nodata": b_nodata,
                "duz_alan_lt1deg_pct": round(flat_pct, 2),
                "Kuzey_pct": round(kuzey, 2),
                "Dogu_pct": round(dogu, 2),
                "Guney_pct": round(guney, 2),
                "Bati_pct": round(bati, 2),
            })

    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / "baki_ve_nodata_ozet.csv", index=False, encoding="utf-8-sig")
    print("\n=== 2-3) NODATA VE BAKI SEKTÖRLERİ ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    build_fuel_rasters()
    check_nodata_and_aspect()
