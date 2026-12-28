"""GOREV 57 - K1..K5:
- K1: Yakakoy LTBJ_P95'i 500 noktaya cikar (diger 7 hucre hazir cell_j3_500_*.csv'den okunur).
- K2: S5E noktalarini cikarip yalnizca rastgele noktalarla n_tehdit, esik ve %90 GA yenile.
- K3: En yakin nufuslu binaya mesafeye gore (0-500, 500-1500, 1500-3000 m) esikler (n_tehdit < 30 -> yetersiz ornek).
- K4: karar_ozet_mahalle_v3.csv (yalnizca rastgele noktalar, v2 sutun/isaret kurallari).
- K5: outputs/karar_paketi.zip (<=20 MB, WGS84, bina/hane duzeyi nufus YOK).
"""

from __future__ import annotations

import importlib.util
import sys
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"
CELL_DIR = TAB_DIR / "karar_v2_cells"
PKG_DIR = ROOT / "outputs" / "karar_paketi_tmp"
ZIP_PATH = ROOT / "outputs" / "karar_paketi.zip"

_spec56n = importlib.util.spec_from_file_location("m56n", ROOT / "scripts" / "56n_h123_v2_ve_j2_j3.py")
m56n = importlib.util.module_from_spec(_spec56n)
assert _spec56n.loader is not None
_spec56n.loader.exec_module(m56n)

_spec56l = importlib.util.spec_from_file_location("m56l", ROOT / "scripts" / "56l_j2_j3_ve_j8.py")
m56l = importlib.util.module_from_spec(_spec56l)
assert _spec56l.loader is not None
_spec56l.loader.exec_module(m56l)

_spec56o = importlib.util.spec_from_file_location("m56o", ROOT / "scripts" / "56o_j7_k1_k2_ve_j8.py")
m56o = importlib.util.module_from_spec(_spec56o)
assert _spec56o.loader is not None
_spec56o.loader.exec_module(m56o)

_spec27 = importlib.util.spec_from_file_location("m27", ROOT / "scripts" / "27_dinamik_yeniden_yonlendirme.py")
m27 = importlib.util.module_from_spec(_spec27)
assert _spec27.loader is not None
_spec27.loader.exec_module(m27)

MAHS = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
KS = [1.5, 3.0, 4.5]
T0S = list(range(0, 95, 5))
MAH_GPKG_NAME = {
    "Yakaköy": "Yakaköy Mahallesi",
    "Zafer": "Zafer Mahallesi",
    "Kaynaklar": "Kaynaklar Merkez Mahallesi",
    "Yıldızlar": "Yıldızlar Mahallesi",
}


def main() -> None:
    t0_w = time.perf_counter()
    pts_500_path = TAB_DIR / "karar_j3_noktalar_500.csv"
    pts_500 = pd.read_csv(pts_500_path)

    # K1: Yakakoy LTBJ_P95'i 500 noktaya cikar
    msg = m56n.run_cell_v2({
        "buf_m": 3000, "mahalle": "Yakaköy", "ruzgar": "LTBJ_P95",
        "pts_csv": str(pts_500_path), "max_pts": 500, "tag": "j3_500",
    })
    print(f"K1: {msg}", flush=True)

    # 8 hucrenin hepsinin 500 noktayla hesaplandigini dogrula
    k1_rows = []
    for mah in MAHS:
        for wsrc in ["ERA5_P95", "LTBJ_P95"]:
            df = pd.read_csv(CELL_DIR / f"cell_j3_500_{mah}_{wsrc}.csv")
            n_u = int(df["ign_id"].nunique())
            k1_rows.append({"mahalle": mah, "ruzgar": wsrc, "n_nokta": n_u, "n_satir_3k": len(df)})
    df_k1 = pd.DataFrame(k1_rows)
    df_k1.to_csv(TAB_DIR / "karar_k1_500_kontrol.csv", index=False)
    print("\n=== K1: 8 HUCRE 500 NOKTA KONTROLU ===")
    print(df_k1.to_string(index=False))

    # K2: S5E vs rastgele sayimi ve yalnizca rastgele esikler
    print("\n=== K2: S5E vs RASTGELE NOKTA SAYILARI ===")
    s5e_ids = set(pts_500[pts_500["kaynak"] == "mevcut_S5E_f"]["ign_id"].astype(str))
    for mah in MAHS:
        sub_p = pts_500[pts_500["mahalle"] == mah]
        n_s5e = int((sub_p["kaynak"] == "mevcut_S5E_f").sum())
        n_rnd = int(len(sub_p) - n_s5e)
        print(f"  {mah}: toplam={len(sub_p)}, S5E={n_s5e}, rastgele={n_rnd}")

    # En yakin nufuslu binaya mesafe (K3 icin)
    bld_trees = {}
    for area in ["bornova_yakakoy", "buca"]:
        b = gpd.read_file(PROC_DIR / f"buildings_{area}.gpkg", layer="buildings").to_crs(5253)
        b_pop = b[b["eligible_pop"]].geometry.representative_point()
        bld_trees[area] = cKDTree(np.column_stack([b_pop.x.to_numpy(), b_pop.y.to_numpy()]))

    pts_500["dist_bld_m"] = [
        float(bld_trees[r["area"]].query([r["x_5253"], r["y_5253"]])[0])
        for _, r in pts_500.iterrows()
    ]
    dist_map = pts_500.set_index("ign_id")["dist_bld_m"].to_dict()

    k2_rows = []
    k3_rows = []
    curve_rows = []

    for mah in MAHS:
        for wsrc in ["ERA5_P95", "LTBJ_P95"]:
            df = pd.read_csv(CELL_DIR / f"cell_j3_500_{mah}_{wsrc}.csv")
            df["is_s5e"] = df["ign_id"].astype(str).isin(s5e_ids)
            df["dist_bld_m"] = df["ign_id"].astype(str).map(dist_map)

            for k_val in KS:
                # Tum 500 (S5E dahil)
                s_all = df[df["k"] == k_val].reset_index(drop=True)
                ma_all = s_all[[f"AB_{t}" for t in T0S]].to_numpy(dtype=float)
                th_all = ma_all[:, -1] > 0.0
                n_all = int(th_all.sum())
                t5_all, c5_all = m56l.thresh_j2(ma_all[th_all], 5.0)
                lo_all, hi_all, _ = m56l.boot_ci_j2(ma_all[th_all], 5.0, 1000, 42)

                # Yalnizca rastgele
                s_rnd = s_all[~s_all["is_s5e"]].reset_index(drop=True)
                ma_rnd = s_rnd[[f"AB_{t}" for t in T0S]].to_numpy(dtype=float)
                th_rnd = ma_rnd[:, -1] > 0.0
                n_rnd = int(th_rnd.sum())
                if n_rnd < 10:
                    e5_r = "yetersiz ornek"
                    t5_r = lo_r = hi_r = p_none_r = p90_45_r = float("nan")
                else:
                    t5_r, c5_r = m56l.thresh_j2(ma_rnd[th_rnd], 5.0)
                    lo_r, hi_r, p_none_r = m56l.boot_ci_j2(ma_rnd[th_rnd], 5.0, 1000, 42)
                    e5_r = m56l.fmt_esik(t5_r, c5_r)
                    p90_45_r = float(np.percentile(ma_rnd[th_rnd, T0S.index(45)], 90))

                    # K5 egriler (tehdit eden rastgele yanginlarda AB% medyan, P75, P90)
                    sab = ma_rnd[th_rnd]
                    for j, t0_v in enumerate(T0S):
                        curve_rows.append({
                            "mahalle": mah, "ruzgar": wsrc, "k": k_val, "t0_dk": t0_v,
                            "n_tehdit_rastgele": n_rnd,
                            "ab_medyan_pct": round(float(np.median(sab[:, j])), 3),
                            "ab_p75_pct": round(float(np.percentile(sab[:, j], 75)), 3),
                            "ab_p90_pct": round(float(np.percentile(sab[:, j], 90)), 3),
                        })

                k2_rows.append({
                    "mahalle": mah, "k": k_val, "ruzgar": wsrc,
                    "n_tehdit_s5e_dahil": n_all,
                    "esik_s5e_dahil": m56l.fmt_esik(t5_all, c5_all),
                    "ga90_s5e_dahil": f"[{int(lo_all)}–{int(hi_all)}]",
                    "n_tehdit_rastgele": n_rnd,
                    "esik_rastgele": e5_r,
                    "esik_rastgele_num": t5_r,
                    "ci90_lo": lo_r, "ci90_hi": hi_r, "boot_esik_yok_pct": p_none_r,
                    "t45_kosullu_p90_ab_pct": p90_45_r,
                })

                # K3: Mesafe bantlari (yalnizca rastgele)
                for b_lbl, d0, d1 in [("0-500 m", 0.0, 500.0), ("500-1500 m", 500.0, 1500.0), ("1500-3000 m", 1500.0, 3000.0)]:
                    sb = s_rnd[(s_rnd["dist_bld_m"] >= d0) & (s_rnd["dist_bld_m"] < d1)]
                    mb = sb[[f"AB_{t}" for t in T0S]].to_numpy(dtype=float) if len(sb) else np.empty((0, len(T0S)))
                    n_b_tot = len(sb)
                    th_b = mb[:, -1] > 0.0 if len(mb) else np.array([], dtype=bool)
                    n_b_teh = int(th_b.sum())
                    if n_b_teh < 30:
                        eb_s = "yetersiz örnek"
                        eb_ci = "—"
                    else:
                        tb, cb = m56l.thresh_j2(mb[th_b], 5.0)
                        lob, hib, _ = m56l.boot_ci_j2(mb[th_b], 5.0, 1000, 42)
                        eb_s = m56l.fmt_esik(tb, cb).replace(">=", "≥").replace("sagdan sansurlu", "sağdan sansürlü").replace("esik yok", "eşik yok")
                        eb_ci = f"[{int(lob)}–{int(hib)}]"
                    k3_rows.append({
                        "mahalle": mah, "k": k_val, "ruzgar": wsrc, "mesafe_bandi": b_lbl,
                        "n_toplam_rastgele": n_b_tot, "n_tehdit": n_b_teh,
                        "esik_ab_5pct": eb_s, "ga90_dk": eb_ci,
                    })

    df_k2 = pd.DataFrame(k2_rows)
    df_k2.to_csv(TAB_DIR / "karar_k2_rastgele_vs_s5e.csv", index=False)
    df_k3 = pd.DataFrame(k3_rows)
    df_k3.to_csv(TAB_DIR / "karar_k3_mesafe_bandi_esik.csv", index=False)
    df_curv = pd.DataFrame(curve_rows)
    df_curv.to_csv(TAB_DIR / "karar_t0_egrileri.csv", index=False)

    print("\n=== K2: S5E DAHIL vs YALNIZCA RASTGELE ===")
    print(df_k2[["mahalle", "k", "ruzgar", "n_tehdit_s5e_dahil", "esik_s5e_dahil", "n_tehdit_rastgele", "esik_rastgele", "ci90_lo", "ci90_hi"]].to_string(index=False))

    # K4: karar_ozet_mahalle_v3.csv (yalnizca rastgele, v2 sutun/isaret kurallari)
    h4_s = pd.read_csv(TAB_DIR / "karar_h4_sumo_fark_tohumlar.csv")
    j5_map = {}
    for mah in MAHS:
        sub = h4_s[(h4_s["mahalle"] == mah) & ((h4_s["AB_nufus_pct"] > 0) | (h4_s["ff48_ab_nufus_pct"] > 0))]
        d = sub["fark_sumo_eksi_48_pp"]
        j5_map[mah] = (int(len(sub)), float(d.min()), float(d.median()), float(d.max()), float(np.percentile(d.abs(), 90)))

    v3_rows = []
    for _, r in df_k2.iterrows():
        mah, k_val, wsrc = r["mahalle"], r["k"], r["ruzgar"]
        e_str = str(r["esik_rastgele"]).replace(">=", "≥").replace("esik yok", "eşik yok").replace("sagdan sansurlu", "sağdan sansürlü")
        e_num = float(r["esik_rastgele_num"]) if pd.notna(r["esik_rastgele_num"]) else float("nan")
        ci_str = f"[{int(r['ci90_lo'])}–{int(r['ci90_hi'])}]" if pd.notna(r["ci90_lo"]) else "—"
        if pd.notna(r["boot_esik_yok_pct"]) and r["boot_esik_yok_pct"] > 0:
            ci_str += f" (eşik yok: %{r['boot_esik_yok_pct']:.1f})"
        j5_n, j5_min, j5_med, j5_max, j5_p90abs = j5_map[mah] if (k_val == 3.0 and wsrc == "LTBJ_P95") else (np.nan, np.nan, np.nan, np.nan, np.nan)
        v3_rows.append({
            "mahalle": mah, "k": k_val, "ruzgar": wsrc,
            "n_tehdit_rastgele": int(r["n_tehdit_rastgele"]),
            "kosullu_esik_t0_5pct": e_str,
            "ci90_ga_dk": ci_str,
            "yangın başlangıcından uyarıya en fazla süre (algılama dahil) [t_haz=10 dk]": m56o.fmt_uyari_suresi(e_str, e_num, 10),
            "yangın başlangıcından uyarıya en fazla süre (algılama dahil) [t_haz=15 dk]": m56o.fmt_uyari_suresi(e_str, e_num, 15),
            "hazirlik_kaynagi": "Siam ve ark. (ort. 8.3 dk, %83 <= 15 dk)",
            "algilama_gecikmesi_kaynagi": "kaynak yok",
            "t45_kosullu_p90_ab_pct": round(float(r["t45_kosullu_p90_ab_pct"]), 2) if pd.notna(r["t45_kosullu_p90_ab_pct"]) else np.nan,
            "sumo_fark_ab_gt0_n": j5_n,
            "sumo_fark_min_pp": round(j5_min, 2) if pd.notna(j5_min) else np.nan,
            "sumo_fark_medyan_pp": round(j5_med, 2) if pd.notna(j5_med) else np.nan,
            "sumo_fark_maks_pp": round(j5_max, 2) if pd.notna(j5_max) else np.nan,
            "sumo_fark_mutlak_p90_pp": round(j5_p90abs, 2) if pd.notna(j5_p90abs) else np.nan,
        })
    df_v3 = pd.DataFrame(v3_rows)
    df_v3.to_csv(TAB_DIR / "karar_ozet_mahalle_v3.csv", index=False)

    # K5: outputs/karar_paketi.zip (<=20 MB, WGS84, bina/hane duzeyi nufus YOK)
    if PKG_DIR.exists():
        import shutil
        shutil.rmtree(PKG_DIR)
    PKG_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Mahalle sinirlari (sadece mahalle toplam nufusu & toplam arac)
    mah_gdf = gpd.read_file(PROC_DIR / "study_areas.gpkg", layer="mahalleler").to_crs("EPSG:4326")
    tot_pops = {}
    for area in ["bornova_yakakoy", "buca"]:
        b = gpd.read_file(PROC_DIR / f"buildings_{area}.gpkg", layer="buildings").to_crs(5253)
        for m in (["Yakaköy"] if area == "bornova_yakakoy" else ["Zafer", "Kaynaklar", "Yıldızlar"]):
            mp = mah_gdf.to_crs(5253)[mah_gdf["name"] == MAH_GPKG_NAME[m]].geometry.iloc[0]
            bm = b[b.representative_point().within(mp) & b["eligible_pop"]]
            tot_pops[MAH_GPKG_NAME[m]] = round(float(bm["pop_area_bina"].sum()), 1)
    tot_arac_map = {"Yakaköy Mahallesi": 642, "Zafer Mahallesi": 631, "Kaynaklar Merkez Mahallesi": 756, "Yıldızlar Mahallesi": 349}
    mah_out = mah_gdf[["name", "geometry"]].copy()
    mah_out["mahalle"] = mah_out["name"].map({v: k for k, v in MAH_GPKG_NAME.items()})
    mah_out["toplam_nufus"] = mah_out["name"].map(tot_pops)
    mah_out["toplam_arac_ppv25"] = mah_out["name"].map(tot_arac_map)
    mah_out["geometry"] = mah_out.geometry.simplify(0.0001)
    mah_out.to_file(PKG_DIR / "mahalle_sinirlari.geojson", driver="GeoJSON")

    # 2) Sadelestirilmis yol agi (WGS84) & 3) Cikis noktalari (WGS84)
    road_parts = []
    sink_parts = []
    import xml.etree.ElementTree as ET
    for area in ["bornova_yakakoy", "buca"]:
        eg = gpd.read_file(PROC_DIR / f"roads_{area}.gpkg", layer="edges").to_crs("EPSG:4326")
        keep_r = [c for c in ["u", "v", "name", "highway", "length", "geometry"] if c in eg.columns]
        eg = eg[keep_r].copy()
        eg["area"] = area
        if "name" in eg.columns:
            eg["name"] = eg["name"].fillna("isimsiz").astype(str)
        eg["geometry"] = eg.geometry.simplify(0.00008)
        road_parts.append(eg)

        _, sinks = m27._prepare_graph_and_sinks(area)
        ng = gpd.read_file(PROC_DIR / f"roads_{area}.gpkg", layer="nodes").to_crs("EPSG:4326")
        id_col = "osmid" if "osmid" in ng.columns else "id"
        sg = ng[ng[id_col].isin(sinks)][[id_col, "geometry"]].copy()
        sg = sg.rename(columns={id_col: "sink_node_id"})
        sg["area"] = area
        sink_parts.append(sg)

    pd.concat(road_parts, ignore_index=True).to_file(PKG_DIR / "yol_agi_sadelestirilmis.geojson", driver="GeoJSON")
    pd.concat(sink_parts, ignore_index=True).to_file(PKG_DIR / "cikis_noktalari.geojson", driver="GeoJSON")

    # 4) 18 dayanikli darbogaz (GeoJSON, WGS84)
    rob = pd.read_csv(TAB_DIR / "karar_j7_dayanikli_darbogazlar.csv")
    bn_k0 = pd.read_csv(TAB_DIR / "karar_darbogaz_kenarlar.csv")
    rob = rob.merge(
        bn_k0[["mahalle", "eid", "maks_kuyruk_arac_medyan", "kuyruk_arac_dk_medyan"]],
        on=["mahalle", "eid"], how="left",
    )
    rob_gdf = gpd.GeoDataFrame(
        rob[["mahalle", "eid", "yol_adi", "uzunluk_m", "maks_kuyruk_arac_medyan", "kuyruk_arac_dk_medyan", "lon", "lat"]],
        geometry=gpd.points_from_xy(rob["lon"], rob["lat"]),
        crs="EPSG:4326",
    )
    rob_gdf.to_file(PKG_DIR / "dayanikli_darbogazlar_18.geojson", driver="GeoJSON")

    # 5) CSV dosyalari
    df_v3.to_csv(PKG_DIR / "karar_ozet_mahalle_v3.csv", index=False)
    df_k2.to_csv(PKG_DIR / "karar_k2_rastgele_vs_s5e.csv", index=False)
    df_k3.to_csv(PKG_DIR / "karar_k3_mesafe_bandi_esik.csv", index=False)
    df_curv.to_csv(PKG_DIR / "karar_t0_egrileri.csv", index=False)

    # 6) OKUBENI.md
    okubeni = """# İzmir WUI Tahliye Karar Paketi (GÖREV 57)

Tüm coğrafi dosyalar **WGS84 (EPSG:4326)** koordinat sistemindedir.
Gizlilik ilkesi gereği bina veya hane düzeyinde nüfus verisi **bulunmamaktadır**; yalnızca mahalle toplamları verilmiştir.

## Dosyalar ve Sütunlar

### 1. `mahalle_sinirlari.geojson`
- `name`: Resmî mahalle adı.
- `mahalle`: Kısa mahalle adı (`Yakaköy`, `Zafer`, `Kaynaklar`, `Yıldızlar`).
- `toplam_nufus`: Mahalle toplam tahmini nüfusu (kişi; bina/hane detayı yoktur).
- `toplam_arac_ppv25`: 2,5 kişi/araç varsayımıyla toplam araç sayısı.

### 2. `yol_agi_sadelestirilmis.geojson`
- `u`, `v`: OSM başlangıç ve bitiş düğüm kimlikleri.
- `name`: Yol adı (eksikse `isimsiz`).
- `highway`: OSM yol sınıfı.
- `length`: Kenar uzunluğu (m).
- `area`: Çalışma bölgesi (`bornova_yakakoy`, `buca`).

### 3. `cikis_noktalari.geojson`
- `sink_node_id`: Güvenli çıkış (sink) düğüm kimliği.
- `area`: Çalışma bölgesi.

### 4. `dayanikli_darbogazlar_18.geojson`
Üç çıkış atama kuralının (`K0`, `K1`, `K2`) tamamında ilk 10'a giren **18 dayanıklı darboğaz kenarı**:
- `mahalle`, `eid`, `yol_adi`, `uzunluk_m`: Kimlik, yol adı ve uzunluk (m).
- `maks_kuyruk_arac_medyan`: Medyan maksimum kuyruk uzunluğu (araç, K0 H4 koşuları).
- `kuyruk_arac_dk_medyan`: Medyan kuyrukta geçen süre (araç-dk, K0 H4 koşuları).
- `lon`, `lat`: Kenar orta nokta koordinatları (WGS84).

### 5. `karar_ozet_mahalle_v3.csv`
Yalnızca rastgele (S5E hariç) 3 km tampon içindeki 500 noktadan üretilen tehdit eden yangın (`t0=90` dk'da `A+B>0`) eşik özeti:
- `mahalle`, `k`, `ruzgar`, `n_tehdit_rastgele`
- `kosullu_esik_t0_5pct`: `P90 ≤ %5` sağlayan en büyük `t0` (dk); sağdan sansürlü değerlerde `≥90` işareti korunur.
- `ci90_ga_dk`: 1000 bootstrap tekrarıyla %90 güven aralığı (dk).
- `yangın başlangıcından uyarıya en fazla süre (algılama dahil) [t_haz=10 dk / 15 dk]`: `eşik − hazırlık` (dk); 0 veya altı için `"uyarıyla tahliye için süre kalmıyor"`.
- `hazirlik_kaynagi`: Siam ve ark. (ort. 8,3 dk, %83 ≤ 15 dk).
- `algilama_gecikmesi_kaynagi`: `kaynak yok`.
- `t45_kosullu_p90_ab_pct`: `t0=45` dk'da koşullu P90 çıkamayan nüfus %.
- `sumo_fark_*`: `AB > 0` olan H4 koşularında `SUMO − 4.8` fark istatistikleri (yüzde puan).

### 6. `karar_k2_rastgele_vs_s5e.csv`
S5E dahil (500 nokta) vs yalnızca rastgele nokta karşılaştırması.

### 7. `karar_k3_mesafe_bandi_esik.csv`
Yalnızca rastgele noktalarda en yakın nüfuslu binaya uzaklık bandına (`0-500 m`, `500-1500 m`, `1500-3000 m`) göre eşikler (`n_tehdit < 30` ise `yetersiz örnek`).

### 8. `karar_t0_egrileri.csv`
Tehdit eden rastgele yangınlarda `t0 ∈ {0, 5, ..., 90}` dk için `A+B %` medyan, `P75` ve `P90` değerleri.
"""
    (PKG_DIR / "OKUBENI.md").write_text(okubeni, encoding="utf-8")

    # ZIP olustur
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(PKG_DIR.iterdir()):
            zf.write(fp, arcname=fp.name)
    import shutil
    shutil.rmtree(PKG_DIR)
    zip_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"\n=== K5 PAKET HAZIR: {ZIP_PATH} ({zip_mb:.2f} MB) ===")
    print(f"Toplam sure: {time.perf_counter()-t0_w:.1f}s")


if __name__ == "__main__":
    main()
