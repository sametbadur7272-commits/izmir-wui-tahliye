"""GOREV 58 (4. kisim devam) - L7: Eski (5.0) vs Yeni (_s2, 1.0, i_hemen) yan yana karsilastirma.
Cikti: outputs/tables/g58_l7_eski_50_vs_yeni_s2.csv
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "outputs" / "tables"

out_rows = []


def add_row(tablo, etiket, metrik, eski, yeni, not_txt=""):
    d = (float(yeni) - float(eski)) if (pd.notna(eski) and pd.notna(yeni)) else np.nan
    out_rows.append({
        "tablo": tablo, "etiket": etiket, "metrik": metrik,
        "eski_50": round(float(eski), 3) if pd.notna(eski) else np.nan,
        "yeni_s2": round(float(yeni), 3) if pd.notna(yeni) else np.nan,
        "fark_yeni_eksi_eski": round(d, 3) if pd.notna(d) else np.nan,
        "not": not_txt,
    })


# 1) L3a: 52b tek tanim (t0=45)
print("=== L3a: 52b TEK TANIM (t0=45, eski 5.0 vs yeni _s2) ===")
o1 = pd.read_csv(TAB / "sumo_tek_tanim_tablosu.csv")
n1 = pd.read_csv(TAB / "sumo_tek_tanim_tablosu_s2.csv")
n1_45 = n1[n1["t0_min"] == 45].copy()
m1 = o1.merge(n1_45, on=["mahalle", "temsilci_tip", "run_id"], suffixes=("_50", "_s2"))
cols1 = ["mahalle", "temsilci_tip", "run_id", "A_init_50", "A_init_s2", "n_dropped", "dusen", "B_50", "B_s2", "mahsur", "cikan_arac_50", "cikan_arac_s2", "AB_nufus_pct_50", "AB_nufus_pct_s2", "t95_cikis_dk"]
print(m1[cols1].round(2).to_string(index=False))
for r in m1.itertuples(index=False):
    lbl = f"{r.mahalle}_{r.temsilci_tip}_{r.run_id}"
    add_row("52b_t45", lbl, "B", r.B_50, r.B_s2)
    add_row("52b_t45", lbl, "mahsur", 0.0, r.mahsur)
    add_row("52b_t45", lbl, "AB_nufus_pct", r.AB_nufus_pct_50, r.AB_nufus_pct_s2)

# 2) L3b: 54c cikis dagitimi (K0/K1/K2)
print("\n=== L3b: 54c CIKIS DAGITIMI (eski 5.0 vs yeni _s2) ===")
o2 = pd.read_csv(TAB / "sumo_cikis_dagitimi_duyarlilik.csv")
n2 = pd.read_csv(TAB / "sumo_cikis_dagitimi_duyarlilik_s2.csv")
m2 = o2.merge(n2, on=["mahalle", "temsilci_tip", "run_id", "kural"], suffixes=("_50", "_s2"))
m2["dB"] = m2["B"] - m2["B_med"]
m2["dAB_pp"] = m2["AB_nufus_pct"] - m2["AB_nufus_pct_med"]
print(m2.groupby("kural")[["B_med", "B", "dB", "mahsur", "AB_nufus_pct_med", "AB_nufus_pct", "dAB_pp"]].agg(["median", "max"]).round(2).to_string())
print("\n54c en buyuk 6 |dAB_pp|:")
print(m2.reindex(m2["dAB_pp"].abs().sort_values(ascending=False).index)[["mahalle", "temsilci_tip", "kural", "B_med", "B", "mahsur", "AB_nufus_pct_med", "AB_nufus_pct", "dAB_pp"]].head(6).round(2).to_string(index=False))
for r in m2.itertuples(index=False):
    lbl = f"{r.mahalle}_{r.temsilci_tip}_{r.kural}"
    add_row("54c", lbl, "B", r.B_med, r.B)
    add_row("54c", lbl, "AB_nufus_pct", r.AB_nufus_pct_med, r.AB_nufus_pct)

# 3) L3c: 55n k duyarliligi
print("\n=== L3c: 55n k DUYARLILIGI (eski 5.0 vs yeni _s2) ===")
o3 = pd.read_csv(TAB / "sumo_k_duyarlilik_tek_tanim.csv")
n3 = pd.read_csv(TAB / "sumo_k_duyarlilik_tek_tanim_s2.csv")
m3 = o3.merge(n3, on=["k", "mahalle", "temsilci_tip", "run_id"], suffixes=("_50", "_s2"))
m3["dB"] = m3["B_s2"] - m3["B_50"]
m3["dAB_pp"] = m3["AB_nufus_pct_s2"] - m3["AB_nufus_pct_50"]
print(m3.groupby("k")[["B_50", "B_s2", "dB", "mahsur", "AB_nufus_pct_50", "AB_nufus_pct_s2", "dAB_pp"]].agg(["median", "max"]).round(2).to_string())
print("\n55n en buyuk 6 |dAB_pp|:")
print(m3.reindex(m3["dAB_pp"].abs().sort_values(ascending=False).index)[["k", "mahalle", "temsilci_tip", "run_id", "B_50", "B_s2", "mahsur", "AB_nufus_pct_50", "AB_nufus_pct_s2", "dAB_pp"]].head(6).round(2).to_string(index=False))
for r in m3.itertuples(index=False):
    lbl = f"k{r.k}_{r.mahalle}_{r.temsilci_tip}_{r.run_id}"
    add_row("55n", lbl, "B", r.B_50, r.B_s2)
    add_row("55n", lbl, "mahsur", 0.0, r.mahsur)
    add_row("55n", lbl, "AB_nufus_pct", r.AB_nufus_pct_50, r.AB_nufus_pct_s2)

# 4) L4: 56i SUMO - 4.8
print("\n=== L4: 56i SUMO - 4.8 (eski 5.0 tum kosular vs yeni _s2 AB>0) ===")
o4 = pd.read_csv(TAB / "karar_h4_sumo_fark_ozet.csv")
n4 = pd.read_csv(TAB / "karar_h4_sumo_fark_ozet_s2.csv")
m4 = o4.merge(n4, on="mahalle", suffixes=("_50", "_s2"))
print(m4[["mahalle", "n_kosu", "fark_medyan_pp_50", "fark_p90_pp_50", "fark_maks_pp_50", "n_ab_gt0", "fark_min_pp", "fark_medyan_pp_s2", "fark_p90_pp_s2", "fark_maks_pp_s2", "fark_mutlak_p90_pp"]].round(2).to_string(index=False))
for r in m4.itertuples(index=False):
    add_row("56i", r.mahalle, "fark_medyan_pp", r.fark_medyan_pp_50, r.fark_medyan_pp_s2)
    add_row("56i", r.mahalle, "fark_p90_pp", r.fark_p90_pp_50, r.fark_p90_pp_s2)
    add_row("56i", r.mahalle, "fark_maks_pp", r.fark_maks_pp_50, r.fark_maks_pp_s2)

# 5) L5: 56k nofire ortusme & 56o dayanikli darbogazlar
print("\n=== L5: 56k NOFIRE ORTUSME (eski 5.0 vs yeni _s2) ===")
o5 = pd.read_csv(TAB / "karar_j6_nofire_ortusme.csv")
n5 = pd.read_csv(TAB / "karar_j6_nofire_ortusme_s2.csv")
m5 = o5.merge(n5, on="mahalle", suffixes=("_50", "_s2"))
print(m5[["mahalle", "ortusme_pct_50", "ortusme_pct_s2"]].round(1).to_string(index=False))
o5r = pd.read_csv(TAB / "karar_j7_dayanikli_darbogazlar.csv")
n5r = pd.read_csv(TAB / "karar_j7_dayanikli_darbogazlar_s2.csv")
print(f"Dayanikli darbogaz sayisi: eski={len(o5r)} -> yeni_s2={len(n5r)}")
print("  eski:", o5r["mahalle"].value_counts().to_dict())
print("  yeni:", n5r["mahalle"].value_counts().to_dict())
for mah in ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]:
    e_s = set(o5r[o5r["mahalle"] == mah]["eid"])
    n_s = set(n5r[n5r["mahalle"] == mah]["eid"])
    print(f"  {mah}: eski={len(e_s)}, yeni={len(n_s)}, ortak={len(e_s & n_s)}")
    add_row("56o", mah, "dayanikli_kenar_sayisi", len(e_s), len(n_s), f"ortak={len(e_s & n_s)}")

# 6) L6a: Kaynaklar S2 acik/kapali
print("\n=== L6a: KAYNAKLAR S2 ACIK/KAPALI (ppv=2.5, eski 5.0 vs yeni _s2) ===")
o6a = pd.read_csv(TAB / "sumo_kaynaklar_s2_ozet_t.csv")
o6a_m = o6a[o6a["ppv"] == 2.5].groupby(["s2_durum", "cikis_modu"], sort=False)[["bireysel_p50_dk", "bireysel_p90_dk", "maks_ag_kuyruk_arac"]].median().reset_index()
n6a = pd.read_csv(TAB / "sumo_kaynaklar_s2_ozet_s2.csv")
n6a_m = n6a[n6a["ppv"] == 2.5][["s2_durum", "cikis_modu", "bireysel_p50_dk", "bireysel_p90_dk", "timeLoss_p90_dk", "t95_cikis_dk", "maks_ag_kuyruk_arac"]].copy()
m6a = o6a_m.merge(n6a_m, on=["s2_durum", "cikis_modu"], suffixes=("_50", "_s2"))
print(m6a.round(2).to_string(index=False))
for r in m6a.itertuples(index=False):
    lbl = f"{r.s2_durum}_{r.cikis_modu}_p25"
    add_row("L6a_S2", lbl, "maks_ag_kuyruk_arac", r.maks_ag_kuyruk_arac_50, r.maks_ag_kuyruk_arac_s2)
    add_row("L6a_S2", lbl, "bireysel_p90_dk", r.bireysel_p90_dk_50, r.bireysel_p90_dk_s2)

# 7) L6b_stag: Yayilmis cikis + yangin
print("\n=== L6b_stag: YAYILMIS CIKIS + YANGIN (eski 5.0 vs yeni _s2) ===")
o6b = pd.read_csv(TAB / "sumo_yayilmis_cikis_w.csv", comment="#")
n6b = pd.read_csv(TAB / "sumo_yayilmis_cikis_s2.csv")
m6b = o6b.merge(n6b, on=["mahalle", "temsilci_tip", "run_id", "cikis_modu", "t_base_min"], suffixes=("_50", "_s2"))
m6b["dAB_pp"] = m6b["AB_nufus_pct_s2"] - m6b["AB_nufus_pct_50"]
m6b["dQ"] = m6b["maks_kuyruk_arac_s2"] - m6b["maks_kuyruk_arac_50"]
print(m6b.groupby("cikis_modu")[["AB_nufus_pct_50", "AB_nufus_pct_s2", "dAB_pp", "maks_kuyruk_arac_50", "maks_kuyruk_arac_s2", "dQ"]].agg(["median", "max"]).round(2).to_string())
print("\nYayilmis cikis en buyuk 6 |dAB_pp|:")
print(m6b.reindex(m6b["dAB_pp"].abs().sort_values(ascending=False).index)[["mahalle", "temsilci_tip", "cikis_modu", "t_base_min", "B_arac", "B", "mahsur", "AB_nufus_pct_50", "AB_nufus_pct_s2", "dAB_pp", "maks_kuyruk_arac_50", "maks_kuyruk_arac_s2"]].head(6).round(2).to_string(index=False))

pd.DataFrame(out_rows).to_csv(TAB / "g58_l7_eski_50_vs_yeni_s2.csv", index=False)
print(f"\nKaydedildi: {TAB / 'g58_l7_eski_50_vs_yeni_s2.csv'} ({len(out_rows)} satir)")
