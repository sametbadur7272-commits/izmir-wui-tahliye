"""4.6: Tam MTT matrisi (_e) özet tabloları (3a-3e), kontroller (madde 4) ve kutu grafikleri (madde 5)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"


def _fmt_stats(vals: pd.Series, total_n: int, ufuk_n: int, bitisik_n: int = 0) -> dict:
    fin = vals.dropna()
    return {
        "n_toplam": int(total_n),
        "n_bitisik_0": int(bitisik_n),
        "n_ufuk_ulasmadi": int(ufuk_n),
        "n_olculen": int(len(fin)),
        "medyan_dk": round(float(fin.median()), 2) if len(fin) else np.nan,
        "p95_dk": round(float(np.percentile(fin, 95)), 2) if len(fin) else np.nan,
        "min_dk": round(float(fin.min()), 2) if len(fin) else np.nan,
    }


def main() -> None:
    df_all = pd.read_csv(TAB_DIR / "mtt_ozet_e.csv")
    df_d = pd.read_csv(TAB_DIR / "mtt_deneme_ozet_d.csv")

    ana = df_all[df_all["sensitivity_case"] == "ana"].copy()
    sens = df_all[df_all["sensitivity_case"] != "ana"].copy()
    print(f"TOPLAM SATIR: {len(df_all)} (ana={len(ana)}, duyarlilik={len(sens)})")

    # 2) S5 noktaları (3 nokta/mahalle tümü)
    s5 = ana[ana["scenario"] == "S5"].copy()
    print("\n=== 2) S5 NOKTALARI (MAHALLE x NOKTA, TÜM KOŞULLAR) ===")
    s5_rows = []
    for (mah, pid), grp in s5.groupby(["mahalle", "point_id"], sort=False):
        b_core = int((grp["s5_bitisik_core"] == "ateşleme_bitişik_0_tanım_gereği").sum())
        b_rota = int((grp["s5_bitisik_rota"] == "ateşleme_bitişik_0_tanım_gereği").sum())
        # Bitişik olmayanları ayrı özetle
        c_nonbit = grp[grp["s5_bitisik_core"] != "ateşleme_bitişik_0_tanım_gereği"]["core_30m_dk"]
        r_nonbit = grp[grp["s5_bitisik_rota"] != "ateşleme_bitişik_0_tanım_gereği"]["rota_30m_min_dk"]
        s5_rows.append({
            "mahalle": mah,
            "point_id": pid,
            "duz_cekirdek_m": grp["duz_cekirdek_m"].iloc[0],
            "duz_rota_m": grp["duz_rota_m"].iloc[0],
            "n_kosu": len(grp),
            "s5_bitisik_core_n": b_core,
            "core30_medyan_haric": round(float(c_nonbit.dropna().median()), 2) if c_nonbit.notna().any() else np.nan,
            "core30_p95_haric": round(float(np.percentile(c_nonbit.dropna(), 95)), 2) if c_nonbit.notna().any() else np.nan,
            "s5_bitisik_rota_n": b_rota,
            "rota30_medyan_haric": round(float(r_nonbit.dropna().median()), 2) if r_nonbit.notna().any() else np.nan,
            "rota30_p95_haric": round(float(np.percentile(r_nonbit.dropna(), 95)), 2) if r_nonbit.notna().any() else np.nan,
        })
    s5_tbl = pd.DataFrame(s5_rows)
    print(s5_tbl.to_string(index=False))
    s5_tbl.to_csv(TAB_DIR / "mtt_s5_noktalar_ozet_e.csv", index=False)

    # 3a) Çekirdek varışı (mahalle x senaryo; bitişik_0 medyan/P95'ten hariç)
    print("\n=== 3a) ÇEKİRDEK VARIŞI (MAHALLE x SENARYO, BİTİŞİK_0 HARİÇ) ===")
    rows_3a = []
    for (mah, scen), grp in ana.groupby(["mahalle", "scenario"], sort=False):
        is_bit = grp["s5_bitisik_core"] == "ateşleme_bitişik_0_tanım_gereği"
        nb = grp[~is_bit]
        st30 = _fmt_stats(nb["core_30m_dk"], len(grp), int(nb["core_ufuk_ulasmadi"].sum()), int(is_bit.sum()))
        st20 = _fmt_stats(nb["core_20m_dk"], len(grp), int(nb["core_20m_dk"].isna().sum()), int(is_bit.sum()))
        st60 = _fmt_stats(nb["core_60m_dk"], len(grp), int(nb["core_60m_dk"].isna().sum()), int(is_bit.sum()))
        rows_3a.append({
            "mahalle": mah, "senaryo": scen, **st30,
            "medyan_20m_dk": st20["medyan_dk"], "p95_20m_dk": st20["p95_dk"],
            "medyan_60m_dk": st60["medyan_dk"], "p95_60m_dk": st60["p95_dk"],
        })
    tbl_3a = pd.DataFrame(rows_3a)
    print(tbl_3a.to_string(index=False))
    tbl_3a.to_csv(TAB_DIR / "mtt_ozet_3a_cekirdek_e.csv", index=False)

    # 3b) En erken rota varışı (mahalle x senaryo; bitişik_0 hariç)
    print("\n=== 3b) EN ERKEN ROTA VARIŞI (MAHALLE x SENARYO, BİTİŞİK_0 HARİÇ) ===")
    rows_3b = []
    for (mah, scen), grp in ana.groupby(["mahalle", "scenario"], sort=False):
        is_bit = grp["s5_bitisik_rota"] == "ateşleme_bitişik_0_tanım_gereği"
        nb = grp[~is_bit]
        ufuk_r = int(nb["rota_30m_min_dk"].isna().sum())
        st = _fmt_stats(nb["rota_30m_min_dk"], len(grp), ufuk_r, int(is_bit.sum()))
        fin_nb = nb.dropna(subset=["rota_30m_min_dk"])
        if not fin_nb.empty:
            rmin_row = fin_nb.loc[fin_nb["rota_30m_min_dk"].idxmin()]
            rm_id, rm_sin = rmin_row["rota_min_id"], rmin_row["rota_min_sinif"]
        else:
            rm_id, rm_sin = "", ""
        rows_3b.append({"mahalle": mah, "senaryo": scen, **st, "en_erken_rota_id": rm_id, "en_erken_rota_sinif": rm_sin})
    tbl_3b = pd.DataFrame(rows_3b)
    print(tbl_3b.to_string(index=False))
    tbl_3b.to_csv(TAB_DIR / "mtt_ozet_3b_rota_e.csv", index=False)

    # 3c) Rota parçası sınıflaması
    print("\n=== 3c) ROTA PARÇASI SINIFLAMASI (MAHALLE x SENARYO, KOŞU ORT. / MİN / MAKS) ===")
    rows_3c = []
    for (mah, scen), grp in ana.groupby(["mahalle", "scenario"], sort=False):
        rows_3c.append({
            "mahalle": mah, "senaryo": scen, "n_kosu": len(grp),
            "rota_toplam": int(grp["rota_toplam_sayisi"].iloc[0]),
            "ulasilan_ort": round(float(grp["rota_ulasilan_sayisi"].mean()), 1),
            "ulasilan_min": int(grp["rota_ulasilan_sayisi"].min()),
            "ulasilan_maks": int(grp["rota_ulasilan_sayisi"].max()),
            "grid_disinda": int(grp["rota_grid_disinda_sayisi"].max()),
            "ufuk_ulasmadi_ort": round(float(grp["rota_ufuk_ulasmadi_sayisi"].mean()), 1),
            "yanmaz_erisilemez": int(grp["rota_yanmaz_erisilemez_sayisi"].max()),
        })
    tbl_3c = pd.DataFrame(rows_3c)
    print(tbl_3c.to_string(index=False))
    tbl_3c.to_csv(TAB_DIR / "mtt_ozet_3c_siniflama_e.csv", index=False)

    # 3d) Koşul duyarlılığı (eşleşmiş çiftler; NaN çiftleri çıkar)
    print("\n=== 3d) KOŞUL DUYARLILIĞI (ÇEKİRDEK 30 m, BİTİŞİK_0 VE NaN ÇİFTLER HARİÇ) ===")
    non_bit = ana[ana["s5_bitisik_core"] != "ateşleme_bitişik_0_tanım_gereği"].copy()
    factors = [
        ("ruzgar", "wind_source", "ERA5_P95", "LTBJ_P95", ["point_id", "period", "fuel_set", "moisture_level"]),
        ("yakit", "fuel_set", "dusuk", "yuksek", ["point_id", "period", "wind_source", "moisture_level"]),
        ("nem", "moisture_level", "tipik", "kuru", ["point_id", "period", "wind_source", "fuel_set"]),
    ]
    rows_3d = []
    for fname, col, v_slow, v_fast, keys in factors:
        p1 = non_bit[non_bit[col] == v_slow].set_index(keys)["core_30m_dk"]
        p2 = non_bit[non_bit[col] == v_fast].set_index(keys)["core_30m_dk"]
        paired = pd.concat([p1.rename("slow"), p2.rename("fast")], axis=1)
        n_total_pairs = len(paired)
        valid = paired.dropna()
        n_dropped = n_total_pairs - len(valid)
        diff = valid["slow"] - valid["fast"]  # pozitif = fast koşul daha hızlı vardı
        rows_3d.append({
            "faktor": fname,
            "karsilastirma": f"{v_slow} - {v_fast}",
            "toplam_cift": n_total_pairs,
            "cikarilan_nan_cift": n_dropped,
            "gecerli_cift": len(valid),
            "medyan_fark_dk": round(float(diff.median()), 2) if len(diff) else np.nan,
            "min_fark_dk": round(float(diff.min()), 2) if len(diff) else np.nan,
            "maks_fark_dk": round(float(diff.max()), 2) if len(diff) else np.nan,
            "mutlak_medyan_dk": round(float(diff.abs().median()), 2) if len(diff) else np.nan,
        })
    tbl_3d = pd.DataFrame(rows_3d).sort_values("mutlak_medyan_dk", ascending=False)
    print(tbl_3d.to_string(index=False))
    tbl_3d.to_csv(TAB_DIR / "mtt_ozet_3d_duyarlilik_e.csv", index=False)

    # 3e) Ufukta ulaşmadı oranı
    print("\n=== 3e) UFUKTA ULAŞMADI ORANI (MAHALLE x SENARYO) ===")
    rows_3e = []
    for (mah, scen), grp in ana.groupby(["mahalle", "scenario"], sort=False):
        u_n = int(grp["core_ufuk_ulasmadi"].sum())
        rows_3e.append({
            "mahalle": mah, "senaryo": scen,
            "n_kosu": len(grp), "core_ufuk_ulasmadi_n": u_n,
            "oran_pct": round(100.0 * u_n / len(grp), 1),
        })
    tbl_3e = pd.DataFrame(rows_3e)
    print(tbl_3e.to_string(index=False))
    tbl_3e.to_csv(TAB_DIR / "mtt_ozet_3e_ufuk_e.csv", index=False)

    # 4) Kontroller
    print("\n=== 4) KONTROLLER (TÜM 440 KOŞU) ===")
    print("  ign_arrival_min == 0:", int((df_all["ign_arrival_min"] == 0).sum()), "/", len(df_all))
    print("  nonburn_reached_count == 0:", int((df_all["nonburn_reached_count"] == 0).sum()), "/", len(df_all))
    c_val = df_all.dropna(subset=["core_20m_dk", "core_30m_dk", "core_60m_dk"])
    c_ok = (c_val["core_60m_dk"] <= c_val["core_30m_dk"] + 1e-6) & (c_val["core_30m_dk"] <= c_val["core_20m_dk"] + 1e-6)
    print("  core 60<=30<=20:", int(c_ok.sum()), "/", len(c_val))
    r_val = df_all.dropna(subset=["rota_20m_min_dk", "rota_30m_min_dk", "rota_60m_min_dk"])
    r_ok = (r_val["rota_60m_min_dk"] <= r_val["rota_30m_min_dk"] + 1e-6) & (r_val["rota_30m_min_dk"] <= r_val["rota_20m_min_dk"] + 1e-6)
    print("  rota 60<=30<=20:", int(r_ok.sum()), "/", len(r_val))

    k_ok = 0
    k_tot = 0
    for _, grp in ana.groupby(["point_id", "period", "wind_source", "fuel_set"]):
        rk = grp[grp["moisture_level"] == "kuru"]["mean_head_ros_mmin"].iloc[0]
        rt = grp[grp["moisture_level"] == "tipik"]["mean_head_ros_mmin"].iloc[0]
        k_tot += 1
        if rk >= rt - 1e-9:
            k_ok += 1
    print(f"  Kuru >= Tipik ROS: {k_ok} / {k_tot}")

    l_ok = 0
    l_tot = 0
    for _, grp in ana.groupby(["point_id", "period", "fuel_set", "moisture_level"]):
        rl = grp[grp["wind_source"] == "LTBJ_P95"]["mean_head_ros_mmin"].iloc[0]
        re = grp[grp["wind_source"] == "ERA5_P95"]["mean_head_ros_mmin"].iloc[0]
        l_tot += 1
        if rl >= re - 1e-9:
            l_ok += 1
    print(f"  LTBJ >= ERA5 ROS: {l_ok} / {l_tot}")

    # 8 deneme koşusu 4.5d karşılaştırması
    print("\n=== 4b) 8 DENEME KOŞUSU (4.6 vs 4.5d) ===")
    m_cmp = df_d.merge(ana, on="run_id", suffixes=("_45d", "_46"))
    for _, r in m_cmp.iterrows():
        diffs = []
        for c in ["mean_head_ros_mmin", "core_20m_dk", "core_30m_dk", "core_60m_dk", "rota_30m_min_dk"]:
            v1, v2_v = r[f"{c}_45d"], r[f"{c}_46"]
            if pd.isna(v1) and pd.isna(v2_v):
                continue
            d = abs(float(v1) - float(v2_v))
            if d > 1e-6:
                diffs.append(f"{c}:{d:.6f}")
        print(f"  {r['run_id']} ({r['point_id_45d']}): " + ("BİREBİR AYNI" if not diffs else ", ".join(diffs)))

    # 5) Mahalle kutu grafikleri
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for mah in ana["mahalle"].unique():
        sub = ana[(ana["mahalle"] == mah) & (ana["s5_bitisik_core"] != "ateşleme_bitişik_0_tanım_gereği")]
        fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
        groups, labels = [], []
        for scen in ["S1", "S5"]:
            for lbl, cond in [
                ("LTBJ/yüksek/kuru", (sub["scenario"] == scen) & (sub["wind_source"] == "LTBJ_P95") & (sub["fuel_set"] == "yuksek") & (sub["moisture_level"] == "kuru")),
                ("ERA5/düşük/tipik", (sub["scenario"] == scen) & (sub["wind_source"] == "ERA5_P95") & (sub["fuel_set"] == "dusuk") & (sub["moisture_level"] == "tipik")),
            ]:
                vals = sub.loc[cond, "core_30m_dk"].dropna().values
                groups.append(vals if len(vals) > 0 else np.array([np.nan]))
                labels.append(f"{scen}\n{lbl}")
        ax.boxplot(groups, tick_labels=labels, showfliers=True)
        ax.set_ylabel("Çekirdeğe varış süresi (dk, 30 m)")
        ax.set_title(f"{mah} — Çekirdek Varışı (Ufuk=720 dk, bitişik_0 hariç)", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        out_png = FIG_DIR / f"mtt_kutu_{mah}_e.png"
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Kutu grafiği: {out_png}")


if __name__ == "__main__":
    main()
