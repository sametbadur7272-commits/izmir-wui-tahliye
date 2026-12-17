"""WUI 4.6b: Mevcut CSV'lerden Gündüz/Gece ayrı 3a-3e, 3d sansürlü/yanmaz ayrımı, 3b ayrımı, kutu grafikleri ve S5 mesafe planı."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import shapely

ROOT = Path(__file__).resolve().parent.parent
MTT_DIR = ROOT / "data" / "processed" / "mtt"
TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"

_spec = importlib.util.spec_from_file_location(
    "mtt_v2_mod", ROOT / "scripts" / "21_mtt_izgara_ve_atesleme_v2.py"
)
v2 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(v2)

BURNABLE_CODES = {101, 102, 145, 147, 165, 188}


def _stats_3a(grp: pd.DataFrame) -> dict:
    is_bit = grp["s5_bitisik_core"] == "ateşleme_bitişik_0_tanım_gereği"
    nb = grp[~is_bit]
    n_ul = int((nb["core_durum_30m"] == "ulasti").sum())
    n_uf = int((nb["core_durum_30m"] == "ufukta_ulasmadi").sum())
    n_ym = int((nb["core_durum_30m"] == "yanmaz_erisilemez").sum())

    def _mpm(s: pd.Series) -> tuple[float, float, float]:
        f = s.dropna()
        if f.empty:
            return np.nan, np.nan, np.nan
        return round(float(f.median()), 2), round(float(np.percentile(f, 95)), 2), round(float(f.min()), 2)

    m30, p30, mn30 = _mpm(nb["core_30m_dk"])
    m20, p20, _ = _mpm(nb["core_20m_dk"])
    m60, p60, _ = _mpm(nb["core_60m_dk"])
    return {
        "n_toplam": len(grp),
        "n_bitisik_0": int(is_bit.sum()),
        "n_ulasti": n_ul,
        "n_ufuk_ulasmadi": n_uf,
        "n_yanmaz_erisilemez": n_ym,
        "medyan_30m": m30,
        "p95_30m": p30,
        "min_30m": mn30,
        "medyan_20m": m20,
        "p95_20m": p20,
        "medyan_60m": m60,
        "p95_60m": p60,
    }


def _plan_s5_distances(ana: pd.DataFrame) -> pd.DataFrame:
    """Yalnız PLAN: 100 m ve 300 m kuzey yarı (270-90 deg) S5 adayları ve süre tahmini."""
    plan_rows = []
    # Mahalle başına ortalama koşu süresi (mtt_ozet_e.csv'den)
    avg_sec_by_mah = ana.groupby("mahalle")["elapsed_sec"].mean().to_dict()

    for area in ["bornova_yakakoy", "buca"]:
        with rasterio.open(MTT_DIR / f"fuel_dusuk_20m_{area}_v2.tif") as ds_d, \
             rasterio.open(MTT_DIR / f"fuel_yuksek_20m_{area}_v2.tif") as ds_y:
            arr_d = ds_d.read(1)
            arr_y = ds_y.read(1)
            tr = ds_d.transform
            rows, cols = arr_d.shape

        burn_both = np.isin(arr_d, list(BURNABLE_CODES)) & np.isin(arr_y, list(BURNABLE_CODES))
        rr, cc = np.where(burn_both)
        xs = tr.c + (cc + 0.5) * tr.a
        ys = tr.f + (rr + 0.5) * tr.e
        # Kenardan >= 500 m
        minx, miny, maxx, maxy = (
            tr.c, tr.f + rows * tr.e, tr.c + cols * tr.a, tr.f
        )
        edge_ok = (xs - minx >= 500.0) & (maxx - xs >= 500.0) & (ys - miny >= 500.0) & (maxy - ys >= 500.0)
        xs_e, ys_e = xs[edge_ok], ys[edge_ok]
        pts = shapely.points(xs_e, ys_e)

        cores_by_mah, _, _, _ = v2.build_cores_and_egress(area)
        for mah, cpoly in cores_by_mah.items():
            cx, cy = cpoly.centroid.x, cpoly.centroid.y
            dists = shapely.distance(cpoly, pts)
            # Kuzey yarı: çekirdek merkezinden noktaya azimut 270..360 veya 0..90
            az = (np.degrees(np.arctan2(xs_e - cx, ys_e - cy))) % 360.0
            north_mask = (az >= 270.0) | (az <= 90.0)

            for target_m, tol_m in [(100.0, 20.0), (300.0, 20.0)]:
                band = north_mask & (dists >= target_m - tol_m) & (dists <= target_m + tol_m)
                cand_x = xs_e[band]
                cand_y = ys_e[band]
                n_cand_px = int(len(cand_x))
                # Açgözlü >= 300 m ayrıklı maksimum seçilebilir nokta sayısı (kuzeyden güneye/doğudan batıya)
                selected = []
                for px, py in zip(cand_x, cand_y):
                    if all(math.hypot(px - sx, py - sy) >= 300.0 for sx, sy in selected):
                        selected.append((px, py))
                n_pts_300 = len(selected)
                n_runs_16 = n_pts_300 * 16
                est_s = n_runs_16 * float(avg_sec_by_mah.get(mah, 0.5))
                plan_rows.append({
                    "mahalle": mah,
                    "hedef_mesafe_m": f"{int(target_m)}±{int(tol_m)}",
                    "aday_piksel": n_cand_px,
                    "ayrik_300m_nokta": n_pts_300,
                    "onerilen_nokta": min(3, n_pts_300),
                    "kosu_sayisi_16x": min(3, n_pts_300) * 16,
                    "maks_nokta_kosu_16x": n_runs_16,
                    "ort_kosu_sn": round(float(avg_sec_by_mah.get(mah, 0.5)), 2),
                    "tahmini_sure_sn_3nokta": round(min(3, n_pts_300) * 16 * float(avg_sec_by_mah.get(mah, 0.5)), 1),
                })
    return pd.DataFrame(plan_rows)


def main() -> None:
    df_all = pd.read_csv(TAB_DIR / "mtt_ozet_e.csv")
    ana = df_all[df_all["sensitivity_case"] == "ana"].copy()

    # 1) 3a Gündüz / Gece ayrı
    rows_3a = []
    for (mah, scen, per), grp in ana.groupby(["mahalle", "scenario", "period"], sort=False):
        rows_3a.append({"mahalle": mah, "senaryo": scen, "donem": per, **_stats_3a(grp)})
    t3a = pd.DataFrame(rows_3a)
    t3a.to_csv(TAB_DIR / "mtt_ozet_3a_46b.csv", index=False)
    print("=== 1a) TABLO 3a (GÜNDÜZ / GECE AYRI) ===")
    print(t3a.to_string(index=False))

    # 3) 3b Gündüz / Gece ayrı + ufuk/yanmaz ayrımı
    rows_3b = []
    for (mah, scen, per), grp in ana.groupby(["mahalle", "scenario", "period"], sort=False):
        is_bit = grp["s5_bitisik_rota"] == "ateşleme_bitişik_0_tanım_gereği"
        nb = grp[~is_bit]
        fin = nb["rota_30m_min_dk"].dropna()
        nan_nb = nb[nb["rota_30m_min_dk"].isna()]
        n_uf = int((nan_nb["rota_ufuk_ulasmadi_sayisi"] > 0).sum())
        n_ym = int((nan_nb["rota_ufuk_ulasmadi_sayisi"] == 0).sum())
        if not fin.empty:
            rm = nb.loc[fin.idxmin()]
            rm_id, rm_sin = rm["rota_min_id"], rm["rota_min_sinif"]
        else:
            rm_id, rm_sin = "", ""
        rows_3b.append({
            "mahalle": mah, "senaryo": scen, "donem": per,
            "n_toplam": len(grp), "n_bitisik_0": int(is_bit.sum()),
            "n_olculen": len(fin), "n_ufuk_ulasmadi": n_uf, "n_yanmaz_erisilemez": n_ym,
            "medyan_dk": round(float(fin.median()), 2) if len(fin) else np.nan,
            "p95_dk": round(float(np.percentile(fin, 95)), 2) if len(fin) else np.nan,
            "min_dk": round(float(fin.min()), 2) if len(fin) else np.nan,
            "en_erken_rota_id": rm_id, "en_erken_rota_sinif": rm_sin,
        })
    t3b = pd.DataFrame(rows_3b)
    t3b.to_csv(TAB_DIR / "mtt_ozet_3b_46b.csv", index=False)
    print("\n=== 1b & 3) TABLO 3b (GÜNDÜZ / GECE AYRI + UFUK/YANMAZ AYRIMI) ===")
    print(t3b.to_string(index=False))

    # 1c) 3c Gündüz / Gece ayrı
    rows_3c = []
    for (mah, scen, per), grp in ana.groupby(["mahalle", "scenario", "period"], sort=False):
        rows_3c.append({
            "mahalle": mah, "senaryo": scen, "donem": per, "n_kosu": len(grp),
            "rota_toplam": int(grp["rota_toplam_sayisi"].iloc[0]),
            "ulasilan_ort": round(float(grp["rota_ulasilan_sayisi"].mean()), 1),
            "ulasilan_min": int(grp["rota_ulasilan_sayisi"].min()),
            "ulasilan_maks": int(grp["rota_ulasilan_sayisi"].max()),
            "grid_disinda": int(grp["rota_grid_disinda_sayisi"].max()),
            "ufuk_ulasmadi_ort": round(float(grp["rota_ufuk_ulasmadi_sayisi"].mean()), 1),
            "yanmaz_erisilemez": int(grp["rota_yanmaz_erisilemez_sayisi"].max()),
        })
    t3c = pd.DataFrame(rows_3c)
    t3c.to_csv(TAB_DIR / "mtt_ozet_3c_46b.csv", index=False)
    print("\n=== 1c) TABLO 3c (GÜNDÜZ / GECE AYRI) ===")
    print(t3c.to_string(index=False))

    # 1e) 3e Gündüz / Gece ayrı
    rows_3e = []
    for (mah, scen, per), grp in ana.groupby(["mahalle", "scenario", "period"], sort=False):
        n_ul = int((grp["core_durum_30m"] == "ulasti").sum())
        n_uf = int((grp["core_durum_30m"] == "ufukta_ulasmadi").sum())
        n_ym = int((grp["core_durum_30m"] == "yanmaz_erisilemez").sum())
        rows_3e.append({
            "mahalle": mah, "senaryo": scen, "donem": per, "n_kosu": len(grp),
            "ulasti": n_ul, "ufukta_ulasmadi": n_uf, "yanmaz_erisilemez": n_ym,
            "ufuk_oran_pct": round(100.0 * n_uf / len(grp), 1),
            "yanmaz_oran_pct": round(100.0 * n_ym / len(grp), 1),
        })
    t3e = pd.DataFrame(rows_3e)
    t3e.to_csv(TAB_DIR / "mtt_ozet_3e_46b.csv", index=False)
    print("\n=== 1e) TABLO 3e (GÜNDÜZ / GECE AYRI + UFUK/YANMAZ AYRIMI) ===")
    print(t3e.to_string(index=False))

    # 2) 3d S1/S5 ve Gündüz/Gece ayrı + >=720 sansürlü ölçü + yanmaz ayrı
    non_bit = ana[ana["s5_bitisik_core"] != "ateşleme_bitişik_0_tanım_gereği"].copy()
    factors = [
        ("ruzgar", "wind_source", "ERA5_P95", "LTBJ_P95", ["point_id", "fuel_set", "moisture_level"]),
        ("yakit", "fuel_set", "dusuk", "yuksek", ["point_id", "wind_source", "moisture_level"]),
        ("nem", "moisture_level", "tipik", "kuru", ["point_id", "wind_source", "fuel_set"]),
    ]
    rows_3d = []
    for scen in ["S1", "S5"]:
        for per in ["Gunduz", "Gece"]:
            sub = non_bit[(non_bit["scenario"] == scen) & (non_bit["period"] == per)]
            for fname, col, v_slow, v_fast, keys in factors:
                p1 = sub[sub[col] == v_slow].set_index(keys)[["core_30m_dk", "core_durum_30m"]]
                p2 = sub[sub[col] == v_fast].set_index(keys)[["core_30m_dk", "core_durum_30m"]]
                m = p1.join(p2, lsuffix="_s", rsuffix="_f")

                ym_mask = (m["core_durum_30m_s"] == "yanmaz_erisilemez") | (m["core_durum_30m_f"] == "yanmaz_erisilemez")
                m_burn = m[~ym_mask].copy()

                both_ok = m_burn["core_30m_dk_s"].notna() & m_burn["core_30m_dk_f"].notna()
                one_cens = (m_burn["core_30m_dk_s"].isna() & m_burn["core_30m_dk_f"].notna()) | (m_burn["core_30m_dk_s"].notna() & m_burn["core_30m_dk_f"].isna())
                both_cens = m_burn["core_30m_dk_s"].isna() & m_burn["core_30m_dk_f"].isna()

                diff_ok = m_burn.loc[both_ok, "core_30m_dk_s"] - m_burn.loc[both_ok, "core_30m_dk_f"]
                # >=720 ikameli (yalnız en az bir tarafı ulaşan yanabilir çiftler; ikisi de >=720 ise alt sınır belirsiz olduğundan ayrı sayılır)
                s_720 = m_burn["core_30m_dk_s"].fillna(720.0)
                f_720 = m_burn["core_30m_dk_f"].fillna(720.0)
                # Tek taraflı sansürlü + ikisi ulaşan çiftler üzerinde >=720 ikameli fark:
                at_least_one = both_ok | one_cens
                diff_720 = (s_720 - f_720)[at_least_one]

                rows_3d.append({
                    "senaryo": scen, "donem": per, "faktor": fname,
                    "toplam_cift": len(m),
                    "yanmaz_cift": int(ym_mask.sum()),
                    "ikisi_ulasti": int(both_ok.sum()),
                    "tek_taraf_sansurlu": int(one_cens.sum()),
                    "iki_taraf_sansurlu": int(both_cens.sum()),
                    "medyan_ulasan_dk": round(float(diff_ok.median()), 2) if len(diff_ok) else np.nan,
                    "aralik_ulasan_dk": f"[{diff_ok.min():.2f}, {diff_ok.max():.2f}]" if len(diff_ok) else "—",
                    "medyan_720ikame_dk": round(float(diff_720.median()), 2) if len(diff_720) else np.nan,
                    "aralik_720ikame_dk": f"[{diff_720.min():.2f}, {diff_720.max():.2f}]" if len(diff_720) else "—",
                })
    t3d = pd.DataFrame(rows_3d)
    t3d.to_csv(TAB_DIR / "mtt_ozet_3d_46b.csv", index=False)
    print("\n=== 2) TABLO 3d (S1/S5 x GÜNDÜZ/GECE AYRI, SANSÜRLÜ >=720 VE YANMAZ AYRIMI) ===")
    print(t3d.to_string(index=False))

    # 1d) Kutu grafikleri: mahalle başına Gündüz / Gece iki panelli PNG, her kutuda n/ufuk/yanmaz/bitişik etiketi
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for mah in ana["mahalle"].unique():
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6), dpi=150, sharey=True)
        for ax, per in zip(axes, ["Gunduz", "Gece"]):
            sub = ana[(ana["mahalle"] == mah) & (ana["period"] == per)]
            groups, labels = [], []
            for scen in ["S1", "S5"]:
                for lbl, wsrc, fset, mlvl in [
                    ("LTBJ/yük/kuru", "LTBJ_P95", "yuksek", "kuru"),
                    ("ERA5/düş/tipik", "ERA5_P95", "dusuk", "tipik"),
                ]:
                    g = sub[(sub["scenario"] == scen) & (sub["wind_source"] == wsrc) & (sub["fuel_set"] == fset) & (sub["moisture_level"] == mlvl)]
                    n_bit = int((g["s5_bitisik_core"] == "ateşleme_bitişik_0_tanım_gereği").sum())
                    nb = g[g["s5_bitisik_core"] != "ateşleme_bitişik_0_tanım_gereği"]
                    n_ul = int((nb["core_durum_30m"] == "ulasti").sum())
                    n_uf = int((nb["core_durum_30m"] == "ufukta_ulasmadi").sum())
                    n_ym = int((nb["core_durum_30m"] == "yanmaz_erisilemez").sum())
                    vals = nb.loc[nb["core_durum_30m"] == "ulasti", "core_30m_dk"].values
                    groups.append(vals if len(vals) > 0 else np.array([np.nan]))
                    labels.append(f"{scen}\n{lbl}\nn={n_ul} uf={n_uf}\nym={n_ym} bt={n_bit}")
            ax.boxplot(groups, tick_labels=labels, showfliers=True)
            ax.set_title(f"{per} (her kutu 3 nokta)", fontsize=10.5, fontweight="bold")
            ax.tick_params(axis="x", labelsize=8.5)
            ax.grid(axis="y", alpha=0.3)
        axes[0].set_ylabel("Çekirdeğe varış süresi (dk, 30 m)")
        fig.suptitle(
            f"{mah} — Çekirdek Varışı Gündüz/Gece Ayrı (Ufuk=720 dk; n=ölçülen, uf=ufuk, ym=yanmaz, bt=bitişik_0)",
            fontsize=11, fontweight="bold",
        )
        plt.tight_layout()
        out_png = FIG_DIR / f"mtt_kutu_{mah}_46b.png"
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Kutu grafiği: {out_png}")

    # 4) Yalnız PLAN: 100 m ve 300 m kuzey yarı S5 adayları
    plan_df = _plan_s5_distances(ana)
    plan_df.to_csv(TAB_DIR / "mtt_s5_esit_mesafe_plani_46b.csv", index=False)
    print("\n=== 4) S5 EŞİT MESAFE PLANI (100±20 m ve 300±20 m, KUZEY YARI 270-90°, >=500 m KENAR, KOŞU YOK) ===")
    print(plan_df.to_string(index=False))


if __name__ == "__main__":
    main()
