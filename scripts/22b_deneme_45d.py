"""GÖREV 4.5d: Zaman ufku (720 dk), S1 regresyonu, rota sınıflaması, S5 denemesi ve 4 izokron PNG.

4.5c çıktılarına dokunmaz; tüm yeni çıktılara _d soneki verir.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import shapely
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("mtt_run_mod", ROOT / "scripts" / "22_mtt_kosu.py")
mtt_run = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(mtt_run)

TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
RASTER_D_DIR = ROOT / "outputs" / "mtt_rasters" / "deneme_d"
HORIZON_MIN = 720.0


def _pick_extreme_rows(mat_df: pd.DataFrame, pids: list[str]) -> pd.DataFrame:
    m1 = (mat_df["wind_source"] == "LTBJ_P95") & (mat_df["fuel_set"] == "yuksek") & (mat_df["moisture_level"] == "kuru")
    m2 = (mat_df["wind_source"] == "ERA5_P95") & (mat_df["fuel_set"] == "dusuk") & (mat_df["moisture_level"] == "tipik")
    return mat_df[mat_df["point_id"].isin(pids) & (mat_df["period"] == "Gunduz") & (m1 | m2)].copy()


def _straight_distances(ign_df: pd.DataFrame, ctx_map: dict[str, dict]) -> dict[str, tuple[float, float]]:
    """Her ateşleme noktası için en yakın çekirdeğe ve en yakın çıkış rotası parçasına düz mesafe (m)."""
    out: dict[str, tuple[float, float]] = {}
    for _, row in ign_df.iterrows():
        pid = str(row["point_id"])
        area = str(row["area"])
        mah = str(row["mahalle"])
        ctx = ctx_map[area]
        pt = Point(float(row["x_5253"]), float(row["y_5253"]))
        d_core = float(ctx["cores_by_mah"][mah].distance(pt))
        d_route = float(shapely.distance(ctx["egress_gdf"].geometry.values, pt).min())
        out[pid] = (d_core, d_route)
    return out


def plot_isochrone_d(
    row: pd.Series,
    ctx: dict,
    ign_row: pd.Series,
    horizon_min: float,
    out_png: Path,
) -> None:
    """4.5d: 15/30/60/120/240 dk izokronlar, >720 dk açık gri, kırpılmamış başlık/lejant."""
    with rasterio.open(ROOT / row["raster_path"]) as src:
        arr = src.read(1)

    valid_fin = (arr != -9999.0) & np.isfinite(arr)
    within_h = valid_fin & (arr <= horizon_min)
    beyond_or_unreach = ~within_h

    minx, miny, maxx, maxy = ctx["bounds"]
    fig, ax = plt.subplots(figsize=(9.5, 8.2), dpi=160)

    # 1) Ufuk dışı / ulaşılmayan / yanmaz hücreler: AÇIK GRİ (#e0e0e0)
    bg_gray = np.where(beyond_or_unreach, 1.0, np.nan)
    ax.imshow(
        bg_gray, extent=[minx, maxx, miny, maxy], origin="upper",
        cmap=LinearSegmentedColormap.from_list("lg", ["#e0e0e0", "#e0e0e0"]),
        vmin=0, vmax=1, zorder=1,
    )

    # 2) Ufuk içi (0..720 dk) varış süreleri
    arr_h = np.where(within_h, arr, np.nan)
    im = ax.imshow(
        arr_h, extent=[minx, maxx, miny, maxy], origin="upper",
        cmap="YlOrRd_r", vmin=0, vmax=horizon_min, alpha=0.88, zorder=2,
    )
    cbar = plt.colorbar(im, ax=ax, shrink=0.78, pad=0.02)
    cbar.set_label(f"Varış süresi (dk, ufuk ≤ {int(horizon_min)} dk)", fontsize=9)

    # 3) İzokronlar: 15, 30, 60, 120, 240 dk
    levels = [lv for lv in (15, 30, 60, 120, 240) if lv <= horizon_min]
    max_obs = float(np.nanmax(arr_h)) if np.any(within_h) else 0.0
    active_levels = [lv for lv in levels if lv <= max_obs]
    if active_levels:
        cs = ax.contour(
            np.flipud(arr_h), levels=active_levels,
            extent=[minx, maxx, miny, maxy],
            colors=["#67000d", "#a50f15", "#ef3b2c", "#2171b5", "#08306b"][: len(active_levels)],
            linewidths=1.4, zorder=4,
        )
        ax.clabel(cs, fmt="%d dk", fontsize=7.5, inline=True)

    ctx["mah_gdf"].boundary.plot(ax=ax, color="#333333", linewidth=0.85, linestyle="--", zorder=3)
    ctx["egress_gdf"].plot(ax=ax, color="#4a1486", linewidth=1.0, alpha=0.8, zorder=5, label="Çıkış rotaları")
    gpd.GeoSeries([ctx["cores_by_mah"][row["mahalle"]]], crs=ctx["crs"]).boundary.plot(
        ax=ax, color="black", linewidth=1.6, zorder=6, label=f"{row['mahalle']} çekirdek"
    )
    ax.scatter(
        [float(ign_row["x_5253"])], [float(ign_row["y_5253"])],
        c="cyan", s=100, marker="*", edgecolor="black", linewidths=0.9, zorder=8,
        label=f"Ateşleme ({row['point_id']})",
    )

    # Açık gri lejant yaması ekle
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="#e0e0e0", edgecolor="#999999", label=f"Ufukta ulaşmadı (>{int(horizon_min)} dk) / yanmaz"))
    labels.append(f"Ufukta ulaşmadı (>{int(horizon_min)} dk) / yanmaz")

    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_xlabel("Doğu (m, EPSG:5253)", fontsize=9)
    ax.set_ylabel("Kuzey (m, EPSG:5253)", fontsize=9)
    ax.set_title(
        f"{row['point_id']} ({row['mahalle']}) | {row['wind_source']} / {row['fuel_set']} yakıt / {row['moisture_level']} nem | Ufuk = {int(horizon_min)} dk",
        fontsize=10.5, fontweight="bold", pad=10,
    )
    ax.legend(
        handles=handles, labels=labels, loc="upper center",
        bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=8.2, frameon=True,
    )
    fig.savefig(out_png, dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main() -> None:
    ign_df = pd.read_csv(TAB_DIR / "atesleme_noktalari_v3.csv")
    mat_df = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_v3.csv")

    ctx_map = {
        "bornova_yakakoy": mtt_run.prepare_area_context("bornova_yakakoy"),
        "buca": mtt_run.prepare_area_context("buca"),
    }
    dists = _straight_distances(ign_df, ctx_map)

    # 3) _v3 S5 noktalarını listele ve Yakaköy + Kaynaklar için en yakın olanı seç
    s5_df = ign_df[ign_df["scenario"] == "S5"].copy()
    s5_df["duz_cekirdek_m"] = s5_df["point_id"].map(lambda p: round(dists[p][0], 1))
    s5_df["duz_rota_m"] = s5_df["point_id"].map(lambda p: round(dists[p][1], 1))
    print("=== 3) _v3 S5 NOKTALARI ===")
    print(s5_df[["point_id", "mahalle", "az_from_core_deg", "duz_cekirdek_m", "duz_rota_m", "dist_forest_m", "dist_border_m"]].to_string(index=False))

    yk_s5_pick = str(s5_df[s5_df["mahalle"] == "Yakaköy"].sort_values(["duz_cekirdek_m", "point_id"]).iloc[0]["point_id"])
    ky_s5_pick = str(s5_df[s5_df["mahalle"] == "Kaynaklar"].sort_values(["duz_cekirdek_m", "point_id"]).iloc[0]["point_id"])
    print(f"\nSEÇİLEN S5 (çekirdeğe en yakın): Yakaköy={yk_s5_pick}, Kaynaklar={ky_s5_pick}")

    # 1 & 3) S1 (4 koşu) + S5 (4 koşu) = 8 koşu (horizon=720)
    sel_pids = ["YK_S1_2", "KY_S1_2", yk_s5_pick, ky_s5_pick]
    sub_df = _pick_extreme_rows(mat_df, sel_pids)

    out_sum = TAB_DIR / "mtt_deneme_ozet_d.csv"
    out_rt = TAB_DIR / "mtt_deneme_rota_varis_d.csv"
    t0 = time.perf_counter()
    mtt_run.run_batch(sub_df, ign_df, out_sum, out_rt, RASTER_D_DIR, horizon_min=HORIZON_MIN)
    print(f"\n4.5d TOPLAM KOŞU SÜRESİ ({len(sub_df)} koşu): {time.perf_counter() - t0:.2f} sn")

    df_d = pd.read_csv(out_sum)
    df_d["duz_cekirdek_m"] = df_d["point_id"].map(lambda p: round(dists[p][0], 1))
    df_d["duz_rota_m"] = df_d["point_id"].map(lambda p: round(dists[p][1], 1))
    df_d.to_csv(out_sum, index=False)

    # 1) Regresyon karşılaştırması (4.5c mtt_deneme_ozet.csv ile)
    df_45c = pd.read_csv(TAB_DIR / "mtt_deneme_ozet.csv")
    print("\n=== 1) REGRESYON KONTROLÜ (4.5d vs 4.5c, ufuk <= 720 dk) ===")
    for _, r_new in df_d[df_d["scenario"] == "S1"].iterrows():
        rid = r_new["run_id"]
        r_old = df_45c[df_45c["run_id"] == rid].iloc[0]
        diffs = []
        for col_n, col_o in [
            ("mean_head_ros_mmin", "mean_head_ros_mmin"),
            ("core_20m_dk", "core_20m_dk"),
            ("core_30m_dk", "core_30m_dk"),
            ("core_60m_dk", "core_60m_dk"),
            ("rota_30m_min_dk", "rota_30m_min_dk"),
        ]:
            v_old = r_old[col_o]
            v_new = r_new[col_n]
            if pd.notna(v_old) and float(v_old) <= HORIZON_MIN:
                diffs.append(f"{col_n}: diff={abs(float(v_new) - float(v_old)):.6f}")
            elif pd.notna(v_old) and float(v_old) > HORIZON_MIN:
                diffs.append(f"{col_n}: 4.5c={v_old:.2f}>720 -> 4.5d=NaN ({r_new['core_durum_30m']})")
        print(f"  {rid} ({r_new['point_id']} {r_new['wind_source']}): " + " | ".join(diffs))

    # 2) Rota erişimi sınıflaması
    print("\n=== 2) ROTA ERİŞİMİ SINIFLAMASI (30 m, ufuk=720 dk) ===")
    print(
        df_d[[
            "run_id", "point_id", "wind_source", "fuel_set",
            "rota_ulasilan_sayisi", "rota_grid_disinda_sayisi",
            "rota_ufuk_ulasmadi_sayisi", "rota_yanmaz_erisilemez_sayisi", "rota_toplam_sayisi",
        ]].to_string(index=False)
    )

    rt_d = pd.read_csv(out_rt)
    ky_out = rt_d[(rt_d["point_id"] == "KY_S1_2") & (rt_d["durum_30m"] == "grid_disinda")].drop_duplicates(subset=["u", "v"])
    ky_out_top10 = ky_out.sort_values("length_m", ascending=False).head(10)
    print("\n=== 2 EK) KAYNAKLAR (BUCA) GRID DIŞINDA İLK 10 ROTA PARÇASI (UZUNLUĞA GÖRE) ===")
    print(ky_out_top10[["u", "v", "highway", "name", "ref", "length_m"]].to_string(index=False))

    # 3) S1 ve S5 sonuç özeti
    print("\n=== 3) S1 ve S5 SONUÇ TABLOSU ===")
    print(
        df_d[[
            "run_id", "point_id", "scenario", "wind_source", "fuel_set", "moisture_level",
            "duz_cekirdek_m", "duz_rota_m", "core_20m_dk", "core_30m_dk", "core_60m_dk", "core_durum_30m",
            "rota_30m_min_dk", "rota_min_id", "rota_min_sinif", "kenar_ilk_degme_dk", "kenar_ufuk_ulasmadi",
        ]].to_string(index=False)
    )

    # 4) 4 PNG (LTBJ_P95 / yuksek / kuru)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for pid in sel_pids:
        sub = df_d[(df_d["point_id"] == pid) & (df_d["wind_source"] == "LTBJ_P95") & (df_d["fuel_set"] == "yuksek") & (df_d["moisture_level"] == "kuru")]
        row = sub.iloc[0]
        ign_row = ign_df[ign_df["point_id"] == pid].iloc[0]
        out_png = FIG_DIR / f"mtt_deneme_izokron_{pid}_d.png"
        plot_isochrone_d(row, ctx_map[str(row["area"])], ign_row, HORIZON_MIN, out_png)
        print(f"  PNG kaydedildi: {out_png}")


if __name__ == "__main__":
    main()
