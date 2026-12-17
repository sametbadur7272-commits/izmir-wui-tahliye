"""GOREV 55 (3. kisim) - E5:
Saatlik ruzgar (1 saatlik adim) ile tum cikis noktalarinda kosular:
- Buca: EFFIS_Kuzey_1km (n=8) ve Olduruk_OSM_1km (n=25), T=24s, (1.0, 1.5) ve (2.0, 3.0)
- Menderes E1a (272681, n=9): 1 saatlik adim (T_FIRMS=38s), (1.0, 1.5) ve (3.0, 0.25)
Cikti: outputs/tables/dogrulama_saatlik_ruzgar_tum.csv
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import geometry_mask
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_GEO = ROOT / "data" / "processed" / "dogrulama_2025"
OUT_TBL = ROOT / "outputs" / "tables"

_spec32 = importlib.util.spec_from_file_location("m32", ROOT / "scripts" / "32_yakakoy_tani_ve_carpan_k.py")
m32 = importlib.util.module_from_spec(_spec32)
assert _spec32.loader is not None
_spec32.loader.exec_module(m32)

_spec34 = importlib.util.spec_from_file_location("m34", ROOT / "scripts" / "34_yakakoy_sekil_ve_47_stres.py")
m34 = importlib.util.module_from_spec(_spec34)
assert _spec34.loader is not None
_spec34.loader.exec_module(m34)

_spec55e = importlib.util.spec_from_file_location("m55e", ROOT / "scripts" / "55e_baslangic_ve_kiyas.py")
m55e = importlib.util.module_from_spec(_spec55e)
assert _spec55e.loader is not None
_spec55e.loader.exec_module(m55e)


def hourly_wind_phases(csv_path: Path, t_start: str, n_hours: int) -> list[tuple[float, float, float]]:
    df = pd.read_csv(csv_path)
    df["dt"] = pd.to_datetime(df["time"])
    w = df[df["dt"] >= pd.Timestamp(t_start)].head(n_hours).reset_index(drop=True)
    return [(60.0, float(r["wind_speed_10m"]), float(r["wind_direction_10m"])) for _, r in w.iterrows()]


def run_hourly_batch(
    olay_tag: str,
    ctx: dict,
    obs_mask: np.ndarray,
    pts_df: pd.DataFrame,
    phases: list[tuple[float, float, float]],
    waf: float,
    k: float,
    mr: pd.Series,
) -> list[dict]:
    t0 = time.perf_counter()
    tr, (rows, cols) = ctx["transform"], ctx["shape"]
    n_nodes = rows * cols
    ocx, ocy, oang, _ = m32._shape_metrics(obs_mask, tr)
    ign_nodes = [int(r.row) * cols + int(r.col) for r in pts_df.itertuples(index=False)]
    n_pts = len(ign_nodes)

    t_cums = np.full((n_pts, n_nodes), np.inf, dtype=np.float64)
    for idx_i, ign in enumerate(ign_nodes):
        t_cums[idx_i, ign] = 0.0

    t_elapsed = 0.0
    for dt_min, u10, wdir in phases:
        csr_scaled = m34.build_custom_graph(ctx, "dusuk", mr, u10, wdir, waf, use_slope=True) / float(k)
        coo = csr_scaled.tocoo()
        base_r = coo.row.astype(np.int32)
        base_c = coo.col.astype(np.int32)
        base_d = coo.data
        t_end = t_elapsed + dt_min

        for idx_i in range(n_pts):
            tc = t_cums[idx_i]
            frontier = np.where(np.isfinite(tc) & (tc <= t_elapsed + 1e-9))[0]
            if len(frontier) == 0:
                continue
            sup_src = np.full(len(frontier), n_nodes, dtype=np.int32)
            sup_dst = frontier.astype(np.int32)
            sup_w = tc[frontier]
            aug = csr_matrix(
                (np.concatenate([base_d, sup_w]), (np.concatenate([base_r, sup_src]), np.concatenate([base_c, sup_dst]))),
                shape=(n_nodes + 1, n_nodes + 1),
            )
            t_new = dijkstra(csgraph=aug, directed=True, indices=[n_nodes], min_only=True)[:n_nodes]
            upd = np.isfinite(t_new) & (t_new <= t_end) & (t_new < tc)
            tc[upd] = t_new[upd]
        t_elapsed = t_end

    T_min = t_elapsed
    out = []
    for idx_i, (_, pr) in enumerate(pts_df.iterrows()):
        ts = t_cums[idx_i].reshape((rows, cols))
        mod_m = np.isfinite(ts) & (ts <= T_min)
        met = m55e.compute_metrics(mod_m, obs_mask, tr, ocx, ocy, oang)
        out.append({
            "olay": olay_tag,
            "T_saat": int(round(T_min / 60.0)),
            "waf": waf,
            "k": k,
            "ign_id": pr["id"],
            **met,
        })
    print(f"  {olay_tag} (waf={waf}, k={k}, n={n_pts}, {len(phases)}h): Dice={np.median([x['dice'] for x in out]):.3f} [{np.min([x['dice'] for x in out]):.3f}-{np.max([x['dice'] for x in out]):.3f}], area={np.median([x['area_ratio'] for x in out]):.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return out


def main() -> None:
    v3 = pd.read_csv(OUT_TBL / "mtt_kosu_matrisi_v3.csv")
    mr = v3[(v3["mahalle"] == "Zafer") & (v3["period"] == "Gunduz") & (v3["moisture_level"] == "tipik")].iloc[0]

    # Buca
    ctx_buca = m55e.load_ctx("buca2025")
    tr_b, (rb, cb) = ctx_buca["transform"], ctx_buca["shape"]
    eff_b = gpd.read_file(OUT_GEO / "effis_buca2025.gpkg").to_crs("EPSG:5253")
    obs_b = ~geometry_mask([eff_b.geometry.union_all()], out_shape=(rb, cb), transform=tr_b, invert=False, all_touched=True)
    duy = pd.read_csv(OUT_TBL / "dogrulama_buca_cikis_duyarlilik.csv")
    pts_b_kuzey = duy[duy["grup"] == "EFFIS_Kuzey_1km"].copy()
    pts_b_kuzey["col"] = np.floor((pts_b_kuzey["x_5253"] - tr_b.c) / tr_b.a).astype(int)
    pts_b_kuzey["row"] = np.floor((pts_b_kuzey["y_5253"] - tr_b.f) / tr_b.e).astype(int)
    pts_b_old = pd.read_csv(OUT_TBL / "dogrulama_cikis_noktalari_buca2025_olduruk.csv")
    ph_b = hourly_wind_phases(OUT_TBL / "hava_buca2025.csv", "2025-07-03 16:00", 24)

    # Menderes E1a
    ctx_mend = m55e.load_ctx("menderes2025")
    tr_m, (rm, cm) = ctx_mend["transform"], ctx_mend["shape"]
    eff_m = gpd.read_file(OUT_GEO / "effis_menderes_seferihisar2025.gpkg").to_crs("EPSG:5253")
    obs_m = ~geometry_mask([eff_m[eff_m["id"] == "272681"].geometry.iloc[0]], out_shape=(rm, cm), transform=tr_m, invert=False, all_touched=True)
    pts_m = pd.read_csv(OUT_TBL / "dogrulama_cikis_noktalari_menderes2025.csv")
    ph_m = hourly_wind_phases(OUT_TBL / "hava_menderes2025.csv", "2025-06-29 13:00", 38)

    rows = []
    print("=== E5 SAATLIK RUZGAR KOSULARI ===", flush=True)
    for waf, k in [(1.0, 1.5), (2.0, 3.0)]:
        rows.extend(run_hourly_batch("Buca_Kuzey_1km", ctx_buca, obs_b, pts_b_kuzey, ph_b, waf, k, mr))
        rows.extend(run_hourly_batch("Buca_Olduruk_OSM", ctx_buca, obs_b, pts_b_old, ph_b, waf, k, mr))
    for waf, k in [(1.0, 1.5), (3.0, 0.25)]:
        rows.extend(run_hourly_batch("Menderes_272681", ctx_mend, obs_m, pts_m, ph_m, waf, k, mr))

    pd.DataFrame(rows).to_csv(OUT_TBL / "dogrulama_saatlik_ruzgar_tum.csv", index=False)
    print("Saved dogrulama_saatlik_ruzgar_tum.csv", flush=True)


if __name__ == "__main__":
    main()
