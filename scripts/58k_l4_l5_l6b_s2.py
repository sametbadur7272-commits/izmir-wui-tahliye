"""GOREV 58 (4. kisim devam) - L4, L5, L6b (_s2, step-length = 1.0):
- L5: 56k_s2 (yanginsiz K0 referans, 10 tohum, 40 kosu) + dayanikli darbogazlar (K0 & K1 & K2 ilk 10).
- L4: 56i/56o_s2 (4 mah x 5 rastgele tabakali tutusma x 3 t0 x (K0x10 + K1x5 + K2x5) = 1200 kosu, i_hemen).
  t0: Yakakoy 30/35/40, Kaynaklar 20/25/30, Yildizlar 25/30/35, Zafer 80/85/90.
  SUMO - 4.8 farki yalnizca AB > 0 kosularinda (n, min, medyan, P90, maks).
- L6b: Bilgi etkisi - L4'un K0 kosularini ii_200m kuralıyla 5 tohumla (42..46) yinele (300 kosu).
  i_hemen ile cikamayan arac ve t95 farkini ver.
Hucre bazli CSV + kaldigi yerden devam + 6 isci.
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "outputs" / "tables"
CELL_DIR = TAB_DIR / "g58_s2_l4_cells"
CELL_DIR.mkdir(parents=True, exist_ok=True)

_spec58j = importlib.util.spec_from_file_location("m58j", ROOT / "scripts" / "58j_l3_s2.py")
m58j = importlib.util.module_from_spec(_spec58j)
assert _spec58j.loader is not None
_spec58j.loader.exec_module(m58j)

_spec44 = importlib.util.spec_from_file_location("m44", ROOT / "scripts" / "44_sumo_olcekleme_s5e.py")
m44 = importlib.util.module_from_spec(_spec44)
assert _spec44.loader is not None
_spec44.loader.exec_module(m44)

MAHS = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
K_VAL = 3.0
T0_MAP = {
    "Yakaköy": [30.0, 35.0, 40.0],
    "Kaynaklar": [20.0, 25.0, 30.0],
    "Yıldızlar": [25.0, 30.0, 35.0],
    "Zafer": [80.0, 85.0, 90.0],
}


def run_worker_top(task: dict) -> dict:
    return m58j.run_s2_worker(task)


def init_worker_top(areas: list[str]) -> None:
    m58j._init_worker(areas)


def main() -> None:
    t0_w = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    pts_500 = pd.read_csv(TAB_DIR / "karar_j3_noktalar_500.csv")
    s5e_ids = set(pts_500[pts_500["kaynak"] == "mevcut_S5E_f"]["ign_id"].astype(str))
    v2_cells = TAB_DIR / "karar_v2_cells"

    area_cache = {}
    for area in ["bornova_yakakoy", "buca"]:
        ctx = m58j.m22.prepare_area_context(area)
        gm = m58j.build_base_graph_maps(area)
        hdf, _ = m58j.m26.build_area_household_routes(area)
        edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area}.gpkg", layer="edges").to_crs(5253)
        area_cache[area] = {"ctx": ctx, "gm": gm, "hdf": hdf, "edges_gdf": edges_gdf}

    # L5: Yanginsiz K0 referans (40 kosu)
    nf_csv = CELL_DIR / "l5_nofire_s2.csv"
    nf_tasks = []
    for mah in MAHS:
        area = "bornova_yakakoy" if mah == "Yakaköy" else "buca"
        ac = area_cache[area]
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in ac["hdf"][ac["hdf"]["mahalle"] == mah].itertuples(index=False)]
        sn_opt, sn_A = m58j.prep_options(ac["gm"], mah_rows, {}, {}, 0.0)
        for seed in range(42, 52):
            nf_tasks.append({
                "stage": "L5_nofire_s2", "k": K_VAL, "area": area, "mahalle": mah,
                "temsilci_tip": "NOFIRE", "run_id": "NOFIRE", "kural": "K0",
                "info_mode": "i_hemen", "t0_min": 0.0, "seed": seed,
                "port": 44000 + (len(nf_tasks) % 500), "tag": f"l5nf_{mah[:2]}_s{seed}",
                "out_dir": str(CELL_DIR), "mah_rows": mah_rows,
                "sn_options": sn_opt, "sn_is_A": sn_A, "eid_to_close_s": {},
                "ff48_ab_nufus_pct": 0.0, "track_edges": True,
            })

    if nf_csv.exists():
        import ast
        df_nf = pd.read_csv(nf_csv)
        nf_res = df_nf.to_dict(orient="records")
        for r in nf_res:
            if isinstance(r.get("top10_edges"), str):
                r["top10_edges"] = ast.literal_eval(r["top10_edges"])
        print(f"[{datetime.now().strftime('%H:%M:%S')}] SKIP L5 nofire: zaten tam ({len(nf_res)})", flush=True)
    else:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] START L5 nofire: {len(nf_tasks)} kosu...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=6, initializer=init_worker_top, initargs=(["bornova_yakakoy", "buca"],)) as ex:
            nf_res = list(ex.map(run_worker_top, nf_tasks))
        pd.DataFrame(nf_res).to_csv(nf_csv, index=False)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] DONE L5 nofire: gecersiz={sum(1 for r in nf_res if r['durum']=='gecersiz')}", flush=True)

    # Prepare L4 & L6b tasks
    l4_by_mah: dict[str, list[dict]] = {m: [] for m in MAHS}
    l6b_by_mah: dict[str, list[dict]] = {m: [] for m in MAHS}
    port_i = 45000

    for mah in MAHS:
        area = "bornova_yakakoy" if mah == "Yakaköy" else "buca"
        ac = area_cache[area]
        ctx = ac["ctx"]
        rs, cs = ctx["shape"]
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]
        egress_dusuk = [x for x in ctx["egress_pix"]["dusuk"] if x[6]]

        c_df = pd.read_csv(v2_cells / f"cell_j3_500_{mah}_LTBJ_P95.csv")
        s_rnd = c_df[(c_df["k"] == K_VAL) & (~c_df["ign_id"].astype(str).isin(s5e_ids)) & (c_df["AB_90"] > 0.0)].sort_values("AB_90").reset_index(drop=True)
        q_idx = sorted(set(int(round(q * (len(s_rnd) - 1))) for q in [0.1, 0.3, 0.5, 0.7, 0.9]))
        picked_ids = s_rnd.iloc[q_idx]["ign_id"].astype(str).tolist()

        rcfg = mat_f[
            (mat_f["mahalle"] == mah) & (mat_f["period"] == "Gunduz")
            & (mat_f["wind_source"] == "LTBJ_P95") & (mat_f["fuel_set"] == "dusuk")
            & (mat_f["moisture_level"] == "tipik")
        ].iloc[0].to_dict()
        rcfg["forest_waf"] = 1.00
        csr_g, _, _, _, _ = m58j.m22.build_spread_and_csr_graph(ctx, rcfg)

        for ign_id in picked_ids:
            pr = pts_500[(pts_500["mahalle"] == mah) & (pts_500["ign_id"] == ign_id)].iloc[0]
            ign = int(pr["row"]) * cs + int(pr["col"])
            tk3 = dijkstra(csgraph=csr_g, directed=True, indices=[ign], min_only=True).reshape((rs, cs)) / K_VAL
            vm = {}
            for u, v, _, _, _, _, _, bufs in egress_dusuk:
                rr_e, cc_e = bufs[30.0]
                if len(rr_e) == 0:
                    continue
                vmin = float(np.min(tk3[rr_e, cc_e]))
                if math.isfinite(vmin) and vmin <= 720.0:
                    vm[(int(u), int(v))] = min(vm.get((int(u), int(v)), 1e18), vmin)
            vbi = dict(vm)
            for (u, v), vt in list(vm.items()):
                if ac["gm"]["D"].has_edge(v, u):
                    vbi[(v, u)] = min(vbi.get((v, u), 1e18), vt)
            e2c = {}
            for (u, v), vt in vm.items():
                for a, b in [(u, v), (v, u)]:
                    for eid in ac["gm"]["uv_to_eids"].get((a, b), []):
                        e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

            for t0_v in T0_MAP[mah]:
                p48_v, _ = m44.eval_48_run(ac["gm"]["D"], ac["gm"]["D_rev"], ac["gm"]["sinks"], mah_df, vm, t0_v)
                sn_opt, sn_A = m58j.prep_options(ac["gm"], mah_rows, vbi, e2c, t0_v)
                for kural, seeds in [("K0", range(42, 52)), ("K1", range(42, 47)), ("K2", range(42, 47))]:
                    for seed in seeds:
                        port_i += 1
                        l4_by_mah[mah].append({
                            "stage": "L4_s2", "k": K_VAL, "area": area, "mahalle": mah,
                            "temsilci_tip": ign_id, "run_id": ign_id, "kural": kural,
                            "info_mode": "i_hemen", "t0_min": t0_v, "seed": seed,
                            "port": 45000 + (port_i % 900), "tag": f"l4_{mah[:2]}_{ign_id}_{kural}_t{int(t0_v)}_s{seed}",
                            "out_dir": str(CELL_DIR), "mah_rows": mah_rows,
                            "sn_options": sn_opt, "sn_is_A": sn_A, "eid_to_close_s": e2c,
                            "ff48_ab_nufus_pct": p48_v, "track_edges": True,
                        })
                # L6b: ii_200m for K0 x 5 seeds (42..46)
                for seed in range(42, 47):
                    port_i += 1
                    l6b_by_mah[mah].append({
                        "stage": "L6b_ii200m_s2", "k": K_VAL, "area": area, "mahalle": mah,
                        "temsilci_tip": ign_id, "run_id": ign_id, "kural": "K0",
                        "info_mode": "ii_200m", "t0_min": t0_v, "seed": seed,
                        "port": 46000 + (port_i % 900), "tag": f"l6b_{mah[:2]}_{ign_id}_t{int(t0_v)}_s{seed}",
                        "out_dir": str(CELL_DIR), "mah_rows": mah_rows,
                        "sn_options": sn_opt, "sn_is_A": sn_A, "eid_to_close_s": e2c,
                        "ff48_ab_nufus_pct": p48_v, "track_edges": False,
                    })

    # Run L4 per neighborhood (with resume)
    import ast
    all_l4_res = []
    for mah in MAHS:
        m_csv = CELL_DIR / f"l4_{mah}_s2.csv"
        sub_tasks = l4_by_mah[mah]
        if m_csv.exists():
            df_m = pd.read_csv(m_csv)
            if len(df_m) == len(sub_tasks):
                m_res = df_m.to_dict(orient="records")
                for r in m_res:
                    if isinstance(r.get("top10_edges"), str):
                        r["top10_edges"] = ast.literal_eval(r["top10_edges"])
                all_l4_res.extend(m_res)
                print(f"[{datetime.now().strftime('%H:%M:%S')}] SKIP L4 {mah}: zaten tam ({len(m_res)})", flush=True)
                continue
        tm0 = time.perf_counter()
        print(f"[{datetime.now().strftime('%H:%M:%S')}] START L4 {mah}: {len(sub_tasks)} kosu (6 isci)...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=6, initializer=init_worker_top, initargs=(["bornova_yakakoy", "buca"],)) as ex:
            m_res = list(ex.map(run_worker_top, sub_tasks))
        pd.DataFrame(m_res).to_csv(m_csv, index=False)
        all_l4_res.extend(m_res)
        nb = sum(1 for r in m_res if r["durum"] == "gecersiz")
        print(f"[{datetime.now().strftime('%H:%M:%S')}] DONE L4 {mah}: {len(m_res)} kosu, gecersiz={nb}, {time.perf_counter()-tm0:.1f}s", flush=True)

    df_s = pd.DataFrame([{k: v for k, v in r.items() if k != "top10_edges"} for r in all_l4_res])
    df_s["fark_sumo_eksi_48_pp"] = df_s["AB_nufus_pct"] - df_s["ff48_ab_nufus_pct"]
    df_s.to_csv(TAB_DIR / "karar_h4_sumo_fark_tohumlar_s2.csv", index=False)

    # H4 summary (K0, AB > 0)
    oz_rows = []
    for mah in MAHS:
        sub = df_s[(df_s["mahalle"] == mah) & (df_s["kural"] == "K0") & ((df_s["AB_nufus_pct"] > 0) | (df_s["ff48_ab_nufus_pct"] > 0))]
        d = sub["fark_sumo_eksi_48_pp"]
        oz_rows.append({
            "mahalle": mah, "n_ab_gt0": len(sub),
            "fark_min_pp": float(d.min()) if len(d) else np.nan,
            "fark_medyan_pp": float(d.median()) if len(d) else np.nan,
            "fark_p90_pp": float(np.percentile(d, 90)) if len(d) else np.nan,
            "fark_maks_pp": float(d.max()) if len(d) else np.nan,
            "fark_mutlak_p90_pp": float(np.percentile(d.abs(), 90)) if len(d) else np.nan,
        })
    pd.DataFrame(oz_rows).to_csv(TAB_DIR / "karar_h4_sumo_fark_ozet_s2.csv", index=False)

    # L5: nofire overlap & robust bottlenecks
    def get_top10(res_list):
        freq, qvm_d, mq_d = {}, {}, {}
        for r in res_list:
            for e, mq, qvm in r["top10_edges"]:
                freq[e] = freq.get(e, 0) + 1
                qvm_d.setdefault(e, []).append(qvm)
                mq_d.setdefault(e, []).append(mq)
        t10 = sorted(freq.items(), key=lambda x: (x[1], float(np.median(qvm_d[x[0]]))), reverse=True)[:10]
        return t10, qvm_d, mq_d

    ov_rows, rob_rows, k0_top_rows = [], [], []
    tr_to_4326 = Transformer.from_crs("EPSG:5253", "EPSG:4326", always_xy=True)
    for mah in MAHS:
        area = "bornova_yakakoy" if mah == "Yakaköy" else "buca"
        ac = area_cache[area]
        egdf = ac["edges_gdf"]
        nf_t10, _, _ = get_top10([r for r in nf_res if r["mahalle"] == mah])
        k0_t10, k0_q, k0_m = get_top10([r for r in all_l4_res if r["mahalle"] == mah and r["kural"] == "K0"])
        k1_t10, _, _ = get_top10([r for r in all_l4_res if r["mahalle"] == mah and r["kural"] == "K1"])
        k2_t10, _, _ = get_top10([r for r in all_l4_res if r["mahalle"] == mah and r["kural"] == "K2"])
        nf_set, k0_set, k1_set, k2_set = set(e for e, _ in nf_t10), set(e for e, _ in k0_t10), set(e for e, _ in k1_t10), set(e for e, _ in k2_t10)
        ov_rows.append({"mahalle": mah, "ortusen_k0_nofire": len(k0_set & nf_set), "toplam": 10, "ortusme_pct": 10.0 * len(k0_set & nf_set)})
        for rank_i, (e, freq_n) in enumerate(k0_t10, start=1):
            k0_top_rows.append({
                "mahalle": mah, "sira": rank_i, "eid": e, "ilk10_frekans": freq_n,
                "maks_kuyruk_arac_medyan": float(np.median(k0_m[e])),
                "kuyruk_arac_dk_medyan": float(np.median(k0_q[e])),
                "dayanikli_k0_k1_k2": e in (k0_set & k1_set & k2_set),
                "yanginsiz_ilk10_da": e in nf_set,
            })
        for e in sorted(k0_set & k1_set & k2_set):
            name_s, len_m, lon, lat = "isimsiz", np.nan, np.nan, np.nan
            if e in ac["gm"]["eid_to_uv"]:
                u, v = ac["gm"]["eid_to_uv"][e]
                eg = egdf[((egdf["u"] == u) & (egdf["v"] == v)) | ((egdf["u"] == v) & (egdf["v"] == u))]
                if len(eg):
                    r0 = eg.iloc[0]
                    name_s = str(r0["name"]) if pd.notna(r0.get("name")) else "isimsiz"
                    len_m = float(r0.geometry.length)
                    c = r0.geometry.centroid
                    lon, lat = tr_to_4326.transform(float(c.x), float(c.y))
            rob_rows.append({
                "mahalle": mah, "eid": e, "yol_adi": name_s, "uzunluk_m": round(len_m, 1) if pd.notna(len_m) else np.nan,
                "maks_kuyruk_arac_medyan": float(np.median(k0_m[e])),
                "kuyruk_arac_dk_medyan": float(np.median(k0_q[e])),
                "lon": round(lon, 5) if pd.notna(lon) else np.nan, "lat": round(lat, 5) if pd.notna(lat) else np.nan,
            })
    pd.DataFrame(k0_top_rows).to_csv(TAB_DIR / "karar_darbogaz_kenarlar_s2.csv", index=False)
    pd.DataFrame(ov_rows).to_csv(TAB_DIR / "karar_j6_nofire_ortusme_s2.csv", index=False)
    pd.DataFrame(rob_rows).to_csv(TAB_DIR / "karar_j7_dayanikli_darbogazlar_s2.csv", index=False)

    # L6b: ii_200m info effect (300 kosu)
    all_l6b = []
    for mah in MAHS:
        m_csv = CELL_DIR / f"l6b_{mah}_s2.csv"
        sub_tasks = l6b_by_mah[mah]
        if m_csv.exists():
            df_m = pd.read_csv(m_csv)
            if len(df_m) == len(sub_tasks):
                all_l6b.extend(df_m.to_dict(orient="records"))
                print(f"[{datetime.now().strftime('%H:%M:%S')}] SKIP L6b {mah}: zaten tam ({len(df_m)})", flush=True)
                continue
        tm0 = time.perf_counter()
        print(f"[{datetime.now().strftime('%H:%M:%S')}] START L6b {mah}: {len(sub_tasks)} kosu (6 isci)...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=6, initializer=init_worker_top, initargs=(["bornova_yakakoy", "buca"],)) as ex:
            m_res = list(ex.map(run_worker_top, sub_tasks))
        pd.DataFrame(m_res).to_csv(m_csv, index=False)
        all_l6b.extend(m_res)
        nb = sum(1 for r in m_res if r["durum"] == "gecersiz")
        print(f"[{datetime.now().strftime('%H:%M:%S')}] DONE L6b {mah}: {len(m_res)} kosu, gecersiz={nb}, {time.perf_counter()-tm0:.1f}s", flush=True)

    df_l6b = pd.DataFrame(all_l6b)
    df_l6b.to_csv(CELL_DIR / "l6b_tohumlar_s2.csv", index=False)
    df_i = df_s[(df_s["kural"] == "K0") & (df_s["seed"].isin(range(42, 47)))].copy()
    m_info = df_i.merge(df_l6b, on=["mahalle", "run_id", "t0_min", "seed"], suffixes=("_hemen", "_200m"))
    m_info["d_cikamayan_arac"] = m_info["cikamayan_200m"] - m_info["cikamayan_hemen"]
    m_info["d_t95_dk"] = m_info["t95_cikis_dk_200m"] - m_info["t95_cikis_dk_hemen"]
    m_info["d_B"] = m_info["B_200m"] - m_info["B_hemen"]
    m_info["d_mahsur"] = m_info["mahsur_200m"] - m_info["mahsur_hemen"]
    l6b_oz = m_info.groupby("mahalle", sort=False).agg(
        n_kosu=("d_cikamayan_arac", "count"),
        d_cikamayan_med=("d_cikamayan_arac", "median"),
        d_cikamayan_p90=("d_cikamayan_arac", lambda s: float(np.percentile(s, 90))),
        d_cikamayan_maks=("d_cikamayan_arac", "max"),
        d_t95_med=("d_t95_dk", "median"),
        d_t95_p90=("d_t95_dk", lambda s: float(np.percentile(s, 90))),
        d_t95_maks=("d_t95_dk", "max"),
        degisen_hemen_med=("cikis_degistiren_arac_hemen", "median"),
        degisen_200m_med=("cikis_degistiren_arac_200m", "median"),
        gecersiz_200m=("durum_200m", lambda s: int((s == "gecersiz").sum())),
    ).reset_index()
    l6b_oz.to_csv(TAB_DIR / "karar_l6b_bilgi_etkisi_s2.csv", index=False)
    print(f"\n=== L4/L5/L6b _s2 TAMAMLANDI ({time.perf_counter()-t0_w:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
