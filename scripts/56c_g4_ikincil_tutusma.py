"""GOREV 56 - G4: Ikincil tutusma (sicrama) senaryosu.
- G2'deki 100 noktanin rastgele 25'i (seed=42), k=3.0, ERA5_P95 ve LTBJ_P95 (Gunduz/dusuk/tipik/waf=1.0)
- Ana cikis noktasindan ruzgar altinda (Guney, 180 deg) 1.0 ve 2.5 km uzaklikta en yakin yanabilir hucre
- t_s in {30, 60, 120} dk ofsetli cok kaynakli MTT: min(t_1/k, t_2/k + t_s)
- t0 = 45 dk'da 4.8 modeli cikamayan nufus % ve tek-yangina gore artis farki.
Cikti: outputs/tables/karar_g4_ikincil_tutusma.csv
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TAB_DIR = ROOT / "outputs" / "tables"

_spec22 = importlib.util.spec_from_file_location("m22", ROOT / "scripts" / "22_mtt_kosu.py")
m22 = importlib.util.module_from_spec(_spec22)
assert _spec22.loader is not None
_spec22.loader.exec_module(m22)

_spec26 = importlib.util.spec_from_file_location("m26", ROOT / "scripts" / "26_waset_wrset_hane.py")
m26 = importlib.util.module_from_spec(_spec26)
assert _spec26.loader is not None
_spec26.loader.exec_module(m26)

_spec27 = importlib.util.spec_from_file_location("m27", ROOT / "scripts" / "27_dinamik_yeniden_yonlendirme.py")
m27 = importlib.util.module_from_spec(_spec27)
assert _spec27.loader is not None
_spec27.loader.exec_module(m27)

MAHS = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
K_VAL = 3.0
T0_MIN = 45.0


def eval_48_vmap(D, D_rev, sinks, mah_df, vmap_k: dict, t0: float, d_cache: dict, area: str) -> float:
    vbi = dict(vmap_k)
    for (u, v), vt in list(vmap_k.items()):
        if D.has_edge(v, u):
            vbi[(v, u)] = min(vbi.get((v, u), 1e18), vt)
    closed = frozenset(uv for uv, vt in vbi.items() if vt <= t0 and D.has_edge(uv[0], uv[1]))
    ckey = (area, closed)
    if ckey not in d_cache:
        if not closed:
            dists, paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
        else:
            Dr = D_rev.copy()
            for u, v in closed:
                if Dr.has_edge(v, u):
                    Dr.remove_edge(v, u)
            dists, paths = nx.multi_source_dijkstra(Dr, sinks, weight="travel_time_s")
        if len(d_cache) > 2000:
            d_cache.clear()
        d_cache[ckey] = (dists, paths)
    dists, paths = d_cache[ckey]

    tot_pop = float(mah_df["pop_area_bina"].sum())
    pop_fail = 0.0
    for sr in mah_df.itertuples(index=False):
        sn = int(sr.snap_node)
        if sn not in dists:
            pop_fail += float(sr.pop_area_bina)
        else:
            p = paths[sn]
            t_cum = t0
            cut = False
            for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                t_cum += float(D[a][b]["travel_time_s"]) / 60.0
                vt = vbi.get((a, b))
                if vt is not None and vt <= t_cum:
                    cut = True
                    break
            if cut:
                pop_fail += float(sr.pop_area_bina)
    return 100.0 * pop_fail / tot_pop


def main() -> None:
    t0_wall = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    pts_all = pd.read_csv(TAB_DIR / "karar_g2_noktalar.csv")

    area_cache = {}
    for area in ["bornova_yakakoy", "buca"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        hdf, _ = m26.build_area_household_routes(area)
        area_cache[area] = {"ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "hdf": hdf}

    rng = np.random.default_rng(42)
    d_cache = {}
    rows_out = []

    for mah in MAHS:
        sub_pts = pts_all[pts_all["mahalle"] == mah].reset_index(drop=True)
        idx25 = rng.choice(len(sub_pts), size=25, replace=False)
        pts25 = sub_pts.iloc[idx25].reset_index(drop=True)

        area = str(pts25["area"].iloc[0])
        ac = area_cache[area]
        ctx, D, D_rev, sinks = ac["ctx"], ac["D"], ac["D_rev"], ac["sinks"]
        tr, (rs, cs) = ctx["transform"], ctx["shape"]
        bmask = ctx["burn_by_set"]["dusuk"]
        rr_b, cc_b = np.where(bmask)
        xs_b = tr.c + (cc_b + 0.5) * tr.a
        ys_b = tr.f + (rr_b + 0.5) * tr.e

        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        egress_dusuk = [x for x in ctx["egress_pix"]["dusuk"] if x[6]]

        # Ana + 1.0 km + 2.5 km guney (ruzgar alti) yanabilir dugumler
        ign_1 = [int(r.row) * cs + int(r.col) for r in pts25.itertuples(index=False)]
        ign_sec = {}
        for dist_m in [1000.0, 2500.0]:
            lst = []
            for r in pts25.itertuples(index=False):
                tx, ty = float(r.x_5253), float(r.y_5253) - dist_m
                j = int(np.argmin(np.hypot(xs_b - tx, ys_b - ty)))
                lst.append(int(rr_b[j]) * cs + int(cc_b[j]))
            ign_sec[dist_m] = lst

        for wsrc in ["ERA5_P95", "LTBJ_P95"]:
            rcfg = mat_f[
                (mat_f["mahalle"] == mah)
                & (mat_f["period"] == "Gunduz")
                & (mat_f["wind_source"] == wsrc)
                & (mat_f["fuel_set"] == "dusuk")
                & (mat_f["moisture_level"] == "tipik")
            ].iloc[0].to_dict()
            rcfg["forest_waf"] = 1.00
            csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)

            t1_all = dijkstra(csgraph=csr_g, directed=True, indices=ign_1, min_only=False)
            t2_all = {d_m: dijkstra(csgraph=csr_g, directed=True, indices=ign_sec[d_m], min_only=False) for d_m in [1000.0, 2500.0]}

            # Tek yangin kenar varislari (k=3.0)
            vmaps_single = []
            ab_single = []
            for i in range(25):
                tk3 = t1_all[i].reshape((rs, cs)) / K_VAL
                vm = {}
                for u, v, _, _, _, _, _, bufs in egress_dusuk:
                    v30, _ = m22._min_arrival_horizon(tk3, bufs[30.0], 720.0)
                    if math.isfinite(v30):
                        ui, vi = int(u), int(v)
                        vm[(ui, vi)] = min(vm.get((ui, vi), 1e18), v30)
                vmaps_single.append(vm)
                ab_single.append(eval_48_vmap(D, D_rev, sinks, mah_df, vm, T0_MIN, d_cache, area))

            for dist_m in [1000.0, 2500.0]:
                # Ikincil yangin k=3.0 varis haritasi (ofsetsiz)
                vmaps_sec_0 = []
                for i in range(25):
                    tk3_s = t2_all[dist_m][i].reshape((rs, cs)) / K_VAL
                    vm_s = {}
                    for u, v, _, _, _, _, _, bufs in egress_dusuk:
                        v30, _ = m22._min_arrival_horizon(tk3_s, bufs[30.0], 720.0)
                        if math.isfinite(v30):
                            ui, vi = int(u), int(v)
                            vm_s[(ui, vi)] = min(vm_s.get((ui, vi), 1e18), v30)
                    vmaps_sec_0.append(vm_s)

                for ts_min in [30.0, 60.0, 120.0]:
                    ab_comb = []
                    for i in range(25):
                        vm_c = dict(vmaps_single[i])
                        for uv, vt in vmaps_sec_0[i].items():
                            vt_off = vt + ts_min
                            if vt_off <= 720.0:
                                vm_c[uv] = min(vm_c.get(uv, 1e18), vt_off)
                        ab_comb.append(eval_48_vmap(D, D_rev, sinks, mah_df, vm_c, T0_MIN, d_cache, area))

                    diffs = np.array(ab_comb) - np.array(ab_single)
                    rows_out.append({
                        "mahalle": mah,
                        "ruzgar": wsrc,
                        "sicrama_mesafe_m": int(dist_m),
                        "t_s_dk": int(ts_min),
                        "n_nokta": 25,
                        "tek_medyan_pct": float(np.median(ab_single)),
                        "tek_p90_pct": float(np.percentile(ab_single, 90)),
                        "cift_medyan_pct": float(np.median(ab_comb)),
                        "cift_p90_pct": float(np.percentile(ab_comb, 90)),
                        "artis_medyan_pp": float(np.median(diffs)),
                        "artis_p90_pp": float(np.percentile(diffs, 90)),
                        "artis_maks_pp": float(np.max(diffs)),
                    })

    df_out = pd.DataFrame(rows_out)
    df_out.to_csv(TAB_DIR / "karar_g4_ikincil_tutusma.csv", index=False)
    print(f"\n=== G4 IKINCIL TUTUSMA (sure={time.perf_counter()-t0_wall:.1f}s) ===")
    print(df_out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
