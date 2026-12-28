"""GOREV 56 - G1: k x t0 esdegerligi sinamasi.
Mevcut mtt_kosu_matrisi_f.csv (384 kosu, waf=1.00) icin:
(k, t0) = (1.5, 45.0), (3.0, 22.5), (4.5, 15.0) [hepsinde k*t0 = 67.5]
A_init (t0'da baslangic kenari kapanmis hane/arac) ve 4.8 cikamayan nufus % karsilastirmasi.
"""

from __future__ import annotations

import importlib.util
import math
import sys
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

_spec44 = importlib.util.spec_from_file_location("m44", ROOT / "scripts" / "44_sumo_olcekleme_s5e.py")
m44 = importlib.util.module_from_spec(_spec44)
assert _spec44.loader is not None
_spec44.loader.exec_module(m44)


def main() -> None:
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")

    area_cache = {}
    for area in ["bornova_yakakoy", "buca"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        hdf, _ = m26.build_area_household_routes(area)
        area_cache[area] = {"ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "hdf": hdf}

    csr_cache = {}
    base_vmap: dict[str, dict[tuple[int, int], float]] = {}
    for row in mat_f.itertuples(index=False):
        area = str(row.area)
        ac = area_cache[area]
        ck = (area, row.mahalle, row.period, row.wind_source, row.fuel_set, row.moisture_level)
        if ck not in csr_cache:
            rcfg = row._asdict()
            rcfg["forest_waf"] = 1.00
            csr_cache[ck], _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rcfg)
        rs, cs = ac["ctx"]["shape"]
        ir = ign_f.loc[row.point_id]
        t_k1 = dijkstra(csgraph=csr_cache[ck], directed=True, indices=[int(ir["row"]) * cs + int(ir["col"])], min_only=True).reshape((rs, cs))
        vmap_1: dict[tuple[int, int], float] = {}
        for u, v, _, _, _, _, ig, bufs in ac["ctx"]["egress_pix"][row.fuel_set]:
            if not ig:
                continue
            v30, _ = m22._min_arrival_horizon(t_k1, bufs[30.0], 720.0 * 4.5)
            if math.isfinite(v30):
                ui, vi = int(u), int(v)
                vmap_1[(ui, vi)] = min(vmap_1.get((ui, vi), 1e18), v30)
        base_vmap[str(row.run_id)] = vmap_1

    pairs = [(1.5, 45.0), (3.0, 22.5), (4.5, 15.0)]
    rows_out = []
    d_cache = {}

    for mah in ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]:
        sub = mat_f[mat_f["mahalle"] == mah]
        area = str(sub["area"].iloc[0])
        ac = area_cache[area]
        D, D_rev, sinks = ac["D"], ac["D_rev"], ac["sinks"]
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        tot_pop = float(mah_df["pop_area_bina"].sum())
        tot_hane = len(mah_df)

        for row in sub.itertuples(index=False):
            rid = str(row.run_id)
            vm1 = base_vmap[rid]
            rec = {"mahalle": mah, "run_id": rid, "tot_hane": tot_hane, "tot_pop": tot_pop}
            for k_val, t0 in pairs:
                vmap_k = {uv: vt / k_val for uv, vt in vm1.items() if (vt / k_val) <= 720.0}
                # Bi-directional closure map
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
                    d_cache[ckey] = (dists, paths)
                dists, paths = d_cache[ckey]

                # A_init: t0'da yolu kapali/kopuk haneler; B_48: yolda yakalananlar
                a_init_hane = 0
                b_48_hane = 0
                a_init_pop = 0.0
                b_48_pop = 0.0
                for sr in mah_df.itertuples(index=False):
                    sn = int(sr.snap_node)
                    pop_b = float(sr.pop_area_bina)
                    if sn not in dists:
                        a_init_hane += 1
                        a_init_pop += pop_b
                    else:
                        p = paths[sn]
                        if len(p) > 1:
                            first_e = (p[-1], p[-2])
                            if vbi.get(first_e, 1e18) <= t0:
                                a_init_hane += 1
                                a_init_pop += pop_b
                                continue
                        t_cum = t0
                        cut = False
                        for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                            t_cum += float(D[a][b]["travel_time_s"]) / 60.0
                            vt = vbi.get((a, b))
                            if vt is not None and vt <= t_cum:
                                cut = True
                                break
                        if cut:
                            b_48_hane += 1
                            b_48_pop += pop_b
                tag = f"k{str(k_val).replace('.','')}"
                rec[f"A_init_hane_{tag}"] = a_init_hane
                rec[f"B48_hane_{tag}"] = b_48_hane
                rec[f"AB_pop_pct_{tag}"] = 100.0 * (a_init_pop + b_48_pop) / tot_pop
            rows_out.append(rec)

    df = pd.DataFrame(rows_out)
    df.to_csv(TAB_DIR / "karar_g1_kt0_esdegerlik.csv", index=False)

    print("=== G1: k x t0 = 67.5 ESDEGERLIK SINAMASI (384 KOSU) ===")
    for mah, grp in df.groupby("mahalle", sort=False):
        da_30 = (grp["A_init_hane_k30"] - grp["A_init_hane_k15"]).abs().max()
        da_45 = (grp["A_init_hane_k45"] - grp["A_init_hane_k15"]).abs().max()
        dab_30 = (grp["AB_pop_pct_k30"] - grp["AB_pop_pct_k15"]).abs().max()
        dab_45 = (grp["AB_pop_pct_k45"] - grp["AB_pop_pct_k15"]).abs().max()
        db_30 = (grp["B48_hane_k30"] - grp["B48_hane_k15"]).abs().max()
        db_45 = (grp["B48_hane_k45"] - grp["B48_hane_k15"]).abs().max()
        print(f"  {mah} (n={len(grp)}): maks |dA_init| (k3.0={da_30}, k4.5={da_45}) | "
              f"maks |dB48_hane| (k3.0={db_30}, k4.5={db_45}) | "
              f"maks |dAB_pop%| (k3.0={dab_30:.3f}%, k4.5={dab_45:.3f}%)")


if __name__ == "__main__":
    main()
