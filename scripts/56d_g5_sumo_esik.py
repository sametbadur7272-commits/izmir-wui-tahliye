"""GOREV 56 - G5: SUMO ile ornek dogrulama (G3 esikleri etrafinda 3 t0, k=3.0, LTBJ_P95, 10 tohum, K0).
Her mahalle icin LTBJ_P95, k=3.0, t0_esik aninda 4.8 P90'a en yakin cikis noktasi secilir,
t0 in {esik_alti, esik, esik_ustu} icin 4.8 sonucu ve 10 tohumluk SUMO tek tanim tablosu uretilir.
Cikti: outputs/tables/karar_g5_sumo_dogrulama.csv
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
SUMO_DIR = PROC_DIR / "sumo"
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

_spec55n = importlib.util.spec_from_file_location("m55n", ROOT / "scripts" / "55n_f5_k_duyarlilik.py")
m55n = importlib.util.module_from_spec(_spec55n)
assert _spec55n.loader is not None
_spec55n.loader.exec_module(m55n)

K_VAL = 3.0


def run_one_g5(task: dict) -> dict:
    return m55n.worker_f5(task)


def main() -> None:
    t0_wall = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    pts_all = pd.read_csv(TAB_DIR / "karar_g2_noktalar.csv")
    esik_df = pd.read_csv(TAB_DIR / "karar_t0_esik.csv")

    area_cache = {}
    for area in ["bornova_yakakoy", "buca"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        _, base_paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
        hdf, _ = m26.build_area_household_routes(area)
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eids, eid_to_uv = {}, {}
        for el in edg_tree.getroot().findall("edge"):
            u, v = int(el.attrib["from"]), int(el.attrib["to"])
            uv_to_eids.setdefault((u, v), []).append(el.attrib["id"])
            eid_to_uv[el.attrib["id"]] = (u, v)
        uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "base_paths": base_paths,
            "hdf": hdf, "uv_to_eid": uv_to_eid, "uv_to_eids": uv_to_eids, "eid_to_uv": eid_to_uv,
            "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    tasks = []
    meta_48 = {}

    for mah in ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]:
        t_esik = int(esik_df[(esik_df["mahalle"] == mah) & (esik_df["k"] == K_VAL) & (esik_df["ruzgar"] == "LTBJ_P95")]["t0_max_p90_le_5pct"].iloc[0])
        if t_esik >= 90:
            t0_triplet = [("esik_alti_80", 80.0), ("esik_alti_85", 85.0), ("esik_90", 90.0)]
        else:
            t0_triplet = [("esik_alti", float(max(15, t_esik - 5))), ("esik", float(t_esik)), ("esik_ustu", float(min(90, t_esik + 5)))]

        sub_pts = pts_all[pts_all["mahalle"] == mah].reset_index(drop=True)
        area = str(sub_pts["area"].iloc[0])
        ac = area_cache[area]
        ctx = ac["ctx"]
        rs, cs = ctx["shape"]
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]

        rcfg = mat_f[
            (mat_f["mahalle"] == mah)
            & (mat_f["period"] == "Gunduz")
            & (mat_f["wind_source"] == "LTBJ_P95")
            & (mat_f["fuel_set"] == "dusuk")
            & (mat_f["moisture_level"] == "tipik")
        ].iloc[0].to_dict()
        rcfg["forest_waf"] = 1.00
        csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)

        ign_nodes = [int(r.row) * cs + int(r.col) for r in sub_pts.itertuples(index=False)]
        t_all = dijkstra(csgraph=csr_g, directed=True, indices=ign_nodes, min_only=False)
        egress_dusuk = [x for x in ctx["egress_pix"]["dusuk"] if x[6]]

        scores = []
        vmaps = []
        for i in range(len(ign_nodes)):
            tk3 = t_all[i].reshape((rs, cs)) / K_VAL
            vm = {}
            for u, v, _, _, _, _, _, bufs in egress_dusuk:
                v30, _ = m22._min_arrival_horizon(tk3, bufs[30.0], 720.0)
                if math.isfinite(v30):
                    ui, vi = int(u), int(v)
                    vm[(ui, vi)] = min(vm.get((ui, vi), 1e18), v30)
            p_esik, _ = m44.eval_48_run(ac["D"], ac["D_rev"], ac["sinks"], mah_df, vm, float(t_esik))
            scores.append(p_esik)
            vmaps.append(vm)

        p90_val = float(np.percentile(scores, 90))
        rep_idx = int(np.argmin(np.abs(np.array(scores) - p90_val)))
        rep_id = str(sub_pts.iloc[rep_idx]["ign_id"])
        vm_rep = vmaps[rep_idx]

        vbi = dict(vm_rep)
        for (u, v), vt in list(vm_rep.items()):
            if ac["D"].has_edge(v, u):
                vbi[(v, u)] = min(vbi.get((v, u), 1e18), vt)
        e2c = {}
        for (u, v), vt in vm_rep.items():
            for a, b in [(u, v), (v, u)]:
                for eid in ac["uv_to_eids"].get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

        for tag, t0_v in t0_triplet:
            p48_v, _ = m44.eval_48_run(ac["D"], ac["D_rev"], ac["sinks"], mah_df, vm_rep, t0_v)
            meta_48[(mah, int(t0_v))] = (tag, p48_v, rep_id, t_esik)

            cl_t0 = {uv for uv, vt in vbi.items() if vt <= t0_v and ac["D"].has_edge(uv[0], uv[1])}
            Dr = ac["D_rev"].copy()
            for u, v in cl_t0:
                if Dr.has_edge(v, u):
                    Dr.remove_edge(v, u)
            _, paths_t0 = nx.multi_source_dijkstra(Dr, ac["sinks"], weight="travel_time_s")

            for seed in range(42, 52):
                tasks.append({
                    "k": K_VAL, "mahalle": mah, "temsilci_tip": tag, "run_id": f"{rep_id}_t{int(t0_v)}",
                    "t0_min": t0_v, "seed": seed, "port": 35000 + (len(tasks) % 1000),
                    "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "paths_t0": paths_t0,
                    "base_paths": ac["base_paths"], "uv_to_eid": ac["uv_to_eid"],
                    "eid_to_uv": ac["eid_to_uv"], "eid_to_close_s": e2c,
                })

    print(f"G5: {len(tasks)} SUMO kosusu (6 isci)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        res_all = list(ex.map(run_one_g5, tasks))

    df_s = pd.DataFrame(res_all)
    df_med = df_s.groupby(["mahalle", "temsilci_tip", "run_id", "t0_min"], sort=False).median().reset_index()
    df_med["ff48_ab_nufus_pct"] = [meta_48[(r["mahalle"], int(r["t0_min"]))][1] for _, r in df_med.iterrows()]
    df_med["p90_nokta_id"] = [meta_48[(r["mahalle"], int(r["t0_min"]))][2] for _, r in df_med.iterrows()]
    df_med["g3_t0_esik"] = [meta_48[(r["mahalle"], int(r["t0_min"]))][3] for _, r in df_med.iterrows()]
    df_med["fark_sumo_eksi_48_pp"] = df_med["AB_nufus_pct"] - df_med["ff48_ab_nufus_pct"]

    df_med.to_csv(TAB_DIR / "karar_g5_sumo_dogrulama.csv", index=False)
    print(f"\n=== G5 SUMO ESIK DOGRULAMASI (sure={time.perf_counter()-t0_wall:.1f}s) ===")
    cols = ["mahalle", "p90_nokta_id", "g3_t0_esik", "temsilci_tip", "t0_min", "A_toplam", "B", "cikan_arac", "toplam_arac", "ff48_ab_nufus_pct", "AB_nufus_pct", "fark_sumo_eksi_48_pp"]
    print(df_med[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
