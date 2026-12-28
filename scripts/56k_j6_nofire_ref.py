"""GOREV 56 (3. kisim) - J6:
Yakakoy, Zafer ve Yildizlar icin yanginsiz SUMO referansi (K0, 10 tohum 42..51, 30 kosu)
ve H5 karar_darbogaz_kenarlar.csv ile kendi aglarinda ilk 10 kenar ortusme orani.
Kaynaklar icin mevcut sumo_darbogaz_top15_kenar.csv (6/10 = %60) korunur.
Cikti: outputs/tables/karar_j6_nofire_ortusme.csv
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import traci

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
SUMO_DIR = PROC_DIR / "sumo"
TAB_DIR = ROOT / "outputs" / "tables"
SUMO_EXE = Path(sys.executable).parent / "sumo.exe"

_spec26 = importlib.util.spec_from_file_location("m26", ROOT / "scripts" / "26_waset_wrset_hane.py")
m26 = importlib.util.module_from_spec(_spec26)
assert _spec26.loader is not None
_spec26.loader.exec_module(m26)

_spec27 = importlib.util.spec_from_file_location("m27", ROOT / "scripts" / "27_dinamik_yeniden_yonlendirme.py")
m27 = importlib.util.module_from_spec(_spec27)
assert _spec27.loader is not None
_spec27.loader.exec_module(m27)


def allocate_vehicles(pops: np.ndarray, ppv: float, rng: np.random.Generator) -> np.ndarray:
    exact = pops / ppv
    base = np.floor(exact).astype(int)
    rem = exact - base
    need = int(round(float(np.sum(exact)))) - int(np.sum(base))
    alloc = base.copy()
    if need > 0 and np.sum(rem) > 0:
        chosen = rng.choice(len(pops), size=need, replace=False, p=rem / np.sum(rem))
        alloc[chosen] += 1
    return alloc


def worker_nofire(task: dict) -> dict:
    mah = task["mahalle"]
    seed = int(task["seed"])
    port = int(task["port"])
    net_xml = Path(task["net_xml"])
    rou_xml = SUMO_DIR / f"j6_nf_{mah[:2]}_s{seed}.rou.xml"

    mah_rows = task["mah_rows"]
    pops = np.array([r[1] for r in mah_rows], dtype=float)
    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, 2.5, rng)
    base_paths = task["base_paths"]
    uv_to_eid = task["uv_to_eid"]

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    vid = 0
    for (sn, pop_b), nv in zip(mah_rows, alloc):
        if nv <= 0:
            continue
        p0 = base_paths.get(sn)
        if not p0 or len(p0) <= 1:
            continue
        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in uv_to_eid]
        if not eids:
            continue
        for _ in range(int(nv)):
            vid += 1
            veh = ET.SubElement(r_root, "vehicle", id=f"v_{vid}", type="car", depart="0.0", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    edge_q_vmin: dict[str, float] = {}
    edge_max_q: dict[str, int] = {}

    if vid > 0:
        traci.start([
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
            "--begin", "0", "--step-length", "5.0",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--seed", str(seed), "--ignore-route-errors", "true",
            "--time-to-teleport", "-1", "--no-warnings", "true", "--no-step-log", "true",
        ], port=port)
        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                tc = traci.simulation.getTime()
                if tc > 7200.0:
                    break
                traci.simulationStep()
                act = traci.vehicle.getIDList()
                if act:
                    qn = {}
                    for v_id in act:
                        if traci.vehicle.getSpeed(v_id) < 0.2:
                            r_id = traci.vehicle.getRoadID(v_id)
                            if r_id and not r_id.startswith(":"):
                                qn[r_id] = qn.get(r_id, 0) + 1
                    for r_id, qc in qn.items():
                        if qc > edge_max_q.get(r_id, 0):
                            edge_max_q[r_id] = qc
                        edge_q_vmin[r_id] = edge_q_vmin.get(r_id, 0.0) + qc * (5.0 / 60.0)
                elif traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

    rou_xml.unlink(missing_ok=True)
    top10 = sorted(edge_q_vmin.items(), key=lambda x: x[1], reverse=True)[:10]
    return {"mahalle": mah, "seed": seed, "top10": [(e, int(edge_max_q.get(e, 0)), float(q)) for e, q in top10]}


def main() -> None:
    t0 = time.perf_counter()
    tasks = []
    for mah, area in [("Yakaköy", "bornova_yakakoy"), ("Zafer", "buca"), ("Yıldızlar", "buca"), ("Kaynaklar", "buca")]:
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        _, base_paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
        hdf, _ = m26.build_area_household_routes(area)
        mah_df = hdf[hdf["mahalle"] == mah].copy().reset_index(drop=True)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eid = {}
        for el in edg_tree.getroot().findall("edge"):
            uv_to_eid.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), el.attrib["id"])
        for seed in range(42, 52):
            tasks.append({
                "mahalle": mah, "seed": seed, "port": 37000 + (len(tasks) % 500),
                "net_xml": str(SUMO_DIR / f"{area}.net.xml"),
                "mah_rows": mah_rows, "base_paths": base_paths, "uv_to_eid": uv_to_eid,
            })

    print(f"J6: {len(tasks)} yanginsiz SUMO kosusu (6 isci)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        res_all = list(ex.map(worker_nofire, tasks))

    h5 = pd.read_csv(TAB_DIR / "karar_darbogaz_kenarlar.csv")
    out_rows = []
    nf_rows = []
    for mah in ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]:
        sub_r = [r for r in res_all if r["mahalle"] == mah]
        freq, qvm_d, mq_d = {}, {}, {}
        for r in sub_r:
            for e, mq, qvm in r["top10"]:
                freq[e] = freq.get(e, 0) + 1
                qvm_d.setdefault(e, []).append(qvm)
                mq_d.setdefault(e, []).append(mq)
        nf_top10 = [e for e, _ in sorted(freq.items(), key=lambda x: (x[1], float(np.median(qvm_d[x[0]]))), reverse=True)[:10]]
        for rk, e in enumerate(nf_top10, start=1):
            nf_rows.append({"mahalle": mah, "sira": rk, "eid": e, "ilk10_kosu": freq[e], "maks_kuyruk_med": float(np.median(mq_d[e])), "kuyruk_arac_dk_med": float(np.median(qvm_d[e]))})
        h5_top10 = set(h5[h5["mahalle"] == mah]["eid"].astype(str))
        ov = len(h5_top10 & set(nf_top10))
        out_rows.append({"mahalle": mah, "ortusen_kenar": ov, "toplam_kenar": len(h5_top10), "ortusme_pct": 100.0 * ov / len(h5_top10) if h5_top10 else 0.0, "eski_not": "karsilastirilamaz (eski ref sadece Kaynaklar)" if mah != "Kaynaklar" else "Kaynaklar top15 ref"})

    pd.DataFrame(nf_rows).to_csv(TAB_DIR / "karar_j6_nofire_top10.csv", index=False)
    df_ov = pd.DataFrame(out_rows)
    df_ov.to_csv(TAB_DIR / "karar_j6_nofire_ortusme.csv", index=False)
    print(f"\n=== J6 YANGINSIZ REFERANS ORTUSME (sure={time.perf_counter()-t0:.1f}s) ===")
    print(df_ov.to_string(index=False))


if __name__ == "__main__":
    main()
