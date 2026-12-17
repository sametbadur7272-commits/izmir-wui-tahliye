"""4.10 Tutarlılık Tanısı (Maddeler 2 & 3-v13):
- Yakaköy F086 (t0=45, tohum 42..51): n_A_init, n_dropped, B, C dökümü
- Zafer F132 v_13 (seed=48): 3 koşuda hedef kenar ve tam rota
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import traci
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
SUMO_DIR = PROC_DIR / "sumo"
TAB_DIR = ROOT / "outputs" / "tables"
SUMO_EXE = Path(sys.executable).parent / "sumo.exe"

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


def diag_yakakoy_seeds() -> None:
    print("=== 2) YAKAKÖY F086 (t0=45) TOHUM BAŞINA A_init / n_dropped / B / C ===")
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")
    rdict = mat_f[mat_f["run_id"] == "F086"].iloc[0].to_dict()
    rdict["forest_waf"] = 1.00

    ctx = m22.prepare_area_context("bornova_yakakoy")
    G, sinks = m27._prepare_graph_and_sinks("bornova_yakakoy")
    D = m27._build_simple_digraph(G)
    D_rev = D.reverse(copy=False)
    _, base_paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
    hdf, _ = m26.build_area_household_routes("bornova_yakakoy")
    yk = hdf[hdf["mahalle"] == "Yakaköy"].copy().reset_index(drop=True)
    edg_tree = ET.parse(SUMO_DIR / "bornova_yakakoy.edg.xml")
    uv_to_eids = {}
    for el in edg_tree.getroot().findall("edge"):
        uv_to_eids.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), []).append(el.attrib["id"])
    uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}

    csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rdict)
    rs, cs = ctx["shape"]
    ir = ign_f.loc[rdict["point_id"]]
    t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[int(ir["row"]) * cs + int(ir["col"])], min_only=True).reshape((rs, cs)) / 1.5
    vmap_k = {}
    for u, v, _, _, _, _, ig, bufs in ctx["egress_pix"][rdict["fuel_set"]]:
        if not ig:
            continue
        v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
        if math.isfinite(v30):
            vmap_k[(int(u), int(v))] = min(vmap_k.get((int(u), int(v)), 1e18), v30)
    e2c = {}
    for (u, v), vt in vmap_k.items():
        for a, b in [(u, v), (v, u)]:
            for eid in uv_to_eids.get((a, b), []):
                e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

    t0_s = 2700.0
    for seed in range(42, 52):
        alloc = allocate_vehicles(yk["pop_area_bina"].values, 2.5, np.random.default_rng(seed))
        rou = SUMO_DIR / f"yk_d_{seed}.rou.xml"
        rr = ET.Element("routes")
        ET.SubElement(rr, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
        n_A = 0
        n_C0 = 0
        vid = 0
        for sr, nv in zip(yk.itertuples(index=False), alloc):
            if nv <= 0:
                continue
            p0 = base_paths.get(int(sr.snap_node))
            if p0 is None:
                n_A += int(nv)
                continue
            if len(p0) <= 1:
                n_C0 += int(nv)
                continue
            eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in uv_to_eid]
            if not eids:
                n_C0 += int(nv)
                continue
            for _ in range(int(nv)):
                vid += 1
                veh = ET.SubElement(rr, "vehicle", id=f"v_{vid}", type="car", depart=f"{t0_s:.1f}", departLane="best")
                ET.SubElement(veh, "route", edges=" ".join(eids))
        ET.ElementTree(rr).write(rou, encoding="utf-8", xml_declaration=True)

        traci.start([
            str(SUMO_EXE), "-n", str(SUMO_DIR / "bornova_yakakoy.net.xml"), "-r", str(rou),
            "--begin", "2700", "--step-length", "5.0",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--seed", str(seed), "--ignore-route-errors", "true", "--time-to-teleport", "-1",
            "--no-warnings", "true", "--no-step-log", "true",
        ], port=32500 + seed)
        cs_l = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
        cp = 0
        cl = set()
        caught = set()
        stuck = set()
        arr = 0
        while traci.simulation.getMinExpectedNumber() > 0:
            tc = traci.simulation.getTime()
            if tc > t0_s + 14400.0:
                stuck.update(traci.vehicle.getIDList())
                break
            while cp < len(cs_l) and cs_l[cp][0] <= tc:
                eid = cs_l[cp][1]
                if eid not in cl:
                    for cv in traci.edge.getLastStepVehicleIDs(eid):
                        caught.add(cv)
                        traci.vehicle.remove(cv)
                    traci.edge.setDisallowed(eid, ["passenger"])
                    cl.add(eid)
                cp += 1
            traci.simulationStep()
            tn = traci.simulation.getTime()
            arr += len(traci.simulation.getArrivedIDList())
            act = traci.vehicle.getIDList()
            if act and (tn - t0_s) > 1800.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                stuck.update(act)
                break
            if not act and traci.simulation.getMinExpectedNumber() == 0:
                break
        traci.close()
        rou.unlink(missing_ok=True)
        n_drop = max(0, vid - arr - len(caught | stuck))
        print(f"  seed={seed}: vid={vid}, n_A_init={n_A}, n_dropped={n_drop}, caught={len(caught)}, stuck={len(stuck)}, arrived={arr}, n_C0={n_C0}")


def diag_v13_routes() -> None:
    print("\n=== 3) ZAFER F132 v_13 ÜÇ KOŞUDA HEDEF KENAR VE ROTA ===")
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")
    rdict = mat_f[mat_f["run_id"] == "F132"].iloc[0].to_dict()
    rdict["forest_waf"] = 1.00
    ctx = m22.prepare_area_context("buca")
    csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rdict)
    rs, cs = ctx["shape"]
    ir = ign_f.loc[rdict["point_id"]]
    t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[int(ir["row"]) * cs + int(ir["col"])], min_only=True).reshape((rs, cs)) / 1.5
    vmap_k = {}
    for u, v, _, _, _, _, ig, bufs in ctx["egress_pix"][rdict["fuel_set"]]:
        if not ig:
            continue
        v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
        if math.isfinite(v30):
            vmap_k[(int(u), int(v))] = min(vmap_k.get((int(u), int(v)), 1e18), v30)
    edg_tree = ET.parse(SUMO_DIR / "buca.edg.xml")
    uv_to_eids = {}
    for el in edg_tree.getroot().findall("edge"):
        uv_to_eids.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), []).append(el.attrib["id"])
    e2c = {}
    for (u, v), vt in vmap_k.items():
        for a, b in [(u, v), (v, u)]:
            for eid in uv_to_eids.get((a, b), []):
                e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

    fe, le = "8079518295_8079518294_26743", "2212730846_2212730832_22847"
    rou = SUMO_DIR / "v13_r.rou.xml"
    veh_tab = SUMO_DIR / "v13_tab_veh.xml"
    veh_kap = SUMO_DIR / "v13_kap_veh.xml"
    rr = ET.Element("routes")
    ET.SubElement(rr, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    ET.SubElement(rr, "trip", id="v_1", type="car", depart="2700.0", departLane="best", **{"from": fe, "to": le})
    ET.ElementTree(rr).write(rou, encoding="utf-8", xml_declaration=True)

    subprocess.run([
        str(SUMO_EXE), "-n", str(SUMO_DIR / "buca.net.xml"), "-r", str(rou),
        "--begin", "2700", "--step-length", "5.0", "--vehroute-output", str(veh_tab),
        "--no-warnings", "true", "--no-step-log", "true",
    ], capture_output=True, check=True)
    rt_tab = ET.parse(veh_tab).getroot().find("vehicle/route").attrib["edges"].split()

    traci.start([
        str(SUMO_EXE), "-n", str(SUMO_DIR / "buca.net.xml"), "-r", str(rou),
        "--begin", "2700", "--step-length", "5.0",
        "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
        "--vehroute-output", str(veh_kap), "--time-to-teleport", "-1",
        "--no-warnings", "true", "--no-step-log", "true",
    ], port=32600)
    cs_l = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
    cp = 0
    cl = set()
    while cp < len(cs_l) and cs_l[cp][0] <= 2700.0:
        traci.edge.setDisallowed(cs_l[cp][1], ["passenger"])
        cl.add(cs_l[cp][1])
        cp += 1
    while traci.simulation.getMinExpectedNumber() > 0:
        tc = traci.simulation.getTime()
        if tc > 8100.0:
            break
        while cp < len(cs_l) and cs_l[cp][0] <= tc:
            eid = cs_l[cp][1]
            if eid not in cl:
                traci.edge.setDisallowed(eid, ["passenger"])
                cl.add(eid)
            cp += 1
        traci.simulationStep()
    traci.close()
    rt_kap = ET.parse(veh_kap).getroot().find("vehicle/route").attrib["edges"].split()
    rou.unlink(missing_ok=True)
    veh_tab.unlink(missing_ok=True)
    veh_kap.unlink(missing_ok=True)

    print(f"  Taban ({len(rt_tab)} kenar, hedef={rt_tab[-1]}): {rt_tab}")
    print(f"  Kapanisli bos ({len(rt_kap)} kenar, hedef={rt_kap[-1]}): {rt_kap}")
    print(f"  Kalabalik F132 hedef=2212730846_2212730832_22847 (65.25 dk, rota 49c'den okunacak)")


if __name__ == "__main__":
    diag_yakakoy_seeds()
    diag_v13_routes()
