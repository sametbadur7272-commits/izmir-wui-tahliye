"""4.10-Kontrol-3 (Maddeler 2 & 3 hızlı tanı):
2) Zafer F132 v_13: kapanışlı boş ağda hız<0.2 anı, kenarı, kapalı mı, rotası + 33.83 vs 65.25 varış kenarı doğrulaması
3) Tampon duyarlılığı: 20/30/60 m için t0=45 kapalı kenar sayısı + Zafer F132 tohum başına A ve B değerleri
"""

from __future__ import annotations

import importlib.util
import math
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


def check_part3() -> None:
    print("=== 3) 20 / 30 / 60 m TAMPON KAPALI KENAR SAYILARI (t0=45) ===")
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")

    for rid in ["F086", "F132", "F360", "F232"]:
        rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
        rdict["forest_waf"] = 1.00
        area = str(rdict["area"])
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        _, base_paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
        hdf, _ = m26.build_area_household_routes(area)
        mah_df = hdf[hdf["mahalle"] == rdict["mahalle"]].copy().reset_index(drop=True)
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eids = {}
        for el in edg_tree.getroot().findall("edge"):
            uv_to_eids.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), []).append(el.attrib["id"])
        uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}

        csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rdict)
        rs, cs = ctx["shape"]
        ir = ign_f.loc[rdict["point_id"]]
        t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[int(ir["row"]) * cs + int(ir["col"])], min_only=True).reshape((rs, cs)) / 1.5

        counts = {}
        for bm in [20.0, 30.0, 60.0]:
            vmap_k = {}
            for u, v, _, _, _, _, in_grid, bufs in ctx["egress_pix"][rdict["fuel_set"]]:
                if not in_grid:
                    continue
                vv, _ = m22._min_arrival_horizon(t_arr, bufs[bm], 720.0)
                if math.isfinite(vv):
                    vmap_k[(int(u), int(v))] = min(vmap_k.get((int(u), int(v)), 1e18), vv)
            vmap_bi = dict(vmap_k)
            for (u, v), vt in list(vmap_k.items()):
                if D.has_edge(v, u):
                    vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)
            n_bi45 = sum(1 for uv, vt in vmap_bi.items() if vt <= 45.0 and D.has_edge(uv[0], uv[1]))
            counts[bm] = n_bi45
        print(f"  {rdict['mahalle']} ({rid}): 20m={counts[20.0]}, 30m={counts[30.0]}, 60m={counts[60.0]}")


def check_part2_v13() -> None:
    print("\n=== 2) ZAFER F132 v_13 KAPANISLI BOS AG & VARIS KENARI INCELEMESI ===")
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
    rou = SUMO_DIR / "v13_chk.rou.xml"
    rr = ET.Element("routes")
    ET.SubElement(rr, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    veh = ET.SubElement(rr, "vehicle", id="v_1", type="car", depart="2700.0", departLane="best")
    ET.SubElement(veh, "route", edges=f"{fe} {le}")
    ET.ElementTree(rr).write(rou, encoding="utf-8", xml_declaration=True)

    traci.start([
        str(SUMO_EXE), "-n", str(SUMO_DIR / "buca.net.xml"), "-r", str(rou),
        "--begin", "2700", "--step-length", "5.0",
        "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
        "--ignore-route-errors", "true", "--time-to-teleport", "-1",
        "--no-warnings", "true", "--no-step-log", "true",
    ], port=29991)
    cs_l = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
    cp = 0
    cl = set()
    while cp < len(cs_l) and cs_l[cp][0] <= 2700.0:
        traci.edge.setDisallowed(cs_l[cp][1], ["passenger"])
        cl.add(cs_l[cp][1])
        cp += 1

    slow_events = []
    last_rd = None
    route_edges = []
    arr_t = None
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
        tn = traci.simulation.getTime()
        if "v_1" in traci.vehicle.getIDList():
            rd = traci.vehicle.getRoadID("v_1")
            spd = traci.vehicle.getSpeed("v_1")
            if not route_edges:
                route_edges = list(traci.vehicle.getRoute("v_1"))
            if rd and not rd.startswith(":"):
                last_rd = rd
            if spd < 0.2 and (tn - 2700.0) > 300.0:
                slow_events.append((round(tn / 60.0, 2), rd, rd in cl, round(e2c.get(rd, 1e18) / 60.0, 2)))
        if "v_1" in traci.simulation.getArrivedIDList():
            arr_t = (tn - 2700.0) / 60.0
            break
    traci.close()
    rou.unlink(missing_ok=True)
    print(f"  Kapanisli bos ag varis suresi: {arr_t:.2f} dk, son_kenar={last_rd}, hedef_le={le}")
    print(f"  hiz<0.2 (>300s) olay sayisi={len(slow_events)}, ilk 5 olay: {slow_events[:5]}")
    print(f"  Rota uzunlugu={len(route_edges)} kenar, ilk 5={route_edges[:5]}, son 5={route_edges[-5:]}")


if __name__ == "__main__":
    check_part3()
    check_part2_v13()
