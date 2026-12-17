"""4.10 Tutarlılık Düzeltmeleri ve Şekiller (Maddeler 1, 3, 4, 5):
1) Tek tanım tablosu (12 temsilci x 3 t0 x 10 tohum -> sumo_tek_tanim_tablosu.csv + fig3)
3) Yalnızca kalabalık ve kapanışlı boş koşuda AYNI ROTAYI izleyen araçlarla gecikme (Zafer & Kaynaklar)
   + Zafer F132 v_13 üç koşuda rota + animasyonlar (t0+120 dk üst sınır)
4) Çıkış huniler tablosu (4 maks temsilci, çıkış düğümü başına araç sayısı, ort/maks kuyruk, son çıkış dk)
5) fig1, fig2 (renk skalalı ve çakışmasız numaralar), fig3 (düzeltilmiş AB nüfus %), fig4 (yalnızca Zafer & Kaynaklar)
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import io
import math
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import traci
from matplotlib import cm, colors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
SUMO_DIR = PROC_DIR / "sumo"
TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
ANIM_DIR = ROOT / "outputs" / "animations"
SUMO_EXE = Path(sys.executable).parent / "sumo.exe"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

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


def worker_canonical(task: dict) -> dict:
    mah = task["mahalle"]
    rep_tip = task["temsilci_tip"]
    rid = task["run_id"]
    t0_min = float(task["t0_min"])
    t0_s = t0_min * 60.0
    seed = int(task["seed"])
    port = int(task["port"])
    net_xml = Path(task["net_xml"])
    rou_xml = SUMO_DIR / f"can_{rid}_t{int(t0_min)}_s{seed}.rou.xml"

    mah_rows = task["mah_rows"]
    pops = np.array([r[1] for r in mah_rows], dtype=float)
    tot_pop = float(np.sum(pops))
    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, 2.5, rng)

    paths_t0 = task["paths_t0"]
    base_paths = task["base_paths"]
    uv_to_eid = task["uv_to_eid"]
    eid_to_close_s = task["eid_to_close_s"]

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    n_A_init = 0
    pop_A_init = 0.0
    n_C_zero = 0
    veh_pop = {}
    vid = 0

    for (sn, pop_b), nv in zip(mah_rows, alloc):
        pb0 = base_paths.get(sn)
        p0 = paths_t0.get(sn)
        ec = None
        if p0 is not None and len(p0) > 1:
            ec = uv_to_eid.get((p0[-1], p0[-2]))
        elif pb0 is not None and len(pb0) > 1:
            ec = uv_to_eid.get((pb0[-1], pb0[-2]))
        is_A = (p0 is None) or (ec is not None and eid_to_close_s.get(ec, 1e18) <= t0_s)

        if nv <= 0:
            if is_A:
                pop_A_init += pop_b
            continue
        if is_A:
            n_A_init += int(nv)
            pop_A_init += pop_b
            continue
        if len(p0) <= 1:
            n_C_zero += int(nv)
            continue
        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in uv_to_eid]
        if not eids:
            n_C_zero += int(nv)
            continue
        pv = pop_b / float(nv)
        for _ in range(int(nv)):
            vid += 1
            vn = f"v_{vid}"
            veh_pop[vn] = pv
            veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    cs = sorted([(tc, eid) for eid, tc in eid_to_close_s.items()], key=lambda x: x[0])
    cp = 0
    cl = set()
    caught = set()
    stuck = set()
    arrived = 0

    if vid > 0:
        traci.start([
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
            "--begin", str(int(t0_s)), "--step-length", "5.0",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--seed", str(seed), "--ignore-route-errors", "true",
            "--time-to-teleport", "-1", "--no-warnings", "true", "--no-step-log", "true",
        ], port=port)
        while cp < len(cs) and cs[cp][0] <= t0_s:
            traci.edge.setDisallowed(cs[cp][1], ["passenger"])
            cl.add(cs[cp][1])
            cp += 1
        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                tc = traci.simulation.getTime()
                if tc > t0_s + 14400.0:
                    stuck.update(traci.vehicle.getIDList())
                    break
                while cp < len(cs) and cs[cp][0] <= tc:
                    eid = cs[cp][1]
                    if eid not in cl:
                        for cv in traci.edge.getLastStepVehicleIDs(eid):
                            if cv not in caught:
                                caught.add(cv)
                                traci.vehicle.remove(cv)
                        traci.edge.setDisallowed(eid, ["passenger"])
                        cl.add(eid)
                    cp += 1
                traci.simulationStep()
                tn = traci.simulation.getTime()
                arrived += len(traci.simulation.getArrivedIDList())
                act = traci.vehicle.getIDList()
                if act and (tn - t0_s) > 3600.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                    stuck.update(act)
                    break
                if not act and traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

    rou_xml.unlink(missing_ok=True)
    b_set = caught | stuck
    n_dropped = max(0, vid - arrived - len(b_set))
    A_tot = n_A_init + n_dropped
    B_tot = len(b_set)
    C_sinif = arrived + n_C_zero
    tot_arac = A_tot + B_tot + C_sinif
    pop_B = sum(veh_pop[v] for v in b_set)
    pop_drop = n_dropped * 2.5

    return {
        "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "t0_min": int(t0_min), "seed": seed,
        "A_init": n_A_init, "n_dropped": n_dropped, "A_toplam": A_tot,
        "B": B_tot, "C_sinif": C_sinif, "cikan_arac": arrived, "toplam_arac": tot_arac,
        "AB_arac_pct": 100.0 * (A_tot + B_tot) / tot_arac if tot_arac else 0.0,
        "AB_nufus_pct": 100.0 * (pop_A_init + pop_drop + pop_B) / tot_pop if tot_pop else 0.0,
    }


def main() -> None:
    t_start = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")

    area_cache = {}
    for area in ["bornova_yakakoy", "buca"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        _, base_paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
        hdf, _ = m26.build_area_household_routes(area)
        edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area}.gpkg", layer="edges").to_crs(5253)
        nodes_gdf = gpd.read_file(PROC_DIR / f"roads_{area}.gpkg", layer="nodes").to_crs(5253)
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eids = {}
        eid_to_uv = {}
        for el in edg_tree.getroot().findall("edge"):
            u, v = int(el.attrib["from"]), int(el.attrib["to"])
            uv_to_eids.setdefault((u, v), []).append(el.attrib["id"])
            eid_to_uv[el.attrib["id"]] = (u, v)
        uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "base_paths": base_paths,
            "hdf": hdf, "edges_gdf": edges_gdf, "nodes_gdf": nodes_gdf,
            "uv_to_eid": uv_to_eid, "uv_to_eids": uv_to_eids, "eid_to_uv": eid_to_uv,
            "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    reps_12 = [
        ("Yakaköy", "maks", "F086"), ("Yakaköy", "P90", "F034"), ("Yakaköy", "medyan", "F009"),
        ("Zafer", "maks", "F132"), ("Zafer", "P90", "F129"), ("Zafer", "medyan", "F113"),
        ("Kaynaklar", "maks", "F360"), ("Kaynaklar", "P90", "F326"), ("Kaynaklar", "medyan", "F330"),
        ("Yıldızlar", "maks", "F232"), ("Yıldızlar", "P90", "F231"), ("Yıldızlar", "medyan", "F201"),
    ]

    csr_cache = {}
    can_tasks = []
    rep_meta = {}
    for mah, rep_tip, rid in reps_12:
        rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
        area = str(rdict["area"])
        ac = area_cache[area]
        ck = (area, rdict["period"], rdict["wind_source"], rdict["fuel_set"], rdict["moisture_level"])
        if ck not in csr_cache:
            rcfg = dict(rdict)
            rcfg["forest_waf"] = 1.00
            csr_cache[ck], _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rcfg)
        rs, cs = ac["ctx"]["shape"]
        ir = ign_f.loc[rdict["point_id"]]
        t_arr = dijkstra(csgraph=csr_cache[ck], directed=True, indices=[int(ir["row"]) * cs + int(ir["col"])], min_only=True).reshape((rs, cs)) / 1.5
        vmap_k = {}
        for u, v, _, _, _, _, ig, bufs in ac["ctx"]["egress_pix"][rdict["fuel_set"]]:
            if not ig:
                continue
            v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
            if math.isfinite(v30):
                vmap_k[(int(u), int(v))] = min(vmap_k.get((int(u), int(v)), 1e18), v30)
        vmap_bi = dict(vmap_k)
        for (u, v), vt in list(vmap_k.items()):
            if ac["D"].has_edge(v, u):
                vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)
        e2c = {}
        for (u, v), vt in vmap_k.items():
            for a, b in [(u, v), (v, u)]:
                for eid in ac["uv_to_eids"].get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]

        for t0 in [30.0, 45.0, 60.0]:
            cl_t0 = {uv for uv, vt in vmap_bi.items() if vt <= t0 and ac["D"].has_edge(uv[0], uv[1])}
            Dr = ac["D_rev"].copy()
            for u, v in cl_t0:
                if Dr.has_edge(v, u):
                    Dr.remove_edge(v, u)
            _, paths_t0 = nx.multi_source_dijkstra(Dr, ac["sinks"], weight="travel_time_s")
            if t0 == 45.0:
                rep_meta[rid] = (mah, rep_tip, ac, t_arr, vmap_bi, paths_t0, e2c, mah_df, cl_t0)
            for seed in range(42, 52):
                can_tasks.append({
                    "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "t0_min": t0, "seed": seed,
                    "port": 33000 + (len(can_tasks) % 1000),
                    "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "paths_t0": paths_t0,
                    "base_paths": ac["base_paths"], "uv_to_eid": ac["uv_to_eid"], "eid_to_close_s": e2c,
                })

    print(f"1) Tek tanım tablosu için {len(can_tasks)} koşu (6 işçi)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        can_res = list(ex.map(worker_canonical, can_tasks))

    df_can_all = pd.DataFrame(can_res)
    df_can_all.to_csv(TAB_DIR / "sumo_tek_tanim_tohumlar.csv", index=False)
    df_can_45 = df_can_all[df_can_all["t0_min"] == 45].groupby(["mahalle", "temsilci_tip", "run_id"], sort=False).median().reset_index()
    df_can_45.to_csv(TAB_DIR / "sumo_tek_tanim_tablosu.csv", index=False)
    print("\n=== 1) TEK TANIM TABLOSU (t0=45 dk, 10 TOHUM MEDYAN) ===")
    print(df_can_45.round(2).to_string(index=False))

    # 3) Zafer & Kaynaklar aynı rotalı gecikme + v_13 + 4) Çıkış huniler tablosu
    zk_rids = ["F132", "F129", "F113", "F360", "F326", "F330"]
    maks_4 = ["F086", "F132", "F360", "F232"]
    same_route_rows = []
    fig4_box = {}
    funnel_rows = []

    for rid in sorted(set(zk_rids + maks_4)):
        mah, rep_tip, ac, t_arr, vmap_bi, paths_t0, e2c, mah_df, cl_t0 = rep_meta[rid]
        t0_s = 2700.0
        alloc = allocate_vehicles(mah_df["pop_area_bina"].values, 2.5, np.random.default_rng(48))
        rou_xml = SUMO_DIR / f"sr_{rid}.rou.xml"
        veh_xml = SUMO_DIR / f"sr_{rid}_veh.xml"
        r_root = ET.Element("routes")
        ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
        veh_fe = {}
        vid = 0
        watch_eids_set = set()
        for sr, nv in zip(mah_df.itertuples(index=False), alloc):
            if nv <= 0:
                continue
            sn = int(sr.snap_node)
            pb0 = ac["base_paths"].get(sn)
            p0 = paths_t0.get(sn)
            ec = ac["uv_to_eid"].get((p0[-1], p0[-2])) if (p0 and len(p0) > 1) else (ac["uv_to_eid"].get((pb0[-1], pb0[-2])) if (pb0 and len(pb0) > 1) else None)
            if (p0 is None) or (ec is not None and e2c.get(ec, 1e18) <= t0_s) or len(p0) <= 1:
                continue
            eids = [ac["uv_to_eid"][(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in ac["uv_to_eid"]]
            if not eids:
                continue
            watch_eids_set.update(eids)
            for _ in range(int(nv)):
                vid += 1
                vn = f"v_{vid}"
                veh_fe[vn] = eids[0]
                veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
                ET.SubElement(veh, "route", edges=" ".join(eids))
        ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

        cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
        cp = 0
        cl = set()
        arr_t = {}
        edge_halt_hist: dict[str, list[int]] = {}
        traci.start([
            str(SUMO_EXE), "-n", str(ac["net_xml"]), "-r", str(rou_xml),
            "--begin", "2700", "--step-length", "5.0",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--vehroute-output", str(veh_xml), "--seed", "48",
            "--ignore-route-errors", "true", "--time-to-teleport", "-1",
            "--no-warnings", "true", "--no-step-log", "true",
        ], port=34100)
        while cp < len(cs) and cs[cp][0] <= t0_s:
            traci.edge.setDisallowed(cs[cp][1], ["passenger"])
            cl.add(cs[cp][1])
            cp += 1
        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                tc = traci.simulation.getTime()
                if tc > t0_s + 7200.0:
                    break
                while cp < len(cs) and cs[cp][0] <= tc:
                    eid = cs[cp][1]
                    if eid not in cl:
                        for cv in traci.edge.getLastStepVehicleIDs(eid):
                            traci.vehicle.remove(cv)
                        traci.edge.setDisallowed(eid, ["passenger"])
                        cl.add(eid)
                    cp += 1
                traci.simulationStep()
                tn = traci.simulation.getTime()
                for av in traci.simulation.getArrivedIDList():
                    arr_t[av] = tn / 60.0
                if rid in maks_4:
                    for eid in watch_eids_set:
                        nh = traci.edge.getLastStepHaltingNumber(eid)
                        edge_halt_hist.setdefault(eid, []).append(nh)
                act = traci.vehicle.getIDList()
                if not act and traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

        kal_routes = {}
        for el in ET.parse(veh_xml).getroot().findall("vehicle"):
            rt = el.find("route")
            if rt is not None:
                kal_routes[el.attrib["id"]] = rt.attrib.get("edges", "").split()
        rou_xml.unlink(missing_ok=True)
        veh_xml.unlink(missing_ok=True)

        # 4) Çıkış huniler tablosu (4 maks temsilci)
        if rid in maks_4:
            by_sink_node: dict[int, dict] = {}
            for vn, t_cikis in arr_t.items():
                ed = kal_routes.get(vn, [])
                if not ed:
                    continue
                last_e = ed[-1]
                sink_n = ac["eid_to_uv"][last_e][1]
                d = by_sink_node.setdefault(sink_n, {"cnt": 0, "edges": set(), "last_t": 0.0})
                d["cnt"] += 1
                d["edges"].add(last_e)
                if t_cikis > d["last_t"]:
                    d["last_t"] = t_cikis
            for sn_out, d in sorted(by_sink_node.items(), key=lambda x: -x[1]["cnt"]):
                halting_series = [sum(edge_halt_hist.get(e, [0])[i] for e in d["edges"] if i < len(edge_halt_hist.get(e, []))) for i in range(max((len(edge_halt_hist.get(e, [])) for e in d["edges"]), default=1))]
                funnel_rows.append({
                    "mahalle": mah, "run_id": rid, "cikis_dugumu": sn_out,
                    "arac_sayisi": d["cnt"],
                    "ort_kuyruk_arac": round(float(np.mean(halting_series)), 2),
                    "maks_kuyruk_arac": int(max(halting_series)) if halting_series else 0,
                    "son_arac_cikis_dk": round(d["last_t"], 2),
                })

        if rid not in zk_rids:
            continue

        # Zafer & Kaynaklar için aynı rotalı gecikme
        pairs = sorted({(veh_fe[vn], kal_routes[vn][-1]) for vn in arr_t if vn in kal_routes and kal_routes[vn]})
        base_d = {}
        for bi in range(0, len(pairs), 8):
            ch = pairs[bi : bi + 8]
            erou = SUMO_DIR / f"srb_{rid}_{bi}.rou.xml"
            etrp = SUMO_DIR / f"srb_{rid}_{bi}_t.xml"
            r0 = ET.Element("routes")
            ET.SubElement(r0, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
            imap = {}
            for k, (fe, le) in enumerate(ch):
                imap[f"p_{k}"] = (fe, le)
                ET.SubElement(r0, "trip", id=f"p_{k}", type="car", depart=str(k * 1200), departLane="best", **{"from": fe, "to": le})
            ET.ElementTree(r0).write(erou, encoding="utf-8", xml_declaration=True)
            subprocess.run([
                str(SUMO_EXE), "-n", str(ac["net_xml"]), "-r", str(erou),
                "--step-length", "5.0", "--tripinfo-output", str(etrp),
                "--ignore-route-errors", "true", "--no-warnings", "true", "--no-step-log", "true",
            ], capture_output=True, check=True)
            for el in ET.parse(etrp).getroot().findall("tripinfo"):
                base_d[imap[el.attrib["id"]]] = float(el.attrib["duration"]) / 60.0
            erou.unlink(missing_ok=True)
            etrp.unlink(missing_ok=True)

        # Kapanışlı boş ağ (vehroute-output ile kesin rota)
        kap_d = {}
        kap_r = {}
        for idx_p, (fe, le) in enumerate(pairs):
            krou = SUMO_DIR / f"srk_{rid}_{idx_p}.rou.xml"
            kveh = SUMO_DIR / f"srk_{rid}_{idx_p}_v.xml"
            r1 = ET.Element("routes")
            ET.SubElement(r1, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
            ET.SubElement(r1, "trip", id="v_1", type="car", depart="2700.0", departLane="best", **{"from": fe, "to": le})
            ET.ElementTree(r1).write(krou, encoding="utf-8", xml_declaration=True)
            traci.start([
                str(SUMO_EXE), "-n", str(ac["net_xml"]), "-r", str(krou),
                "--begin", "2700", "--step-length", "5.0",
                "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
                "--vehroute-output", str(kveh), "--ignore-route-errors", "true", "--time-to-teleport", "-1",
                "--no-warnings", "true", "--no-step-log", "true",
            ], port=34200 + (idx_p % 50))
            cp2 = 0
            cl2 = set()
            while cp2 < len(cs) and cs[cp2][0] <= 2700.0:
                traci.edge.setDisallowed(cs[cp2][1], ["passenger"])
                cl2.add(cs[cp2][1])
                cp2 += 1
            dur_k = np.nan
            try:
                while traci.simulation.getMinExpectedNumber() > 0:
                    tc2 = traci.simulation.getTime()
                    if tc2 > 7200.0:
                        break
                    while cp2 < len(cs) and cs[cp2][0] <= tc2:
                        eid = cs[cp2][1]
                        if eid not in cl2:
                            for cv in traci.edge.getLastStepVehicleIDs(eid):
                                traci.vehicle.remove(cv)
                            traci.edge.setDisallowed(eid, ["passenger"])
                            cl2.add(eid)
                        cp2 += 1
                    traci.simulationStep()
                    tn2 = traci.simulation.getTime()
                    if "v_1" in traci.simulation.getArrivedIDList():
                        dur_k = (tn2 - 2700.0) / 60.0
                        break
                    if not traci.vehicle.getIDList() and traci.simulation.getMinExpectedNumber() == 0:
                        break
            finally:
                traci.close()
            if math.isfinite(dur_k) and kveh.exists():
                el = ET.parse(kveh).getroot().find("vehicle/route")
                if el is not None:
                    kap_d[(fe, le)] = dur_k
                    kap_r[(fe, le)] = el.attrib.get("edges", "").split()
            krou.unlink(missing_ok=True)
            kveh.unlink(missing_ok=True)

        a_vals, b_vals, c_vals, tot_vals = [], [], [], []
        n_elenen = 0
        for vn, t_cik in arr_t.items():
            fe = veh_fe[vn]
            rk = kal_routes.get(vn, [])
            if not rk:
                continue
            le = rk[-1]
            if (fe, le) in kap_r and rk == kap_r[(fe, le)] and (fe, le) in base_d:
                t_tab = base_d[(fe, le)]
                t_kap = kap_d[(fe, le)]
                dur_kal = t_cik - 45.0
                a_vals.append(t_tab)
                b_vals.append(t_kap - t_tab)
                c_vals.append(dur_kal - t_kap)
                tot_vals.append(dur_kal - t_tab)
            else:
                n_elenen += 1
            if rid == "F132" and vn == "v_13":
                print(f"\n=== 3) ZAFER F132 v_13 (seed=48) ROTA KARŞILAŞTIRMASI ===")
                print(f"  Kalabalık hedef={le}, {len(rk)} kenar: {rk}")
                print(f"  Kapanışlı boş hedef={kap_r.get((fe,le), ['?'])[-1]}, {len(kap_r.get((fe,le), []))} kenar: {kap_r.get((fe,le), [])}")

        if rid in ("F132", "F360"):
            fig4_box[f"{mah}\n({rid})"] = tot_vals

        same_route_rows.append({
            "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid,
            "toplam_cikan": len(arr_t), "ayni_rota_arac": len(a_vals), "elenen_arac": n_elenen,
            "taban_p50": np.median(a_vals), "taban_p90": np.percentile(a_vals, 90), "taban_maks": np.max(a_vals),
            "uzama_p50": np.median(b_vals), "uzama_p90": np.percentile(b_vals, 90), "uzama_maks": np.max(b_vals),
            "kuyruk_yeniden_yonlenme_p50": np.median(c_vals), "kuyruk_yeniden_yonlenme_p90": np.percentile(c_vals, 90), "kuyruk_yeniden_yonlenme_maks": np.max(c_vals),
        })

    df_sr = pd.DataFrame(same_route_rows)
    df_sr.to_csv(TAB_DIR / "sumo_gecikme_ayni_rota_zafer_kaynaklar.csv", index=False)
    df_fn = pd.DataFrame(funnel_rows)
    df_fn.to_csv(TAB_DIR / "sumo_cikis_huniler_tablosu.csv", index=False)

    print("\n=== 3) AYNI ROTALI GECİKME (ZAFER & KAYNAKLAR, seed=48) ===")
    print(df_sr.round(2).to_string(index=False))
    print("\n=== 4) ÇIKIŞ HUNİLER TABLOSU (4 MAKS TEMSİLCİ, seed=48) ===")
    print(df_fn.to_string(index=False))

    # Şekil 3 yeniden çizim (düzeltilmiş 10 tohum tablosundan)
    mah_order = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
    rep_order = ["medyan", "P90", "maks"]
    t0_vals = sorted(df_can_all["t0_min"].unique())
    fig, axes = plt.subplots(2, len(t0_vals), figsize=(15, 9), dpi=200, sharex=True)
    x = np.arange(len(mah_order))
    w = 0.25
    for c_idx, t0 in enumerate(t0_vals):
        sub_t = df_can_all[df_can_all["t0_min"] == t0]
        ax_top, ax_bot = axes[0, c_idx], axes[1, c_idx]
        for r_idx, rep in enumerate(rep_order):
            pos = x + (r_idx - 1) * w
            a_m, b_m, c_m, ab_m, ab_lo, ab_hi, tot_lo, tot_hi = [], [], [], [], [], [], [], []
            for mah in mah_order:
                g = sub_t[(sub_t["mahalle"] == mah) & (sub_t["temsilci_tip"] == rep)]
                a_m.append(float(g["A_toplam"].median()))
                b_m.append(float(g["B"].median()))
                c_m.append(float(g["C_sinif"].median()))
                ab_s = g["A_toplam"] + g["B"]
                tot_lo.append(max(0.0, float(ab_s.median() - ab_s.min())))
                tot_hi.append(max(0.0, float(ab_s.max() - ab_s.median())))
                m_ab = float(g["AB_nufus_pct"].median())
                ab_m.append(m_ab)
                ab_lo.append(max(0.0, m_ab - float(g["AB_nufus_pct"].min())))
                ab_hi.append(max(0.0, float(g["AB_nufus_pct"].max() - m_ab)))
            a_m, b_m, c_m = np.array(a_m), np.array(b_m), np.array(c_m)
            ax_top.bar(pos, a_m, w, color="#222222", edgecolor="white", lw=0.4, label="A (başlangıç/sıra)" if (c_idx == 0 and r_idx == 0) else None)
            ax_top.bar(pos, b_m, w, bottom=a_m, color="#9467bd", edgecolor="white", lw=0.4, label="B (yolda yakalandı)" if (c_idx == 0 and r_idx == 0) else None)
            ax_top.bar(pos, c_m, w, bottom=a_m + b_m, color="#2ca02c", edgecolor="white", lw=0.4, alpha=0.85, label="C (çıktı)" if (c_idx == 0 and r_idx == 0) else None)
            ax_top.errorbar(pos, a_m + b_m, yerr=[tot_lo, tot_hi], fmt="none", ecolor="#d62728", elinewidth=1.3, capsize=2.5, zorder=5, label="A+B tohum min–maks" if (c_idx == 0 and r_idx == 0) else None)
            rep_cols = {"medyan": "#6baed6", "P90": "#fd8d3c", "maks": "#de2d26"}
            ax_bot.bar(pos, ab_m, w, color=rep_cols[rep], edgecolor="white", lw=0.4, label=f"{rep} temsilci" if c_idx == 0 else None)
            ax_bot.errorbar(pos, ab_m, yerr=[ab_lo, ab_hi], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=2.5, zorder=5)
        ax_top.set_title(f"t0 = {int(t0)} dk", fontsize=11, fontweight="bold")
        ax_top.grid(axis="y", alpha=0.3)
        ax_bot.grid(axis="y", alpha=0.3)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(mah_order, fontsize=9.5)
        if c_idx == 0:
            ax_top.set_ylabel("Araç Sayısı (Medyan, 10 Tohum)", fontsize=10)
            ax_bot.set_ylabel("AB Nüfus % (0-araçlı binalar dahil)", fontsize=10)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    axes[1, 0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Mahalle × Senaryo (Tek Tanım Tablosu): A/B/C Araç Dağılımı ve AB Nüfus % (10 Tohum Min–Maks)", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "fig3_sumo_mahalle_senaryo_abc.png", dpi=200)
    plt.close(fig)

    # Şekil 4 yeniden çizim (yalnızca Zafer & Kaynaklar, yığma P90 yok)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=200)
    labels = list(fig4_box.keys())
    bp = ax1.boxplot([fig4_box[k] for k in labels], tick_labels=labels, patch_artist=True, showfliers=True, flierprops={"marker": ".", "markersize": 4, "alpha": 0.45})
    for patch, col in zip(bp["boxes"], ["#e6550d", "#3182bd"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax1.axhline(0, color="#555555", ls="--", lw=0.9)
    ax1.set_ylabel("Toplam Gecikme: Kalabalık − Serbest Akış (dk)", fontsize=10)
    ax1.set_title("Zafer ve Kaynaklar Maks: Aynı Rotalı Toplam Gecikme\n(Not: Yakaköy ve Yıldızlar karşılaştırılamaz — çıkarıldı)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)

    x_lbls = [f"{r.mahalle}\n({r.temsilci_tip}, {r.run_id})" for r in df_sr.itertuples(index=False)]
    x4 = np.arange(len(x_lbls))
    a_p = df_sr["taban_p50"].values
    b_p = df_sr["uzama_p50"].values
    c_p = df_sr["kuyruk_yeniden_yonlenme_p50"].values
    ax2.bar(x4, a_p, 0.5, color="#4daf4a", label="(a) Taban serbest akış")
    ax2.bar(x4, b_p, 0.5, bottom=a_p, color="#ff7f00", label="(b) Yangın yol uzaması")
    ax2.bar(x4, c_p, 0.5, bottom=a_p + b_p, color="#e41a1c", label="(c) Kuyruk ve kalabalık kaynaklı yeniden yönlenme")
    ax2.set_xticks(x4)
    ax2.set_xticklabels(x_lbls, fontsize=8.5)
    ax2.set_ylabel("Medyan (P50) Süre / Gecikme Bileşeni (dk)", fontsize=10)
    ax2.set_title("Zafer ve Kaynaklar: 3 Parçalı Gecikme Ayrıştırması (P50)\n(Aynı rotalı araçlar, t0=45 dk, tohum=48)", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_sumo_gecikme_kutu_ve_3parca.png", dpi=200)
    plt.close(fig)

    # Şekil 2 yeniden çizim (renk skalasına göre boyalı işaretler + çakışmasız numaralar)
    sub2 = pd.read_csv(TAB_DIR / "sumo_darbogaz_top15_kenar.csv")
    ac_b = area_cache["buca"]
    eg_b = ac_b["edges_gdf"]
    kk_b = ac_b["hdf"][ac_b["hdf"]["mahalle"] == "Kaynaklar"]
    node_xy_b = {int(r.osmid): (float(r.geometry.x), float(r.geometry.y)) for r in ac_b["nodes_gdf"].itertuples(index=False)}
    kk_xys = np.array([node_xy_b[int(sn)] for sn in kk_b["snap_node"] if int(sn) in node_xy_b])
    xmin, xmax = float(kk_xys[:, 0].min()) - 1200.0, float(kk_xys[:, 0].max()) + 1200.0
    ymin, ymax = float(kk_xys[:, 1].min()) - 1200.0, float(kk_xys[:, 1].max()) + 1200.0

    fig, ax = plt.subplots(figsize=(10.5, 9), dpi=200)
    eg_b.cx[xmin:xmax, ymin:ymax].plot(ax=ax, color="#b8b8b8", lw=0.8, zorder=1)
    uv_to_sira = {ac_b["eid_to_uv"][r.eid]: (r.sira, r.maks_arac_medyan) for r in sub2.itertuples(index=False) if r.eid in ac_b["eid_to_uv"]}
    top_rows = [(sira, er.geometry, ma) for er in eg_b.itertuples(index=False) if (int(er.u), int(er.v)) in uv_to_sira for sira, ma in [uv_to_sira[(int(er.u), int(er.v))]]]
    top_gdf = gpd.GeoDataFrame(top_rows, columns=["sira", "geometry", "ma"], crs=eg_b.crs).sort_values("sira")
    norm = colors.Normalize(vmin=float(top_gdf["ma"].min()), vmax=float(top_gdf["ma"].max()))
    cmap = plt.colormaps["YlOrRd"]
    top_gdf.plot(ax=ax, column="ma", cmap=cmap, norm=norm, lw=3.6, legend=True, legend_kwds={"label": "Maksimum Araç Sayısı (10 Tohum Medyanı)", "shrink": 0.75}, zorder=3)

    placed = []
    for r in top_gdf.itertuples(index=False):
        cx, cy = r.geometry.centroid.x, r.geometry.centroid.y
        lx, ly = cx, cy
        for dx, dy in [(0, 0), (90, 90), (-90, 90), (90, -90), (-90, -90), (150, 0), (-150, 0), (0, 150), (0, -150)]:
            cand_x, cand_y = cx + dx, cy + dy
            if all((cand_x - px) ** 2 + (cand_y - py) ** 2 > 110 ** 2 for px, py in placed):
                lx, ly = cand_x, cand_y
                break
        placed.append((lx, ly))
        rgba = cmap(norm(r.ma))
        txt_col = "white" if norm(r.ma) > 0.55 else "#111111"
        if (lx, ly) != (cx, cy):
            ax.plot([cx, lx], [cy, ly], color="#333333", lw=0.7, zorder=4)
        ax.text(lx, ly, str(r.sira), fontsize=8.5, fontweight="bold", color=txt_col,
                bbox=dict(boxstyle="circle,pad=0.24", fc=rgba, ec="#222222", lw=0.7), ha="center", va="center", zorder=6)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Kaynaklar Darboğaz Haritası: En Yüksek Araç/Kuyruk Yüküne Sahip İlk 15 Kenar\n(Renk skalası maks. araç sayısına göre, çakışmasız etiketler)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_sumo_darbogaz_top15_harita.png", dpi=200)
    plt.close(fig)

    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t_start:.2f} sn")


if __name__ == "__main__":
    main()
