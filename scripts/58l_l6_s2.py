"""GOREV 58 (4. kisim devam) - L6 (_s2, i_hemen, step-length = 1.0):
  1) Kaynaklar S2 yolu acik/kapali testi (2 x 3 x 3 x 10 = 180 kosu) -> sumo_kaynaklar_s2_ozet_s2.csv
  2) Yayilmis cikis + yangin (4 mah x maks/P90 x 3 t_base x 2 mod x 10 = 480 kosu) -> sumo_yayilmis_cikis_s2.csv
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime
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
CELL_DIR = TAB_DIR / "g58_s2_l6_cells"
CELL_DIR.mkdir(parents=True, exist_ok=True)
SUMO_EXE = Path(sys.executable).parent / "sumo.exe"

_spec58j = importlib.util.spec_from_file_location("m58j", ROOT / "scripts" / "58j_l3_s2.py")
m58j = importlib.util.module_from_spec(_spec58j)
assert _spec58j.loader is not None
_spec58j.loader.exec_module(m58j)

_spec46 = importlib.util.spec_from_file_location("m46", ROOT / "scripts" / "46_sumo_gecikme_duzeltme_ve_yayilmis.py")
m46 = importlib.util.module_from_spec(_spec46)
assert _spec46.loader is not None
_spec46.loader.exec_module(m46)


def worker_s2_road(task: dict) -> dict:
    s2_durum = task["s2_durum"]
    mode_id = task["cikis_modu"]
    ppv = float(task["ppv"])
    seed = int(task["seed"])
    port = int(task["port"])
    gm = m58j._WORKER_GM["buca"]
    tag = f"l6s2_{s2_durum}_{mode_id}_p{int(ppv*10)}_s{seed}"
    rou_xml = CELL_DIR / f"{tag}.rou.xml"
    stat_xml = CELL_DIR / f"{tag}_stat.xml"
    coll_xml = CELL_DIR / f"{tag}_coll.xml"
    trip_xml = CELL_DIR / f"{tag}_trip.xml"
    err_log = CELL_DIR / f"{tag}_err.log"

    kk_rows = task["kk_rows"]
    paths = task["paths"]
    s2_eids = task["s2_eids"]
    pops = np.array([r[1] for r in kk_rows], dtype=float)
    rng = np.random.default_rng(seed)
    alloc = m46.allocate_vehicles(pops, ppv, rng)
    n_tot_alloc = int(np.sum(alloc))
    departs = m46.sample_offsets_sec(mode_id, n_tot_alloc, rng)

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    veh_items, d_idx, n_zero = [], 0, 0
    for (sn, _), n_veh in zip(kk_rows, alloc):
        if n_veh <= 0:
            continue
        p = paths.get(sn)
        if not p or len(p) <= 1:
            n_zero += int(n_veh)
            d_idx += int(n_veh)
            continue
        eids = [gm["uv_to_eid"][(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in gm["uv_to_eid"]]
        if not eids:
            n_zero += int(n_veh)
            d_idx += int(n_veh)
            continue
        for _ in range(int(n_veh)):
            veh_items.append((float(departs[d_idx]), eids))
            d_idx += 1

    veh_items.sort(key=lambda x: x[0])
    for i, (dep_s, eids) in enumerate(veh_items, start=1):
        veh = ET.SubElement(r_root, "vehicle", id=f"k_{i}", type="car", depart=f"{dep_s:.1f}", departLane="best")
        ET.SubElement(veh, "route", edges=" ".join(eids))
    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

    watch_eids = sorted({e for _, es in veh_items for e in es})
    max_net_halt, arrived, stuck = 0, 0, 0
    if veh_items:
        traci.start([
            str(SUMO_EXE), "-n", gm["net_xml"], "-r", str(rou_xml),
            "--begin", "0", "--step-length", "1.0",
            "--collision.action", "warn",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "30",
            "--seed", str(seed), "--time-to-teleport", "-1",
            "--statistic-output", str(stat_xml),
            "--collision-output", str(coll_xml),
            "--tripinfo-output", str(trip_xml),
            "--error-log", str(err_log),
            "--no-step-log", "true",
        ], port=port)
        if s2_durum == "kapali":
            for eid in s2_eids:
                traci.edge.setDisallowed(eid, ["passenger"])
        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                if traci.simulation.getTime() > 18000.0:
                    stuck = len(traci.vehicle.getIDList())
                    break
                traci.simulationStep()
                tn = traci.simulation.getTime()
                arrived += len(traci.simulation.getArrivedIDList())
                if int(round(tn)) % 5 == 0 and watch_eids:
                    nh = sum(traci.edge.getLastStepHaltingNumber(e) for e in watch_eids)
                    if nh > max_net_halt:
                        max_net_halt = nh
        finally:
            traci.close()

    nr_n = 0
    if err_log.exists():
        nr_v = set()
        for line in err_log.read_text(encoding="utf-8", errors="replace").splitlines():
            if "No route" in line or "no route" in line or "not allowed on destination" in line:
                m_v = re.search(r"Vehicle '([^']+)'", line)
                if m_v:
                    nr_v.add(m_v.group(1))
        nr_n = len(nr_v)
        err_log.unlink(missing_ok=True)
    n_tele = n_coll = 0
    if stat_xml.exists():
        st = ET.parse(stat_xml).getroot()
        tl = st.find("teleports")
        if tl is not None:
            n_tele = int(tl.attrib.get("total", "0"))
        sf = st.find("safety")
        if sf is not None:
            n_coll = int(sf.attrib.get("collisions", "0"))
    durs, tloss, wtime, ddelay, arrs = [0.0] * n_zero, [], [], [], []
    if trip_xml.exists():
        for ti in ET.parse(trip_xml).getroot().findall("tripinfo"):
            durs.append(float(ti.attrib.get("duration", "0")) / 60.0)
            tloss.append(float(ti.attrib.get("timeLoss", "0")) / 60.0)
            wtime.append(float(ti.attrib.get("waitingTime", "0")) / 60.0)
            ddelay.append(float(ti.attrib.get("departDelay", "0")) / 60.0)
            arrs.append(float(ti.attrib.get("arrival", "0")) / 60.0)
    for p_rm in [rou_xml, stat_xml, coll_xml, trip_xml]:
        p_rm.unlink(missing_ok=True)

    return {
        "s2_durum": s2_durum, "cikis_modu": mode_id, "ppv": ppv, "seed": seed,
        "durum": "gecerli" if (n_coll == 0 and n_tele == 0 and nr_n == 0) else "gecersiz",
        "carpisma": n_coll, "isinlanma": n_tele, "no_route_uyarisi_arac": nr_n,
        "arac_sayisi": n_tot_alloc, "cikan_arac": arrived, "sikisan_arac": stuck,
        "dusen": max(0, len(veh_items) - arrived - stuck),
        "bireysel_p50_dk": float(np.median(durs)) if durs else np.nan,
        "bireysel_p90_dk": float(np.percentile(durs, 90)) if durs else np.nan,
        "timeLoss_p50_dk": float(np.median(tloss)) if tloss else np.nan,
        "timeLoss_p90_dk": float(np.percentile(tloss, 90)) if tloss else np.nan,
        "waitingTime_p50_dk": float(np.median(wtime)) if wtime else np.nan,
        "waitingTime_p90_dk": float(np.percentile(wtime, 90)) if wtime else np.nan,
        "departDelay_p50_dk": float(np.median(ddelay)) if ddelay else np.nan,
        "departDelay_p90_dk": float(np.percentile(ddelay, 90)) if ddelay else np.nan,
        "t95_cikis_dk": float(np.percentile(arrs, 95)) if arrs else np.nan,
        "maks_ag_kuyruk_arac": int(max_net_halt), "maks_ag_kuyruk_m": float(max_net_halt * 7.0),
    }


def worker_stag_s2(task: dict) -> dict:
    area = task["area"]
    gm = m58j._WORKER_GM[area]
    mah = task["mahalle"]
    rep_tip = task["temsilci_tip"]
    mode_id = task["cikis_modu"]
    t_base_min = float(task["t_base_min"])
    t_begin_s = int(t_base_min * 60.0)
    seed = int(task["seed"])
    port = int(task["port"])
    tag = f"l6st_{mah[:2]}_{rep_tip}_{mode_id}_t{int(t_base_min)}_s{seed}"
    rou_xml = CELL_DIR / f"{tag}.rou.xml"
    stat_xml = CELL_DIR / f"{tag}_stat.xml"
    coll_xml = CELL_DIR / f"{tag}_coll.xml"
    trip_xml = CELL_DIR / f"{tag}_trip.xml"
    err_log = CELL_DIR / f"{tag}_err.log"

    mah_rows = task["mah_rows"]
    pops = np.array([r[1] for r in mah_rows], dtype=float)
    tot_pop = float(np.sum(pops))
    ppv = 2.5
    rng = np.random.default_rng(seed)
    alloc = m46.allocate_vehicles(pops, ppv, rng)
    n_tot_alloc = int(np.sum(alloc))
    offsets_s = m46.sample_offsets_sec(mode_id, n_tot_alloc, rng)
    paths_bins = task["paths_bins"]
    e2c = task["eid_to_close_s"]

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    n_A, pop_A, n_C_zero, veh_items, d_idx = 0, 0.0, 0, [], 0
    for (sn, pop_b), n_veh in zip(mah_rows, alloc):
        if n_veh <= 0:
            b0 = int(round(t_base_min / 5.0) * 5)
            p0 = paths_bins[b0].get(sn)
            is_A0 = (p0 is None)
            if not is_A0 and len(p0) > 1:
                e0 = [gm["uv_to_eid"][(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in gm["uv_to_eid"]]
                if e0 and e2c.get(e0[0], 1e18) <= t_base_min * 60.0:
                    is_A0 = True
            if is_A0:
                pop_A += pop_b
            continue
        pop_v = pop_b / float(n_veh)
        for _ in range(int(n_veh)):
            dep_s = t_base_min * 60.0 + float(offsets_s[d_idx])
            d_idx += 1
            bin_m = int(min(120, max(0, round((dep_s / 60.0) / 5.0) * 5)))
            p_open = paths_bins[bin_m].get(sn)
            if p_open is None:
                n_A += 1
                pop_A += pop_v
                continue
            if len(p_open) <= 1:
                n_C_zero += 1
                continue
            eids = [gm["uv_to_eid"][(a, b)] for a, b in zip(reversed(p_open[1:]), reversed(p_open[:-1])) if (a, b) in gm["uv_to_eid"]]
            if not eids:
                n_C_zero += 1
                continue
            if e2c.get(eids[0], 1e18) <= dep_s:
                n_A += 1
                pop_A += pop_v
                continue
            veh_items.append((dep_s, pop_v, eids))

    veh_items.sort(key=lambda x: x[0])
    veh_pop, veh_dest, veh_init_dest = {}, {}, {}
    watch_eids_set = set()
    for i, (dep_s, pop_v, eids) in enumerate(veh_items, start=1):
        vn = f"v_{i}"
        veh_pop[vn] = pop_v
        veh_dest[vn] = eids[-1]
        veh_init_dest[vn] = eids[-1]
        watch_eids_set.update(eids)
        veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{dep_s:.1f}", departLane="best")
        ET.SubElement(veh, "route", edges=" ".join(eids))
    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

    cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
    cp, closed_eids = 0, set()
    Dr_open = gm["D_rev"].copy()
    eid_to_uv, uv_to_eid, sinks = gm["eid_to_uv"], gm["uv_to_eid"], gm["sinks"]

    def close_g(eid: str):
        uv = eid_to_uv.get(eid)
        if uv and Dr_open.has_edge(uv[1], uv[0]):
            Dr_open.remove_edge(uv[1], uv[0])

    caught, mahsur, stuck, arrived_ids, changed_dest = set(), set(), set(), set(), set()
    watch_eids = sorted(watch_eids_set)
    max_halt = 0

    if veh_items:
        traci.start([
            str(SUMO_EXE), "-n", gm["net_xml"], "-r", str(rou_xml),
            "--begin", str(t_begin_s), "--step-length", "1.0",
            "--collision.action", "warn", "--device.rerouting.probability", "0.0",
            "--seed", str(seed), "--ignore-route-errors", "true", "--time-to-teleport", "-1",
            "--statistic-output", str(stat_xml), "--collision-output", str(coll_xml),
            "--tripinfo-output", str(trip_xml), "--error-log", str(err_log), "--no-step-log", "true",
        ], port=port)
        while cp < len(cs) and cs[cp][0] <= t_begin_s:
            eid = cs[cp][1]
            if eid not in closed_eids:
                traci.edge.setDisallowed(eid, ["passenger"])
                closed_eids.add(eid)
                close_g(eid)
            cp += 1
        _, open_paths = nx.multi_source_dijkstra(Dr_open, sinks, weight="travel_time_s")
        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                tc = traci.simulation.getTime()
                if tc > t_begin_s + 18000.0:
                    stuck.update(traci.vehicle.getIDList())
                    break
                newly_closed = False
                while cp < len(cs) and cs[cp][0] <= tc:
                    eid = cs[cp][1]
                    if eid not in closed_eids:
                        for cv in traci.edge.getLastStepVehicleIDs(eid):
                            if cv not in caught and cv not in mahsur:
                                caught.add(cv)
                                traci.vehicle.remove(cv)
                        traci.edge.setDisallowed(eid, ["passenger"])
                        closed_eids.add(eid)
                        close_g(eid)
                        newly_closed = True
                    cp += 1
                if newly_closed:
                    _, open_paths = nx.multi_source_dijkstra(Dr_open, sinks, weight="travel_time_s")
                act = traci.vehicle.getIDList()
                if act and (newly_closed or int(round(tc)) % 15 == 0):
                    for v_id in list(act):
                        if v_id in caught or v_id in mahsur:
                            continue
                        r_id = traci.vehicle.getRoadID(v_id)
                        if not r_id or r_id.startswith(":"):
                            continue
                        if r_id in closed_eids:
                            caught.add(v_id)
                            traci.vehicle.remove(v_id)
                            continue
                        rt = traci.vehicle.getRoute(v_id)
                        ri = traci.vehicle.getRouteIndex(v_id)
                        if veh_dest.get(v_id, "") in closed_eids or any(e in closed_eids for e in rt[max(0, ri):]):
                            uv = eid_to_uv.get(r_id)
                            if uv is None or uv[1] in sinks:
                                continue
                            p = open_paths.get(uv[1])
                            if not p or len(p) <= 1:
                                mahsur.add(v_id)
                                traci.vehicle.remove(v_id)
                                continue
                            tail = [uv_to_eid[(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in uv_to_eid]
                            if not tail or any(e in closed_eids for e in tail):
                                mahsur.add(v_id)
                                traci.vehicle.remove(v_id)
                                continue
                            try:
                                traci.vehicle.setRoute(v_id, [r_id] + tail)
                            except Exception:
                                try:
                                    fr = traci.simulation.findRoute(r_id, tail[-1], vType="car")
                                    if not fr.edges or any(e in closed_eids for e in fr.edges):
                                        mahsur.add(v_id)
                                        traci.vehicle.remove(v_id)
                                        continue
                                    traci.vehicle.setRoute(v_id, list(fr.edges))
                                except Exception:
                                    mahsur.add(v_id)
                                    traci.vehicle.remove(v_id)
                                    continue
                            veh_dest[v_id] = tail[-1]
                            if tail[-1] != veh_init_dest.get(v_id):
                                changed_dest.add(v_id)
                traci.simulationStep()
                tn = traci.simulation.getTime()
                arrived_ids.update(traci.simulation.getArrivedIDList())
                if int(round(tn)) % 5 == 0 and watch_eids:
                    nh = sum(traci.edge.getLastStepHaltingNumber(e) for e in watch_eids)
                    if nh > max_halt:
                        max_halt = nh
                act2 = traci.vehicle.getIDList()
                if act2 and (tn - t_begin_s) > 3600.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act2[:10]):
                    stuck.update(act2)
                    break
                elif not act2 and traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

    nr_n = 0
    if err_log.exists():
        nr_v = set()
        for line in err_log.read_text(encoding="utf-8", errors="replace").splitlines():
            if "No route" in line or "no route" in line or "not allowed on destination" in line:
                m_v = re.search(r"Vehicle '([^']+)'", line)
                if m_v:
                    nr_v.add(m_v.group(1))
        nr_n = len(nr_v)
        err_log.unlink(missing_ok=True)
    n_tele = n_coll = 0
    if stat_xml.exists():
        st = ET.parse(stat_xml).getroot()
        tl = st.find("teleports")
        if tl is not None:
            n_tele = int(tl.attrib.get("total", "0"))
        sf = st.find("safety")
        if sf is not None:
            n_coll = int(sf.attrib.get("collisions", "0"))
    durs, tloss, wtime, ddelay, arrs = [0.0] * n_C_zero, [], [], [], []
    if trip_xml.exists():
        for ti in ET.parse(trip_xml).getroot().findall("tripinfo"):
            durs.append(float(ti.attrib.get("duration", "0")) / 60.0)
            tloss.append(float(ti.attrib.get("timeLoss", "0")) / 60.0)
            wtime.append(float(ti.attrib.get("waitingTime", "0")) / 60.0)
            ddelay.append(float(ti.attrib.get("departDelay", "0")) / 60.0)
            arrs.append((float(ti.attrib.get("arrival", "0")) - t_begin_s) / 60.0)
    for p_rm in [rou_xml, stat_xml, coll_xml, trip_xml]:
        p_rm.unlink(missing_ok=True)

    arrived = len(arrived_ids)
    b_set = caught | stuck
    mahsur_only = mahsur - b_set - arrived_ids
    n_dropped = max(0, len(veh_items) - arrived - len(b_set) - len(mahsur_only))
    cikamayan = n_A + n_dropped + len(b_set) + len(mahsur_only)
    pop_B = sum(veh_pop[v] for v in b_set)
    pop_mah = sum(veh_pop[v] for v in mahsur_only)
    tot_v = cikamayan + arrived + n_C_zero
    return {
        "mahalle": mah, "temsilci_tip": rep_tip, "run_id": task["run_id"], "point_id": task["point_id"],
        "cikis_modu": mode_id, "t_base_min": int(t_base_min), "seed": seed,
        "durum": "gecerli" if (n_coll == 0 and n_tele == 0 and nr_n == 0) else "gecersiz",
        "carpisma": n_coll, "isinlanma": n_tele, "no_route_uyarisi_arac": nr_n,
        "cikis_degistiren_arac": len(changed_dest),
        "toplam_arac": tot_v, "A_init": n_A, "dusen": n_dropped, "B": len(b_set), "mahsur": len(mahsur_only),
        "cikamayan": cikamayan, "C_sinif": arrived + n_C_zero, "cikan_arac": arrived,
        "AB_nufus_pct": 100.0 * (pop_A + n_dropped * ppv + pop_B + pop_mah) / tot_pop if tot_pop else 0.0,
        "ff48_nufus_pct": float(task["ff48_nufus_pct"]),
        "bireysel_p50_dk": float(np.median(durs)) if durs else np.nan,
        "bireysel_p90_dk": float(np.percentile(durs, 90)) if durs else np.nan,
        "timeLoss_p50_dk": float(np.median(tloss)) if tloss else np.nan,
        "timeLoss_p90_dk": float(np.percentile(tloss, 90)) if tloss else np.nan,
        "waitingTime_p50_dk": float(np.median(wtime)) if wtime else np.nan,
        "waitingTime_p90_dk": float(np.percentile(wtime, 90)) if wtime else np.nan,
        "departDelay_p50_dk": float(np.median(ddelay)) if ddelay else np.nan,
        "departDelay_p90_dk": float(np.percentile(ddelay, 90)) if ddelay else np.nan,
        "t95_cikis_dk": float(np.percentile(arrs, 95)) if arrs else np.nan,
        "maks_kuyruk_arac": int(max_halt),
    }


def init_w(areas: list[str]) -> None:
    m58j._init_worker(areas)


def main() -> None:
    t0_w = time.perf_counter()
    # 1) L6a: Kaynaklar S2 yolu acik/kapali
    gm_b = m58j.build_base_graph_maps("buca")
    hdf_b, _ = m58j.m26.build_area_household_routes("buca")
    kk_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in hdf_b[hdf_b["mahalle"] == "Kaynaklar"].itertuples(index=False)]
    s2_df = pd.read_csv(TAB_DIR / "kaynaklar_cikis_yolu_kenarlar.csv")
    s2_eids = set()
    Dr_s2 = gm_b["D_rev"].copy()
    for r in s2_df.itertuples(index=False):
        u, v = int(r.u), int(r.v)
        if Dr_s2.has_edge(v, u):
            Dr_s2.remove_edge(v, u)
        if Dr_s2.has_edge(u, v):
            Dr_s2.remove_edge(u, v)
        for a, b in [(u, v), (v, u)]:
            eid = gm_b["uv_to_eid"].get((a, b))
            if eid:
                s2_eids.add(eid)
    _, paths_open = nx.multi_source_dijkstra(gm_b["D_rev"], gm_b["sinks"], weight="travel_time_s")
    _, paths_closed = nx.multi_source_dijkstra(Dr_s2, gm_b["sinks"], weight="travel_time_s")

    s2_csv = CELL_DIR / "l6a_kaynaklar_s2_tohumlar_s2.csv"
    if s2_csv.exists():
        df_s2_raw = pd.read_csv(s2_csv)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] SKIP L6a: zaten tam ({len(df_s2_raw)})", flush=True)
    else:
        s2_tasks = []
        for s2_durum in ["acik", "kapali"]:
            paths = paths_open if s2_durum == "acik" else paths_closed
            for mode_id in ["a_eszamanli", "b_uniform_0_45", "c_normal_40_20_ABD"]:
                for ppv in [2.0, 2.5, 3.0]:
                    for seed in range(42, 52):
                        s2_tasks.append({
                            "s2_durum": s2_durum, "cikis_modu": mode_id, "ppv": ppv, "seed": seed,
                            "port": 47000 + (len(s2_tasks) % 500),
                            "kk_rows": kk_rows, "paths": paths, "s2_eids": s2_eids,
                        })
        print(f"[{datetime.now().strftime('%H:%M:%S')}] START L6a Kaynaklar S2: {len(s2_tasks)} kosu...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=6, initializer=init_w, initargs=(["buca"],)) as ex:
            df_s2_raw = pd.DataFrame(list(ex.map(worker_s2_road, s2_tasks)))
        df_s2_raw.to_csv(s2_csv, index=False)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] DONE L6a: gecersiz={int((df_s2_raw['durum']=='gecersiz').sum())}/{len(df_s2_raw)}", flush=True)

    g1 = df_s2_raw.groupby(["s2_durum", "cikis_modu", "ppv"], sort=False)
    s2_oz = g1[["arac_sayisi", "cikan_arac", "sikisan_arac", "dusen", "bireysel_p50_dk", "bireysel_p90_dk", "timeLoss_p50_dk", "timeLoss_p90_dk", "waitingTime_p50_dk", "waitingTime_p90_dk", "departDelay_p50_dk", "departDelay_p90_dk", "t95_cikis_dk", "maks_ag_kuyruk_arac", "maks_ag_kuyruk_m"]].median().reset_index()
    s2_oz["carpisma_sum"] = g1["carpisma"].sum().values
    s2_oz["isinlanma_sum"] = g1["isinlanma"].sum().values
    s2_oz["no_route_sum"] = g1["no_route_uyarisi_arac"].sum().values
    s2_oz["gecersiz_kosu"] = g1["durum"].apply(lambda s: int((s == "gecersiz").sum())).values
    s2_oz.to_csv(TAB_DIR / "sumo_kaynaklar_s2_ozet_s2.csv", index=False)

    # 2) L6b_stag: Yayilmis cikis + yangin
    st_csv = CELL_DIR / "l6b_yayilmis_tohumlar_s2.csv"
    if st_csv.exists():
        df_st_raw = pd.read_csv(st_csv)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] SKIP L6b_stag: zaten tam ({len(df_st_raw)})", flush=True)
    else:
        mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
        ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")
        area_cache = {a: {"ctx": m58j.m22.prepare_area_context(a), "gm": m58j.build_base_graph_maps(a), "hdf": m58j.m26.build_area_household_routes(a)[0]} for a in ["buca", "bornova_yakakoy"]}
        csr_cache, stag_tasks = {}, []
        for mah in ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]:
            sub = mat_f[mat_f["mahalle"] == mah].copy()
            area = str(sub["area"].iloc[0])
            ac = area_cache[area]
            mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
            mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]
            scored, vmap_by_rid = [], {}
            for row in sub.itertuples(index=False):
                ck = (area, row.period, row.wind_source, row.fuel_set, row.moisture_level)
                if ck not in csr_cache:
                    rcfg = row._asdict()
                    rcfg["forest_waf"] = 1.00
                    csr_cache[ck], _, _, _, _ = m58j.m22.build_spread_and_csr_graph(ac["ctx"], rcfg)
                rows_n, cols_n = ac["ctx"]["shape"]
                ir = ign_f.loc[row.point_id]
                t_arr = dijkstra(csgraph=csr_cache[ck], directed=True, indices=[int(ir["row"]) * cols_n + int(ir["col"])], min_only=True).reshape((rows_n, cols_n)) / 1.5
                vmap_k = {}
                for u, v, _, _, _, _, in_grid, bufs in ac["ctx"]["egress_pix"][row.fuel_set]:
                    if not in_grid:
                        continue
                    v30, _ = m58j.m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
                    if math.isfinite(v30):
                        vmap_k[(int(u), int(v))] = min(vmap_k.get((int(u), int(v)), 1e18), v30)
                p45, _ = m46.eval_48_at_time(ac["gm"]["D"], ac["gm"]["D_rev"], ac["gm"]["sinks"], mah_df, vmap_k, 45.0)
                vmap_by_rid[row.run_id] = (vmap_k, row.point_id)
                scored.append((p45, row.run_id, row.point_id))
            vals = np.array([s[0] for s in scored])
            for rep_tip, (_, rid, pid) in [("maks", scored[int(np.argmax(vals))]), ("P90", scored[int(np.argmin(np.abs(vals - float(np.percentile(vals, 90)))))])]:
                vmap_k, _ = vmap_by_rid[rid]
                pb = m46.build_paths_bins(ac["gm"]["D"], ac["gm"]["D_rev"], ac["gm"]["sinks"], vmap_k)
                e2c = {}
                for (u, v), vt in vmap_k.items():
                    for a, b in [(u, v), (v, u)]:
                        eid = ac["gm"]["uv_to_eid"].get((a, b))
                        if eid:
                            e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)
                for tu in [0.0, 15.0, 30.0]:
                    p48_u, _ = m46.eval_48_at_time(ac["gm"]["D"], ac["gm"]["D_rev"], ac["gm"]["sinks"], mah_df, vmap_k, tu)
                    for mode_id in ["b_uniform_0_45", "c_normal_40_20_ABD"]:
                        for seed in range(42, 52):
                            stag_tasks.append({
                                "area": area, "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "point_id": pid,
                                "cikis_modu": mode_id, "t_base_min": tu, "seed": seed,
                                "port": 48000 + (len(stag_tasks) % 600),
                                "mah_rows": mah_rows, "paths_bins": pb, "eid_to_close_s": e2c, "ff48_nufus_pct": p48_u,
                            })
        print(f"[{datetime.now().strftime('%H:%M:%S')}] START L6b_stag: {len(stag_tasks)} kosu...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=6, initializer=init_w, initargs=(["buca", "bornova_yakakoy"],)) as ex:
            df_st_raw = pd.DataFrame(list(ex.map(worker_stag_s2, stag_tasks)))
        df_st_raw.to_csv(st_csv, index=False)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] DONE L6b_stag: gecersiz={int((df_st_raw['durum']=='gecersiz').sum())}/{len(df_st_raw)}", flush=True)

    g2 = df_st_raw.groupby(["mahalle", "temsilci_tip", "run_id", "point_id", "cikis_modu", "t_base_min"], sort=False)
    st_oz = g2[["toplam_arac", "A_init", "dusen", "B", "mahsur", "cikamayan", "C_sinif", "cikan_arac", "AB_nufus_pct", "ff48_nufus_pct", "cikis_degistiren_arac", "bireysel_p50_dk", "bireysel_p90_dk", "timeLoss_p50_dk", "timeLoss_p90_dk", "waitingTime_p50_dk", "waitingTime_p90_dk", "departDelay_p50_dk", "departDelay_p90_dk", "t95_cikis_dk", "maks_kuyruk_arac"]].median().reset_index()
    st_oz["carpisma_sum"] = g2["carpisma"].sum().values
    st_oz["isinlanma_sum"] = g2["isinlanma"].sum().values
    st_oz["no_route_sum"] = g2["no_route_uyarisi_arac"].sum().values
    st_oz["gecersiz_kosu"] = g2["durum"].apply(lambda s: int((s == "gecersiz").sum())).values
    st_oz.to_csv(TAB_DIR / "sumo_yayilmis_cikis_s2.csv", index=False)
    print(f"\n=== L6 _s2 TAMAMLANDI ({time.perf_counter()-t0_w:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
