"""GOREV 58 (2. kisim) - L6 (_s1, step-length = 1.0):
L1'de etkilenen Ek R sonuclarindan ikisinin yenilenmesi:
  1) Kaynaklar yolu acik/kapali testi (43_sumo_kaynaklar_s2_testi.py karsiligi: 2 x 3 x 3 x 10 = 180 kosu)
     -> outputs/tables/sumo_kaynaklar_s2_ozet_s1.csv
  2) Yayilmis cikis + yangin karsilastirmasi (46_sumo_gecikme_duzeltme_ve_yayilmis.py karsiligi: 4 mah x maks/P90 x 3 t_base x 2 mod x 10 = 480 kosu)
     -> outputs/tables/sumo_yayilmis_cikis_s1.csv

Ortak kurallar:
  - --step-length 1.0, --no-warnings kaldirildi, --collision.action warn
  - --statistic-output, --collision-output, --tripinfo-output, --error-log (temp, silinir)
  - Carpisma veya isinlanma > 0 -> durum="gecersiz"
  - dusen ayri sinif (A_init veya B'ye eklenmez)
  - tripinfo'dan timeLoss, waitingTime, departDelay (P50/P90) ve t95_cikis_dk
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import math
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
CELL_DIR = TAB_DIR / "g58_l6_cells"
CELL_DIR.mkdir(parents=True, exist_ok=True)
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

_spec46 = importlib.util.spec_from_file_location("m46", ROOT / "scripts" / "46_sumo_gecikme_duzeltme_ve_yayilmis.py")
m46 = importlib.util.module_from_spec(_spec46)
assert _spec46.loader is not None
_spec46.loader.exec_module(m46)


def worker_s2(task: dict) -> dict:
    s2_durum = task["s2_durum"]
    mode_id = task["cikis_modu"]
    ppv = float(task["ppv"])
    seed = int(task["seed"])
    port = int(task["port"])
    net_xml = Path(task["net_xml"])
    tag = f"l6s2_{s2_durum}_{mode_id}_p{int(ppv*10)}_s{seed}"
    rou_xml = CELL_DIR / f"{tag}.rou.xml"
    stat_xml = CELL_DIR / f"{tag}_stat.xml"
    coll_xml = CELL_DIR / f"{tag}_coll.xml"
    trip_xml = CELL_DIR / f"{tag}_trip.xml"
    err_log = CELL_DIR / f"{tag}_err.log"

    kk_rows = task["kk_rows"]
    paths = task["paths"]
    uv_to_eid = task["uv_to_eid"]
    s2_eids = task["s2_eids"]
    pops = np.array([r[1] for r in kk_rows], dtype=float)

    rng = np.random.default_rng(seed)
    alloc = m46.allocate_vehicles(pops, ppv, rng)
    n_tot_alloc = int(np.sum(alloc))
    departs = m46.sample_offsets_sec(mode_id, n_tot_alloc, rng)

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    veh_items = []
    d_idx = 0
    n_zero = 0
    for (sn, _), n_veh in zip(kk_rows, alloc):
        if n_veh <= 0:
            continue
        p = paths.get(sn)
        if not p or len(p) <= 1:
            n_zero += int(n_veh)
            d_idx += int(n_veh)
            continue
        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in uv_to_eid]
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
    max_net_halt = 0
    arrived = 0
    stuck = 0

    if veh_items:
        traci.start([
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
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
                tc = traci.simulation.getTime()
                if tc > 18000.0:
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

    for p_rm in [rou_xml, stat_xml, coll_xml, trip_xml, err_log]:
        p_rm.unlink(missing_ok=True)

    return {
        "s2_durum": s2_durum, "cikis_modu": mode_id, "ppv": ppv, "seed": seed,
        "durum": "gecerli" if (n_coll == 0 and n_tele == 0) else "gecersiz",
        "carpisma": n_coll, "isinlanma": n_tele,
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
        "maks_ag_kuyruk_arac": int(max_net_halt),
        "maks_ag_kuyruk_m": float(max_net_halt * 7.0),
    }


def worker_stag(task: dict) -> dict:
    mah = task["mahalle"]
    rep_tip = task["temsilci_tip"]
    mode_id = task["cikis_modu"]
    t_base_min = float(task["t_base_min"])
    t_begin_s = int(t_base_min * 60.0)
    seed = int(task["seed"])
    port = int(task["port"])
    net_xml = Path(task["net_xml"])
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
    uv_to_eid = task["uv_to_eid"]
    eid_to_close_s = task["eid_to_close_s"]

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    n_A = 0
    pop_A = 0.0
    n_C_zero = 0
    veh_items = []
    watch_eids_set: set[str] = set()
    d_idx = 0

    for (sn, pop_b), n_veh in zip(mah_rows, alloc):
        if n_veh <= 0:
            b0 = int(round(t_base_min / 5.0) * 5)
            p0 = paths_bins[b0].get(sn)
            is_A0 = (p0 is None)
            if not is_A0 and len(p0) > 1:
                e0 = [uv_to_eid[(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in uv_to_eid]
                if e0 and eid_to_close_s.get(e0[0], 1e18) <= t_base_min * 60.0:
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
            eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p_open[1:]), reversed(p_open[:-1])) if (a, b) in uv_to_eid]
            if not eids:
                n_C_zero += 1
                continue
            if eid_to_close_s.get(eids[0], 1e18) <= dep_s:
                n_A += 1
                pop_A += pop_v
                continue
            watch_eids_set.update(eids)
            veh_items.append((dep_s, pop_v, eids))

    veh_items.sort(key=lambda x: x[0])
    veh_pop = {}
    for i, (dep_s, pop_v, eids) in enumerate(veh_items, start=1):
        vn = f"v_{i}"
        veh_pop[vn] = pop_v
        veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{dep_s:.1f}", departLane="best")
        ET.SubElement(veh, "route", edges=" ".join(eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    close_schedule = sorted([(tc, eid) for eid, tc in eid_to_close_s.items()], key=lambda x: x[0])
    c_ptr = 0
    closed_eids: set[str] = set()
    caught, stuck = set(), set()
    arrived = 0
    watch_eids = sorted(watch_eids_set)
    max_halt = 0

    if veh_items:
        traci.start([
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
            "--begin", str(t_begin_s), "--step-length", "1.0",
            "--collision.action", "warn",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--seed", str(seed), "--ignore-route-errors", "true",
            "--time-to-teleport", "-1",
            "--statistic-output", str(stat_xml),
            "--collision-output", str(coll_xml),
            "--tripinfo-output", str(trip_xml),
            "--error-log", str(err_log),
            "--no-step-log", "true",
        ], port=port)
        while c_ptr < len(close_schedule) and close_schedule[c_ptr][0] <= t_begin_s:
            _, eid = close_schedule[c_ptr]
            traci.edge.setDisallowed(eid, ["passenger"])
            closed_eids.add(eid)
            c_ptr += 1
        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                tc = traci.simulation.getTime()
                if tc > t_begin_s + 18000.0:
                    stuck.update(traci.vehicle.getIDList())
                    break
                while c_ptr < len(close_schedule) and close_schedule[c_ptr][0] <= tc:
                    _, eid = close_schedule[c_ptr]
                    if eid not in closed_eids:
                        for cv in traci.edge.getLastStepVehicleIDs(eid):
                            if cv not in caught:
                                caught.add(cv)
                                traci.vehicle.remove(cv)
                        traci.edge.setDisallowed(eid, ["passenger"])
                        closed_eids.add(eid)
                    c_ptr += 1
                traci.simulationStep()
                tn = traci.simulation.getTime()
                arrived += len(traci.simulation.getArrivedIDList())
                if int(round(tn)) % 5 == 0 and watch_eids:
                    nh = sum(traci.edge.getLastStepHaltingNumber(e) for e in watch_eids)
                    if nh > max_halt:
                        max_halt = nh
                act = traci.vehicle.getIDList()
                if act and (tn - t_begin_s) > 3600.0:
                    if all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                        stuck.update(act)
                        break
                elif not act and traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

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

    for p_rm in [rou_xml, stat_xml, coll_xml, trip_xml, err_log]:
        p_rm.unlink(missing_ok=True)

    b_set = caught | stuck
    n_dropped = max(0, len(veh_items) - arrived - len(b_set))
    pop_B = sum(veh_pop[v] for v in b_set)
    pop_drop = n_dropped * ppv
    n_C_tot = arrived + n_C_zero
    tot_v = n_A + n_dropped + len(b_set) + n_C_tot
    return {
        "mahalle": mah, "temsilci_tip": rep_tip, "run_id": task["run_id"], "point_id": task["point_id"],
        "cikis_modu": mode_id, "t_base_min": int(t_base_min), "seed": seed,
        "durum": "gecerli" if (n_coll == 0 and n_tele == 0) else "gecersiz",
        "carpisma": n_coll, "isinlanma": n_tele,
        "toplam_arac": tot_v, "A_init": n_A, "dusen": n_dropped, "B": len(b_set),
        "C_sinif": n_C_tot, "cikan_arac": arrived,
        "AB_arac_pct": 100.0 * (n_A + n_dropped + len(b_set)) / tot_v if tot_v else 0.0,
        "AB_nufus_pct": 100.0 * (pop_A + pop_drop + pop_B) / tot_pop if tot_pop else 0.0,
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


def main() -> None:
    t0_w = time.perf_counter()

    # 1) Kaynaklar S2 yolu acik/kapali testi
    G_b, sinks_b = m27._prepare_graph_and_sinks("buca")
    D_b = m27._build_simple_digraph(G_b)
    D_rev_b = D_b.reverse(copy=False)
    hdf_b, _ = m26.build_area_household_routes("buca")
    kk_df = hdf_b[hdf_b["mahalle"] == "Kaynaklar"].copy().reset_index(drop=True)
    kk_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in kk_df.itertuples(index=False)]

    edg_tree_b = ET.parse(SUMO_DIR / "buca.edg.xml")
    uv_to_eid_b = {}
    for el in edg_tree_b.getroot().findall("edge"):
        uv_to_eid_b.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), el.attrib["id"])

    s2_df = pd.read_csv(TAB_DIR / "kaynaklar_cikis_yolu_kenarlar.csv")
    s2_eids: set[str] = set()
    D_rev_s2 = D_rev_b.copy()
    for r in s2_df.itertuples(index=False):
        u, v = int(r.u), int(r.v)
        if D_rev_s2.has_edge(v, u):
            D_rev_s2.remove_edge(v, u)
        if D_rev_s2.has_edge(u, v):
            D_rev_s2.remove_edge(u, v)
        for a, b in [(u, v), (v, u)]:
            eid = uv_to_eid_b.get((a, b))
            if eid:
                s2_eids.add(eid)

    _, paths_open = nx.multi_source_dijkstra(D_rev_b, sinks_b, weight="travel_time_s")
    _, paths_closed = nx.multi_source_dijkstra(D_rev_s2, sinks_b, weight="travel_time_s")

    s2_tasks = []
    for s2_durum in ["acik", "kapali"]:
        paths = paths_open if s2_durum == "acik" else paths_closed
        for mode_id in ["a_eszamanli", "b_uniform_0_45", "c_normal_40_20_ABD"]:
            for ppv in [2.0, 2.5, 3.0]:
                for seed in range(42, 52):
                    s2_tasks.append({
                        "s2_durum": s2_durum, "cikis_modu": mode_id, "ppv": ppv, "seed": seed,
                        "port": 47000 + (len(s2_tasks) % 500),
                        "net_xml": str(SUMO_DIR / "buca.net.xml"),
                        "kk_rows": kk_rows, "paths": paths, "uv_to_eid": uv_to_eid_b, "s2_eids": s2_eids,
                    })

    print(f"[{datetime.now().strftime('%H:%M:%S')}] L6a Kaynaklar S2: {len(s2_tasks)} kosu (6 isci)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        s2_res = list(ex.map(worker_s2, s2_tasks))
    df_s2_raw = pd.DataFrame(s2_res)
    df_s2_raw.to_csv(CELL_DIR / "l6a_kaynaklar_s2_tohumlar_s1.csv", index=False)
    s2_oz = df_s2_raw.groupby(["s2_durum", "cikis_modu", "ppv"], sort=False).agg({
        "arac_sayisi": "median", "cikan_arac": "median", "sikisan_arac": "median", "dusen": "median",
        "bireysel_p50_dk": "median", "bireysel_p90_dk": "median",
        "timeLoss_p50_dk": "median", "timeLoss_p90_dk": "median",
        "waitingTime_p50_dk": "median", "waitingTime_p90_dk": "median",
        "departDelay_p50_dk": "median", "departDelay_p90_dk": "median",
        "t95_cikis_dk": "median", "maks_ag_kuyruk_arac": "median", "maks_ag_kuyruk_m": "median",
        "carpisma": "sum", "isinlanma": "sum",
    }).reset_index()
    s2_oz["gecersiz_kosu"] = df_s2_raw.groupby(["s2_durum", "cikis_modu", "ppv"], sort=False)["durum"].apply(lambda s: int((s == "gecersiz").sum())).values
    s2_oz.to_csv(TAB_DIR / "sumo_kaynaklar_s2_ozet_s1.csv", index=False)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] DONE L6a: gecersiz={int((df_s2_raw['durum']=='gecersiz').sum())}/{len(df_s2_raw)}", flush=True)

    # 2) Yayilmis cikis + yangin (46'daki 8 temsilci maks/P90 x 3 t_base x 2 mod x 10 seed = 480 kosu)
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")
    area_cache = {}
    for area in ["buca", "bornova_yakakoy"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        hdf, _ = m26.build_area_household_routes(area)
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eid = {}
        for el in edg_tree.getroot().findall("edge"):
            uv_to_eid.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), el.attrib["id"])
        area_cache[area] = {"ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "hdf": hdf, "uv_to_eid": uv_to_eid, "net_xml": SUMO_DIR / f"{area}.net.xml"}

    csr_cache = {}
    stag_tasks = []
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
                csr_cache[ck], _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rcfg)
            rows, cols = ac["ctx"]["shape"]
            ir = ign_f.loc[row.point_id]
            ign_node = int(ir["row"]) * cols + int(ir["col"])
            t_arr = dijkstra(csgraph=csr_cache[ck], directed=True, indices=[ign_node], min_only=True).reshape((rows, cols)) / 1.5
            vmap_k = {}
            for u, v, _, _, _, _, in_grid, bufs in ac["ctx"]["egress_pix"][row.fuel_set]:
                if not in_grid:
                    continue
                v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
                if math.isfinite(v30):
                    vmap_k[(int(u), int(v))] = min(vmap_k.get((int(u), int(v)), 1e18), v30)
            p45, _ = m46.eval_48_at_time(ac["D"], ac["D_rev"], ac["sinks"], mah_df, vmap_k, 45.0)
            vmap_by_rid[row.run_id] = (vmap_k, row.point_id)
            scored.append((p45, row.run_id, row.point_id))

        vals = np.array([s[0] for s in scored])
        picks = [
            ("maks", scored[int(np.argmax(vals))]),
            ("P90", scored[int(np.argmin(np.abs(vals - float(np.percentile(vals, 90)))))]),
        ]
        for rep_tip, (_, rid, pid) in picks:
            vmap_k, _ = vmap_by_rid[rid]
            pb = m46.build_paths_bins(ac["D"], ac["D_rev"], ac["sinks"], vmap_k)
            e2c = {}
            for (u, v), vt in vmap_k.items():
                for a, b in [(u, v), (v, u)]:
                    eid = ac["uv_to_eid"].get((a, b))
                    if eid:
                        e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)
            for tu in [0.0, 15.0, 30.0]:
                p48_u, _ = m46.eval_48_at_time(ac["D"], ac["D_rev"], ac["sinks"], mah_df, vmap_k, tu)
                for mode_id in ["b_uniform_0_45", "c_normal_40_20_ABD"]:
                    for seed in range(42, 52):
                        stag_tasks.append({
                            "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "point_id": pid,
                            "cikis_modu": mode_id, "t_base_min": tu, "seed": seed,
                            "port": 48000 + (len(stag_tasks) % 600),
                            "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "paths_bins": pb,
                            "uv_to_eid": ac["uv_to_eid"], "eid_to_close_s": e2c, "ff48_nufus_pct": p48_u,
                        })

    print(f"[{datetime.now().strftime('%H:%M:%S')}] L6b Yayilmis cikis + yangin: {len(stag_tasks)} kosu (6 isci)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        stag_res = list(ex.map(worker_stag, stag_tasks))
    df_st_raw = pd.DataFrame(stag_res)
    df_st_raw.to_csv(CELL_DIR / "l6b_yayilmis_tohumlar_s1.csv", index=False)
    st_oz = df_st_raw.groupby(["mahalle", "temsilci_tip", "run_id", "point_id", "cikis_modu", "t_base_min"], sort=False).agg({
        "toplam_arac": "median", "A_init": "median", "dusen": "median", "B": "median", "C_sinif": "median", "cikan_arac": "median",
        "AB_arac_pct": "median", "AB_nufus_pct": "median", "ff48_nufus_pct": "median",
        "bireysel_p50_dk": "median", "bireysel_p90_dk": "median",
        "timeLoss_p50_dk": "median", "timeLoss_p90_dk": "median",
        "waitingTime_p50_dk": "median", "waitingTime_p90_dk": "median",
        "departDelay_p50_dk": "median", "departDelay_p90_dk": "median",
        "t95_cikis_dk": "median", "maks_kuyruk_arac": "median",
        "carpisma": "sum", "isinlanma": "sum",
    }).reset_index()
    st_oz["gecersiz_kosu"] = df_st_raw.groupby(["mahalle", "temsilci_tip", "run_id", "point_id", "cikis_modu", "t_base_min"], sort=False)["durum"].apply(lambda s: int((s == "gecersiz").sum())).values
    st_oz.to_csv(TAB_DIR / "sumo_yayilmis_cikis_s1.csv", index=False)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] DONE L6b: gecersiz={int((df_st_raw['durum']=='gecersiz').sum())}/{len(df_st_raw)}", flush=True)
    print(f"\n=== L6 _s1 TAMAMLANDI ({time.perf_counter()-t0_w:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
