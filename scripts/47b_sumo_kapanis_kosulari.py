"""4.10-Kapanış Adım 2 (Maddeler 1, 2, 3, 4):
1) B>0 mutabakatı: Kaynaklar maks (F360) ve Yakaköy maks (F086), t0=45, rerouting ON vs OFF -> sumo_b_mutabakat_x.csv
2) Eşit ortalamalı karşılaştırma: Yıldızlar maks (F232) ve Kaynaklar maks (F360), (a) t0=37.5 vs (b) 15+U(0,45) ve (a) t0=55 vs (c) 15+N(40,20) -> sumo_esit_ortalama_x.csv
3) Gecikme referansı: boş yol referansını --device.rerouting.probability 1.0 --device.rerouting.period 15 ile yeniden koş, 12 satırı (t0=45) güncelle -> sumo_olcekleme_12_reroute_x.csv
4) Işıklı ve ışıksız S2 tablosunu düzeltilmiş koşularla (all_sinks & E3_SINKS, acik/kapali, (a)/(b), ppv=2.5, 10 tohum) yeniden üret -> sumo_s2_isikli_vs_isiksiz_x.csv
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import math
import subprocess
import sys
import time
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

_spec21 = importlib.util.spec_from_file_location("v2", ROOT / "scripts" / "21_mtt_izgara_ve_atesleme_v2.py")
v2 = importlib.util.module_from_spec(_spec21)
assert _spec21.loader is not None
_spec21.loader.exec_module(v2)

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


def sample_offsets_sec(mode: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if mode == "a_eszamanli":
        return np.zeros(n, dtype=float)
    if mode == "b_uniform_0_45":
        return rng.uniform(0.0, 45.0 * 60.0, size=n)
    if mode == "c_normal_40_20_ABD":
        out = np.empty(n, dtype=float)
        filled = 0
        while filled < n:
            cand = rng.normal(40.0, 20.0, size=(n - filled) * 2)
            cand = cand[(cand >= 0.0) & (cand <= 80.0)]
            take = min(len(cand), n - filled)
            out[filled : filled + take] = cand[:take] * 60.0
            filled += take
        return out
    raise ValueError(mode)


def get_empty_road_times_reroute(
    mah_df: pd.DataFrame,
    paths: dict,
    uv_to_eid: dict[tuple[int, int], str],
    net_xml: Path,
    tag: str,
) -> dict[int, float]:
    """Boş yol referansı: kalabalık koşuyla aynı ayarlar + --device.rerouting.probability 1.0."""
    rou_xml = SUMO_DIR / f"emp_rr_{tag}.rou.xml"
    trip_xml = SUMO_DIR / f"emp_rr_{tag}_trip.xml"
    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    sns = sorted(set(mah_df["snap_node"].astype(int)))
    sn_zero = set()
    vid_to_sn = {}
    vid = 0
    for sn in sns:
        p = paths.get(sn)
        if not p or len(p) <= 1:
            sn_zero.add(sn)
            continue
        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in uv_to_eid]
        if not eids:
            sn_zero.add(sn)
            continue
        vid += 1
        vname = f"er_{vid}"
        vid_to_sn[vname] = sn
        veh = ET.SubElement(r_root, "vehicle", id=vname, type="car", depart=str((vid - 1) * 1000), departLane="best")
        ET.SubElement(veh, "route", edges=" ".join(eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    out = {sn: 0.0 for sn in sn_zero}
    if vid > 0:
        subprocess.run(
            [
                str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
                "--step-length", "5.0",
                "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
                "--tripinfo-output", str(trip_xml),
                "--no-warnings", "true", "--no-step-log", "true",
            ],
            capture_output=True, text=True, check=True,
        )
        for el in ET.parse(trip_xml).getroot().findall("tripinfo"):
            out[vid_to_sn[el.attrib["id"]]] = float(el.attrib["duration"]) / 60.0
    rou_xml.unlink(missing_ok=True)
    trip_xml.unlink(missing_ok=True)
    return out


def build_paths_bins(D: nx.DiGraph, D_rev: nx.DiGraph, sinks: set[int], vmap_k: dict[tuple[int, int], float]) -> dict[int, dict[int, list[int]]]:
    vmap_bi = dict(vmap_k)
    for (u, v), vt in list(vmap_k.items()):
        if D.has_edge(v, u):
            vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)
    cache: dict[frozenset, dict[int, list[int]]] = {}
    bins: dict[int, dict[int, list[int]]] = {}
    for bm in range(0, 125, 5):
        closed = frozenset(uv for uv, vt in vmap_bi.items() if vt <= float(bm) and D.has_edge(uv[0], uv[1]))
        if closed not in cache:
            if not closed:
                _, paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
            else:
                Dr = D_rev.copy()
                for u, v in closed:
                    if Dr.has_edge(v, u):
                        Dr.remove_edge(v, u)
                _, paths = nx.multi_source_dijkstra(Dr, sinks, weight="travel_time_s")
            cache[closed] = paths
        bins[bm] = cache[closed]
    return bins


def worker_fire(task: dict) -> dict:
    kind = task["kind"]
    mah = task["mahalle"]
    rid = task["run_id"]
    mode_id = task["cikis_modu"]
    t_base = float(task["t_base_min"])
    seed = int(task["seed"])
    reroute_prob = float(task["reroute_prob"])
    net_xml = Path(task["net_xml"])
    rou_xml = SUMO_DIR / f"kx_{kind}_{rid}_{mode_id}_t{int(t_base*10)}_r{int(reroute_prob)}_s{seed}.rou.xml"

    mah_rows = task["mah_rows"]  # (snap_node, pop_area_bina, is_48_enroute_cut)
    pops = np.array([r[1] for r in mah_rows], dtype=float)
    tot_pop = float(np.sum(pops))
    ppv = 2.5

    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, ppv, rng)
    n_tot_alloc = int(np.sum(alloc))
    offsets_s = sample_offsets_sec(mode_id, n_tot_alloc, rng)

    paths_bins = task["paths_bins"]
    uv_to_eid = task["uv_to_eid"]
    eid_to_close_s = task["eid_to_close_s"]
    emp_sn_times = task["emp_sn_times"]

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    n_A = 0
    pop_A = 0.0
    n_C_zero = 0
    durs_C = []
    delays_C = []
    veh_items = []
    d_idx = 0

    cut48_A = 0
    cut48_entered_ids: set[str] = set()
    cut48_total_vehs = 0

    for (sn, pop_b, is_cut48), n_veh in zip(mah_rows, alloc):
        if n_veh <= 0:
            b0 = int(min(120, max(0, round(t_base / 5.0) * 5)))
            p0 = paths_bins[b0].get(sn)
            is_A0 = (p0 is None)
            if not is_A0 and len(p0) > 1:
                e0 = [uv_to_eid[(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in uv_to_eid]
                if e0 and eid_to_close_s.get(e0[0], 1e18) <= t_base * 60.0:
                    is_A0 = True
            if is_A0:
                pop_A += pop_b
            continue

        pop_v = pop_b / float(n_veh)
        for _ in range(int(n_veh)):
            if is_cut48:
                cut48_total_vehs += 1
            dep_s = t_base * 60.0 + float(offsets_s[d_idx])
            d_idx += 1
            bin_m = int(min(120, max(0, round((dep_s / 60.0) / 5.0) * 5)))
            p_open = paths_bins[bin_m].get(sn)
            if p_open is None:
                n_A += 1
                pop_A += pop_v
                if is_cut48:
                    cut48_A += 1
                continue
            if len(p_open) <= 1:
                n_C_zero += 1
                durs_C.append(0.0)
                delays_C.append(0.0)
                continue
            eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p_open[1:]), reversed(p_open[:-1])) if (a, b) in uv_to_eid]
            if not eids:
                n_C_zero += 1
                durs_C.append(0.0)
                delays_C.append(0.0)
                continue
            if eid_to_close_s.get(eids[0], 1e18) <= dep_s:
                n_A += 1
                pop_A += pop_v
                if is_cut48:
                    cut48_A += 1
                continue
            veh_items.append((dep_s, pop_v, emp_sn_times.get(sn, 0.0), eids, is_cut48))

    veh_items.sort(key=lambda x: x[0])
    veh_meta: dict[str, tuple[float, float, float]] = {}
    for i, (dep_s, pop_v, emp_dk, eids, is_cut48) in enumerate(veh_items, start=1):
        vn = f"v_{i}"
        veh_meta[vn] = (dep_s, pop_v, emp_dk)
        if is_cut48:
            cut48_entered_ids.add(vn)
        veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{dep_s:.1f}", departLane="best")
        ET.SubElement(veh, "route", edges=" ".join(eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    close_schedule = sorted([(tc, eid) for eid, tc in eid_to_close_s.items()], key=lambda x: x[0])
    c_ptr = 0
    closed_eids: set[str] = set()
    caught_vehs: set[str] = set()
    stuck_vehs: set[str] = set()
    arrived_ids: set[str] = set()
    t_begin_s = int(t_base * 60.0)

    if veh_items:
        traci.start([
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
            "--begin", str(t_begin_s), "--step-length", "5.0",
            "--device.rerouting.probability", f"{reroute_prob:.1f}", "--device.rerouting.period", "15",
            "--seed", str(seed), "--ignore-route-errors", "true",
            "--time-to-teleport", "-1", "--no-warnings", "true", "--no-step-log", "true",
        ])
        while c_ptr < len(close_schedule) and close_schedule[c_ptr][0] <= t_begin_s:
            _, eid = close_schedule[c_ptr]
            traci.edge.setDisallowed(eid, ["passenger"])
            closed_eids.add(eid)
            c_ptr += 1

        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                t_cur = traci.simulation.getTime()
                if t_cur > t_begin_s + 18000.0:
                    stuck_vehs.update(traci.vehicle.getIDList())
                    break
                while c_ptr < len(close_schedule) and close_schedule[c_ptr][0] <= t_cur:
                    _, eid = close_schedule[c_ptr]
                    if eid not in closed_eids:
                        for cv in traci.edge.getLastStepVehicleIDs(eid):
                            if cv not in caught_vehs:
                                caught_vehs.add(cv)
                                traci.vehicle.remove(cv)
                        traci.edge.setDisallowed(eid, ["passenger"])
                        closed_eids.add(eid)
                    c_ptr += 1
                traci.simulationStep()
                t_now = traci.simulation.getTime()
                for av in traci.simulation.getArrivedIDList():
                    arrived_ids.add(av)
                    dep_s, _, emp_dk = veh_meta[av]
                    dur_dk = (t_now - dep_s) / 60.0
                    durs_C.append(dur_dk)
                    delays_C.append(dur_dk - emp_dk)
                act = traci.vehicle.getIDList()
                if act and (t_now - t_begin_s) > 3600.0:
                    if all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                        stuck_vehs.update(act)
                        break
                if not act and traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

    rou_xml.unlink(missing_ok=True)

    b_set = caught_vehs | stuck_vehs
    n_entered = len(veh_meta)
    n_dropped = max(0, n_entered - len(arrived_ids) - len(b_set))
    n_A_tot = n_A + n_dropped
    n_B_tot = len(b_set)
    n_C_tot = len(arrived_ids) + n_C_zero
    tot_v = n_A_tot + n_B_tot + n_C_tot
    pop_B = sum(veh_meta[v][1] for v in b_set)
    if n_dropped > 0:
        pop_A += n_dropped * ppv

    cut48_C = len(cut48_entered_ids & arrived_ids)
    cut48_B = len(cut48_entered_ids & b_set)
    cut48_drop = max(0, len(cut48_entered_ids) - cut48_C - cut48_B)

    return {
        "kind": kind, "mahalle": mah, "temsilci_tip": task["temsilci_tip"], "run_id": rid,
        "point_id": task["point_id"], "cikis_modu": mode_id, "t_base_min": t_base,
        "reroute_prob": reroute_prob, "seed": seed,
        "toplam_arac": tot_v, "A_arac": n_A_tot, "B_arac": n_B_tot, "C_arac": n_C_tot,
        "AB_nufus_pct": 100.0 * (pop_A + pop_B) / tot_pop if tot_pop else 0.0,
        "ff48_nufus_pct": task["ff48_nufus_pct"],
        "cut48_arac_toplam": cut48_total_vehs,
        "cut48_C_cikti": cut48_C,
        "cut48_B_yakalandi": cut48_B,
        "cut48_A_sinifi": cut48_A + cut48_drop,
        "gecikme_p50_dk": float(np.median(delays_C)) if delays_C else np.nan,
        "gecikme_p90_dk": float(np.percentile(delays_C, 90)) if delays_C else np.nan,
        "gecikme_maks_dk": float(np.max(delays_C)) if delays_C else np.nan,
    }


def worker_s2(task: dict) -> dict:
    ag = task["ag"]
    sink_name = task["sink_kumesi"]
    s2_durum = task["s2_durum"]
    mode_id = task["cikis_modu"]
    seed = int(task["seed"])
    net_xml = Path(task["net_xml"])
    rou_xml = SUMO_DIR / f"s2x_{ag}_{sink_name}_{s2_durum}_{mode_id}_s{seed}.rou.xml"

    kk_rows = task["kk_rows"]
    pops = np.array([r[1] for r in kk_rows], dtype=float)
    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, 2.5, rng)
    n_tot = int(np.sum(alloc))
    departs = sample_offsets_sec(mode_id, n_tot, rng)

    paths = task["paths"]
    uv_to_eid = task["uv_to_eid"]
    s2_eids = task["s2_eids"]

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    veh_items = []
    d_idx = 0
    n_A = 0
    n_zero = 0
    watch_eids_set = set()
    for (sn, _), nv in zip(kk_rows, alloc):
        if nv <= 0:
            continue
        p = paths.get(sn)
        if p is None:
            n_A += int(nv)
            d_idx += int(nv)
            continue
        if len(p) <= 1:
            n_zero += int(nv)
            d_idx += int(nv)
            continue
        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in uv_to_eid]
        if not eids:
            n_zero += int(nv)
            d_idx += int(nv)
            continue
        watch_eids_set.update(eids)
        for _ in range(int(nv)):
            veh_items.append((float(departs[d_idx]), eids))
            d_idx += 1

    veh_items.sort(key=lambda x: x[0])
    dep_map = {}
    for i, (dep_s, eids) in enumerate(veh_items, start=1):
        vn = f"s_{i}"
        dep_map[vn] = dep_s
        veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{dep_s:.1f}", departLane="best")
        ET.SubElement(veh, "route", edges=" ".join(eids))
    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

    traci.start([
        str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
        "--begin", "0", "--step-length", "5.0",
        "--device.rerouting.probability", "1.0", "--device.rerouting.period", "30",
        "--seed", str(seed), "--time-to-teleport", "-1",
        "--no-warnings", "true", "--no-step-log", "true",
    ])
    if s2_durum == "kapali":
        for eid in s2_eids:
            traci.edge.setDisallowed(eid, ["passenger"])

    watch_eids = sorted(watch_eids_set)
    max_halt = 0
    durs_dk = [0.0] * n_zero
    arr_s = []
    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            if traci.simulation.getTime() > 18000.0:
                break
            traci.simulationStep()
            t_now = traci.simulation.getTime()
            for av in traci.simulation.getArrivedIDList():
                arr_s.append(t_now)
                durs_dk.append((t_now - dep_map[av]) / 60.0)
            if watch_eids:
                nh = sum(traci.edge.getLastStepHaltingNumber(e) for e in watch_eids)
                if nh > max_halt:
                    max_halt = nh
    finally:
        traci.close()
    rou_xml.unlink(missing_ok=True)
    tamam_dk = (max(arr_s) - min(dep_map.values())) / 60.0 if arr_s and dep_map else 0.0
    return {
        "ag": ag, "sink_kumesi": sink_name, "s2_durum": s2_durum, "cikis_modu": mode_id, "seed": seed,
        "erisim_yok_arac": n_A, "bireysel_p50_dk": float(np.median(durs_dk)) if durs_dk else np.nan,
        "bireysel_p90_dk": float(np.percentile(durs_dk, 90)) if durs_dk else np.nan,
        "tamamlanma_dk": float(tamam_dk), "maks_ag_kuyruk_arac": int(max_halt),
    }


def main() -> None:
    t_start = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")

    area_cache = {}
    for area in ["buca", "bornova_yakakoy"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        _, base_paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
        hdf, _ = m26.build_area_household_routes(area)
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eid = {}
        for el in edg_tree.getroot().findall("edge"):
            uv_to_eid.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), el.attrib["id"])
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks,
            "base_paths": base_paths, "hdf": hdf, "uv_to_eid": uv_to_eid,
            "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    csr_cache = {}
    def get_vmap_and_48(row_dict, t_eval: float):
        area = str(row_dict["area"])
        ac = area_cache[area]
        ck = (area, row_dict["period"], row_dict["wind_source"], row_dict["fuel_set"], row_dict["moisture_level"])
        if ck not in csr_cache:
            rcfg = dict(row_dict)
            rcfg["forest_waf"] = 1.00
            csr_cache[ck], _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rcfg)
        csr_g = csr_cache[ck]
        rs, cs = ac["ctx"]["shape"]
        ir = ign_f.loc[row_dict["point_id"]]
        ign_node = int(ir["row"]) * cs + int(ir["col"])
        t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[ign_node], min_only=True).reshape((rs, cs)) / 1.5
        vmap_k = {}
        for u, v, _, _, _, _, in_grid, bufs in ac["ctx"]["egress_pix"][row_dict["fuel_set"]]:
            if not in_grid:
                continue
            v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
            if math.isfinite(v30):
                ui, vi = int(u), int(v)
                vmap_k[(ui, vi)] = min(vmap_k.get((ui, vi), 1e18), v30)
        vmap_bi = dict(vmap_k)
        for (u, v), vt in list(vmap_k.items()):
            if ac["D"].has_edge(v, u):
                vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)
        closed = {uv for uv, vt in vmap_bi.items() if vt <= t_eval and ac["D"].has_edge(uv[0], uv[1])}
        Dr = ac["D_rev"].copy()
        for u, v in closed:
            if Dr.has_edge(v, u):
                Dr.remove_edge(v, u)
        dists, paths = nx.multi_source_dijkstra(Dr, ac["sinks"], weight="travel_time_s")
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == row_dict["mahalle"]].copy().reset_index(drop=True)
        tot_pop = float(mah_df["pop_area_bina"].sum())
        fail_pop = 0.0
        cut48_sns = set()
        for sr in mah_df.itertuples(index=False):
            sn = int(sr.snap_node)
            if sn not in dists:
                fail_pop += float(sr.pop_area_bina)
            else:
                p = paths[sn]
                tc = t_eval
                for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                    tc += float(ac["D"][a][b]["travel_time_s"]) / 60.0
                    vt = vmap_bi.get((a, b))
                    if vt is not None and vt <= tc:
                        fail_pop += float(sr.pop_area_bina)
                        cut48_sns.add(sn)
                        break
        return vmap_k, 100.0 * fail_pop / tot_pop, cut48_sns

    # Rerouting açık boş yol referansları
    emp_rr_by_mah = {}
    for mah in ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]:
        area = "bornova_yakakoy" if mah == "Yakaköy" else "buca"
        ac = area_cache[area]
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        emp_rr_by_mah[mah] = get_empty_road_times_reroute(mah_df, ac["base_paths"], ac["uv_to_eid"], ac["net_xml"], mah)

    fire_tasks = []
    # 12 temsilci (t0=45) -> Madde 3, Madde 1 (F360, F086), Madde 2 (F232, F360)
    reps_12 = [
        ("Yakaköy", "maks", "F086"), ("Yakaköy", "P90", "F034"), ("Yakaköy", "medyan", "F009"),
        ("Zafer", "maks", "F132"), ("Zafer", "P90", "F129"), ("Zafer", "medyan", "F113"),
        ("Kaynaklar", "maks", "F360"), ("Kaynaklar", "P90", "F326"), ("Kaynaklar", "medyan", "F330"),
        ("Yıldızlar", "maks", "F232"), ("Yıldızlar", "P90", "F231"), ("Yıldızlar", "medyan", "F201"),
    ]
    for mah, rep_tip, rid in reps_12:
        rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
        area = str(rdict["area"])
        ac = area_cache[area]
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        vmap_k, p45, cut48_sns = get_vmap_and_48(rdict, 45.0)
        pb = build_paths_bins(ac["D"], ac["D_rev"], ac["sinks"], vmap_k)
        e2c = {}
        for (u, v), vt in vmap_k.items():
            for a, b in [(u, v), (v, u)]:
                eid = ac["uv_to_eid"].get((a, b))
                if eid:
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina), int(r.snap_node) in cut48_sns) for r in mah_df.itertuples(index=False)]

        # Madde 3 (12 satır, rerouting ON)
        for seed in range(42, 52):
            fire_tasks.append({
                "kind": "m3_12", "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "point_id": rdict["point_id"],
                "cikis_modu": "a_eszamanli", "t_base_min": 45.0, "reroute_prob": 1.0, "seed": seed,
                "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "paths_bins": pb,
                "uv_to_eid": ac["uv_to_eid"], "eid_to_close_s": e2c, "emp_sn_times": emp_rr_by_mah[mah],
                "ff48_nufus_pct": p45,
            })

        # Madde 1 (B>0 mutabakat: F360 ve F086, rerouting OFF ve ON)
        if rid in ("F360", "F086"):
            for rr in [1.0, 0.0]:
                for seed in range(42, 52):
                    fire_tasks.append({
                        "kind": "m1_bmut", "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "point_id": rdict["point_id"],
                        "cikis_modu": "a_eszamanli", "t_base_min": 45.0, "reroute_prob": rr, "seed": seed,
                        "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "paths_bins": pb,
                        "uv_to_eid": ac["uv_to_eid"], "eid_to_close_s": e2c, "emp_sn_times": emp_rr_by_mah[mah],
                        "ff48_nufus_pct": p45,
                    })

        # Madde 2 (Eşit ortalama: F232 ve F360)
        if rid in ("F232", "F360"):
            for mode_id, tb in [("a_eszamanli", 37.5), ("b_uniform_0_45", 15.0), ("a_eszamanli", 55.0), ("c_normal_40_20_ABD", 15.0)]:
                _, p48_t, _ = get_vmap_and_48(rdict, tb)
                for seed in range(42, 52):
                    fire_tasks.append({
                        "kind": "m2_eqm", "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "point_id": rdict["point_id"],
                        "cikis_modu": mode_id, "t_base_min": tb, "reroute_prob": 1.0, "seed": seed,
                        "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "paths_bins": pb,
                        "uv_to_eid": ac["uv_to_eid"], "eid_to_close_s": e2c, "emp_sn_times": emp_rr_by_mah[mah],
                        "ff48_nufus_pct": p48_t,
                    })

    # Madde 4 (Işıklı & ışıksız S2 tablosu)
    ac_b = area_cache["buca"]
    s2_df = pd.read_csv(TAB_DIR / "kaynaklar_cikis_yolu_kenarlar.csv")
    s2_eids = set()
    D_rev_s2 = ac_b["D_rev"].copy()
    for r in s2_df.itertuples(index=False):
        u, v = int(r.u), int(r.v)
        if D_rev_s2.has_edge(v, u):
            D_rev_s2.remove_edge(v, u)
        if D_rev_s2.has_edge(u, v):
            D_rev_s2.remove_edge(u, v)
        for a, b in [(u, v), (v, u)]:
            eid = ac_b["uv_to_eid"].get((a, b))
            if eid:
                s2_eids.add(eid)
    kk_df = ac_b["hdf"][ac_b["hdf"]["mahalle"] == "Kaynaklar"].copy().reset_index(drop=True)
    kk_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in kk_df.itertuples(index=False)]

    s2_tasks = []
    for ag, nxml in [("isiksiz", SUMO_DIR / "buca.net.xml"), ("isikli", SUMO_DIR / "buca_lights.net.xml")]:
        for sink_name, sinks in [("all_sinks", ac_b["sinks"]), ("E3_SINKS", v2.E3_SINKS)]:
            _, po = nx.multi_source_dijkstra(ac_b["D_rev"], sinks, weight="travel_time_s")
            _, pc = nx.multi_source_dijkstra(D_rev_s2, sinks, weight="travel_time_s")
            for s2_durum, paths in [("acik", po), ("kapali", pc)]:
                for mode_id in ["a_eszamanli", "b_uniform_0_45"]:
                    for seed in range(42, 52):
                        s2_tasks.append({
                            "ag": ag, "sink_kumesi": sink_name, "s2_durum": s2_durum,
                            "cikis_modu": mode_id, "seed": seed, "net_xml": str(nxml),
                            "kk_rows": kk_rows, "paths": paths,
                            "uv_to_eid": ac_b["uv_to_eid"], "s2_eids": s2_eids,
                        })

    print(f"Görevler: yangin={len(fire_tasks)}, s2={len(s2_tasks)} (6 paralel işçi)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        fire_res = list(ex.map(worker_fire, fire_tasks))
        s2_res = list(ex.map(worker_s2, s2_tasks))

    df_f = pd.DataFrame(fire_res)
    df_s2 = pd.DataFrame(s2_res)

    df_m1 = df_f[df_f["kind"] == "m1_bmut"].groupby(["mahalle", "run_id", "reroute_prob"]).median(numeric_only=True).reset_index()
    df_m2 = df_f[df_f["kind"] == "m2_eqm"].groupby(["mahalle", "run_id", "cikis_modu", "t_base_min"]).median(numeric_only=True).reset_index()
    df_m3 = df_f[df_f["kind"] == "m3_12"].groupby(["mahalle", "temsilci_tip", "run_id", "point_id"], sort=False).median(numeric_only=True).reset_index()
    df_m4 = df_s2.groupby(["sink_kumesi", "s2_durum", "cikis_modu", "ag"]).median(numeric_only=True).reset_index()

    df_m1.to_csv(TAB_DIR / "sumo_b_mutabakat_x.csv", index=False)
    df_m2.to_csv(TAB_DIR / "sumo_esit_ortalama_x.csv", index=False)
    df_m3.to_csv(TAB_DIR / "sumo_olcekleme_12_reroute_x.csv", index=False)
    df_m4.to_csv(TAB_DIR / "sumo_s2_isikli_vs_isiksiz_x.csv", index=False)

    print("\n=== 1) B>0 MUTABAKATI ===")
    print(df_m1[["mahalle", "run_id", "reroute_prob", "A_arac", "B_arac", "C_arac", "AB_nufus_pct", "ff48_nufus_pct", "cut48_arac_toplam", "cut48_C_cikti", "cut48_B_yakalandi", "cut48_A_sinifi"]].round(2).to_string(index=False))
    print("\n=== 2) EŞİT ORTALAMALI KARŞILAŞTIRMA ===")
    print(df_m2[["mahalle", "run_id", "cikis_modu", "t_base_min", "A_arac", "B_arac", "C_arac", "AB_nufus_pct"]].round(2).to_string(index=False))
    print("\n=== 3) REROUTING-EŞİTLİ BOŞ YOL GECİKMESİ (12 SATIR, t0=45) ===")
    print(df_m3[["mahalle", "temsilci_tip", "run_id", "gecikme_p50_dk", "gecikme_p90_dk", "gecikme_maks_dk"]].round(2).to_string(index=False))
    print("\n=== 4) IŞIKLI vs IŞIKSIZ S2 TABLOSU ===")
    print(df_m4[["sink_kumesi", "s2_durum", "cikis_modu", "ag", "erisim_yok_arac", "bireysel_p50_dk", "bireysel_p90_dk", "tamamlanma_dk", "maks_ag_kuyruk_arac"]].round(2).to_string(index=False))
    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t_start:.2f} sn")


if __name__ == "__main__":
    main()
