"""GOREV 58 (4. kisim devam) - L3 (_s2, i_hemen, step-length = 1.0):
Ortak kurallar:
  - Dinamik cikis degisimi (i_hemen): hedef veya kalan rota kapaninca mevcut cikis kumesindeki
    en yakin acik ve ulasilabilir cikisa yonlendirilir.
  - Hicbir acik cikisa ulasamayan arac "mahsur" sayilir (B'den ayri), yolu tikamaz.
  - Kapanan kenar uzerindeki arac B sayilir.
  - cikamayan = A_init + dusen + B + mahsur.
  - Gecerlilik: carpisma == 0 AND isinlanma == 0 AND no_route_uyarisi_arac == 0.
  - Hucre bazli CSV + kaldigi yerden devam (resume).
  - 6 paralel isci.

Kapsam:
  - L3a: 52b_s2 (12 temsilci x t0={30,45,60} x 10 tohum = 360 kosu) -> sumo_tek_tanim_tablosu_s2.csv
  - L3b: 54c_s2 (12 temsilci x t0=45 x K0/K1/K2 x 10 tohum = 360 kosu) -> sumo_cikis_dagitimi_duyarlilik_s2.csv
  - L3c: 55n_s2 (k in {1.5,3.0,4.5} x 12 temsilci x t0=45 x 10 tohum = 360 kosu) -> sumo_k_duyarlilik_tek_tanim_s2.csv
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
CELL_DIR = TAB_DIR / "g58_s2_l3_cells"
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


def build_base_graph_maps(area: str) -> dict:
    """Worker-pickleable minimal network maps (no GeoDataFrames)."""
    G, sinks = m27._prepare_graph_and_sinks(area)
    D = m27._build_simple_digraph(G)
    D_rev = D.reverse(copy=False)
    edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
    uv_to_eids, eid_to_uv = {}, {}
    for el in edg_tree.getroot().findall("edge"):
        u, v = int(el.attrib["from"]), int(el.attrib["to"])
        eid = el.attrib["id"]
        uv_to_eids.setdefault((u, v), []).append(eid)
        eid_to_uv[eid] = (u, v)
    eid_len = {}
    net_root = ET.parse(SUMO_DIR / f"{area}.net.xml").getroot()
    for el in net_root.findall("edge"):
        eid = el.attrib["id"]
        if eid.startswith(":"):
            continue
        lanes = el.findall("lane")
        if lanes:
            eid_len[eid] = float(lanes[0].attrib.get("length", "0.0"))
    return {
        "D": D, "D_rev": D_rev, "sinks": sinks,
        "uv_to_eid": {k: v[0] for k, v in uv_to_eids.items()},
        "uv_to_eids": uv_to_eids, "eid_to_uv": eid_to_uv, "eid_len": eid_len,
        "net_xml": str(SUMO_DIR / f"{area}.net.xml"),
    }


def prep_options(gm: dict, mah_rows: list, vbi: dict, e2c: dict, t0_min: float):
    cl_t0 = {uv for uv, vt in vbi.items() if vt <= t0_min and gm["D"].has_edge(uv[0], uv[1])}
    Dr = gm["D_rev"].copy()
    for u, v in cl_t0:
        if Dr.has_edge(v, u):
            Dr.remove_edge(v, u)
    sink_open = {sk: nx.single_source_dijkstra(Dr, sk, weight="travel_time_s") for sk in gm["sinks"]}
    sn_options, sn_is_A = {}, {}
    for sn in sorted(set(r[0] for r in mah_rows)):
        opts = []
        for sk in gm["sinks"]:
            d_s, p_s = sink_open[sk]
            if sn in d_s:
                p = p_s[sn]
                eids = [gm["uv_to_eid"][(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in gm["uv_to_eid"]]
                opts.append((sk, float(d_s[sn]), eids))
        opts.sort(key=lambda x: x[1])
        sn_options[sn] = opts
        is_A = (len(opts) == 0)
        if not is_A and opts[0][2] and e2c.get(opts[0][2][0], 1e18) <= t0_min * 60.0:
            is_A = True
        sn_is_A[sn] = is_A
    return sn_options, sn_is_A


_WORKER_GM: dict[str, dict] = {}


def _init_worker(area_list: list[str]) -> None:
    global _WORKER_GM
    for a in area_list:
        _WORKER_GM[a] = build_base_graph_maps(a)


def run_s2_worker(task: dict) -> dict:
    area = task["area"]
    gm = _WORKER_GM[area]
    tag = task["tag"]
    out_dir = Path(task["out_dir"])
    t0_min = float(task["t0_min"])
    t0_s = t0_min * 60.0
    kural = task.get("kural", "K0")
    info_mode = task.get("info_mode", "i_hemen")
    seed = int(task["seed"])
    port = int(task["port"])
    track_edges = bool(task.get("track_edges", False))

    rou_xml = out_dir / f"{tag}.rou.xml"
    stat_xml = out_dir / f"{tag}_stat.xml"
    coll_xml = out_dir / f"{tag}_coll.xml"
    trip_xml = out_dir / f"{tag}_trip.xml"
    err_log = out_dir / f"{tag}_err.log"

    mah_rows = task["mah_rows"]
    pops = np.array([r[1] for r in mah_rows], dtype=float)
    tot_pop = float(np.sum(pops))
    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, 2.5, rng)

    sn_options = task["sn_options"]
    sn_is_A = task["sn_is_A"]
    e2c = task["eid_to_close_s"]

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    n_A_init, pop_A_init, n_C_zero, vid = 0, 0.0, 0, 0
    veh_pop: dict[str, float] = {}
    veh_dest: dict[str, str] = {}
    veh_init_dest: dict[str, str] = {}
    for (sn, pop_b), nv in zip(mah_rows, alloc):
        is_A = sn_is_A[sn]
        if nv <= 0:
            if is_A:
                pop_A_init += pop_b
            continue
        if is_A:
            n_A_init += int(nv)
            pop_A_init += pop_b
            continue
        opts = sn_options.get(sn, [])
        if not opts or len(opts[0][2]) == 0:
            n_C_zero += int(nv)
            continue
        pv = pop_b / float(nv)
        for _ in range(int(nv)):
            if kural == "K0":
                chosen_eids = opts[0][2]
            elif kural == "K1":
                top3 = [o for o in opts[:3] if len(o[2]) > 0]
                chosen_eids = top3[int(rng.integers(0, len(top3)))][2] if top3 else opts[0][2]
            else:
                t_min = max(opts[0][1], 1.0)
                elig = [o for o in opts if o[1] <= 1.5 * t_min and len(o[2]) > 0]
                if not elig:
                    chosen_eids = opts[0][2]
                else:
                    w = np.array([1.0 / max(o[1], 1.0) for o in elig], dtype=float)
                    w /= np.sum(w)
                    chosen_eids = elig[int(rng.choice(len(elig), p=w))][2]
            vid += 1
            vn = f"v_{vid}"
            veh_pop[vn] = pv
            veh_dest[vn] = chosen_eids[-1]
            veh_init_dest[vn] = chosen_eids[-1]
            veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(chosen_eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
    cp = 0
    closed_eids: set[str] = set()
    Dr_open = gm["D_rev"].copy()
    eid_to_uv = gm["eid_to_uv"]
    uv_to_eid = gm["uv_to_eid"]
    eid_len = gm["eid_len"]
    sinks = gm["sinks"]

    def close_edge_in_graph(eid: str) -> None:
        uv = eid_to_uv.get(eid)
        if uv is not None:
            u, v = uv
            if Dr_open.has_edge(v, u):
                Dr_open.remove_edge(v, u)

    caught: set[str] = set()
    mahsur: set[str] = set()
    stuck: set[str] = set()
    changed_dest: set[str] = set()
    arrived_ids: set[str] = set()
    max_q = 0
    edge_max_q: dict[str, int] = {}
    edge_q_vmin: dict[str, float] = {}

    if vid > 0:
        traci.start([
            str(SUMO_EXE), "-n", gm["net_xml"], "-r", str(rou_xml),
            "--begin", str(int(t0_s)), "--step-length", "1.0",
            "--collision.action", "warn",
            "--device.rerouting.probability", "0.0",
            "--seed", str(seed), "--ignore-route-errors", "true", "--time-to-teleport", "-1",
            "--statistic-output", str(stat_xml),
            "--collision-output", str(coll_xml),
            "--tripinfo-output", str(trip_xml),
            "--error-log", str(err_log),
            "--no-step-log", "true",
        ], port=port)

        while cp < len(cs) and cs[cp][0] <= t0_s:
            eid = cs[cp][1]
            if eid not in closed_eids:
                traci.edge.setDisallowed(eid, ["passenger"])
                closed_eids.add(eid)
                close_edge_in_graph(eid)
            cp += 1

        open_dists, open_paths = nx.multi_source_dijkstra(Dr_open, sinks, weight="travel_time_s")

        def reroute_to_nearest_open_sink(v_id: str, r_id: str) -> str:
            uv = eid_to_uv.get(r_id)
            if uv is None:
                return "skip"
            _, v_cur = uv
            if v_cur in sinks:
                return "ok"
            if v_cur not in open_paths:
                return "mahsur"
            p = open_paths[v_cur]
            if len(p) <= 1:
                return "mahsur"
            tail_eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in uv_to_eid]
            if not tail_eids or any(e in closed_eids for e in tail_eids):
                return "mahsur"
            new_route = [r_id] + tail_eids
            new_dest = tail_eids[-1]
            try:
                traci.vehicle.setRoute(v_id, new_route)
            except Exception:
                try:
                    fr = traci.simulation.findRoute(r_id, new_dest, vType="car")
                    if not fr.edges or any(e in closed_eids for e in fr.edges):
                        return "mahsur"
                    traci.vehicle.setRoute(v_id, list(fr.edges))
                except Exception:
                    return "mahsur"
            veh_dest[v_id] = new_dest
            if new_dest != veh_init_dest.get(v_id, new_dest):
                changed_dest.add(v_id)
            return "ok"

        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                tc = traci.simulation.getTime()
                if tc > t0_s + 14400.0:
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
                        close_edge_in_graph(eid)
                        newly_closed = True
                    cp += 1
                if newly_closed:
                    open_dists, open_paths = nx.multi_source_dijkstra(Dr_open, sinks, weight="travel_time_s")

                act = traci.vehicle.getIDList()
                if act:
                    if info_mode == "i_hemen":
                        if newly_closed or int(round(tc)) % 15 == 0:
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
                                cur_dest = veh_dest.get(v_id, "")
                                need_rr = (cur_dest in closed_eids)
                                if not need_rr:
                                    rt = traci.vehicle.getRoute(v_id)
                                    ri = traci.vehicle.getRouteIndex(v_id)
                                    if any(e in closed_eids for e in rt[max(0, ri):]):
                                        need_rr = True
                                if need_rr:
                                    if reroute_to_nearest_open_sink(v_id, r_id) == "mahsur":
                                        mahsur.add(v_id)
                                        traci.vehicle.remove(v_id)
                    else:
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
                            if ri < 0 or ri >= len(rt):
                                continue
                            lane_pos = traci.vehicle.getLanePosition(v_id)
                            dist = max(0.0, eid_len.get(r_id, 0.0) - lane_pos)
                            hit_closed = False
                            for e_ahead in rt[ri + 1:]:
                                if e_ahead in closed_eids:
                                    hit_closed = True
                                    break
                                dist += eid_len.get(e_ahead, 0.0)
                                if dist > 200.0:
                                    break
                            if hit_closed and dist <= 200.0:
                                if reroute_to_nearest_open_sink(v_id, r_id) == "mahsur":
                                    mahsur.add(v_id)
                                    traci.vehicle.remove(v_id)

                traci.simulationStep()
                tn = traci.simulation.getTime()
                arrived_ids.update(traci.simulation.getArrivedIDList())
                act2 = traci.vehicle.getIDList()
                if act2:
                    if int(round(tn)) % 5 == 0:
                        qn = {}
                        for v_id in act2:
                            if traci.vehicle.getSpeed(v_id) < 0.2:
                                r_id = traci.vehicle.getRoadID(v_id)
                                if r_id and not r_id.startswith(":"):
                                    qn[r_id] = qn.get(r_id, 0) + 1
                        if qn:
                            max_q = max(max_q, max(qn.values()))
                            if track_edges:
                                for r_id, qc in qn.items():
                                    if qc > edge_max_q.get(r_id, 0):
                                        edge_max_q[r_id] = qc
                                    edge_q_vmin[r_id] = edge_q_vmin.get(r_id, 0.0) + qc * (5.0 / 60.0)
                    if (tn - t0_s) > 3600.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act2[:10]):
                        stuck.update(act2)
                        break
                elif traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

    n_no_route_err = 0
    if err_log.exists():
        txt = err_log.read_text(encoding="utf-8", errors="replace")
        nr_v = set()
        for line in txt.splitlines():
            if "No route" in line or "no route" in line or "not allowed on destination" in line:
                m_v = re.search(r"Vehicle '([^']+)'", line)
                if m_v:
                    nr_v.add(m_v.group(1))
        n_no_route_err = len(nr_v)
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

    tloss, wtime, ddelay, arrs = [], [], [], []
    if trip_xml.exists():
        for ti in ET.parse(trip_xml).getroot().findall("tripinfo"):
            tloss.append(float(ti.attrib.get("timeLoss", "0")) / 60.0)
            wtime.append(float(ti.attrib.get("waitingTime", "0")) / 60.0)
            ddelay.append(float(ti.attrib.get("departDelay", "0")) / 60.0)
            arrs.append((float(ti.attrib.get("arrival", "0")) - t0_s) / 60.0)

    for p_rm in [rou_xml, stat_xml, coll_xml, trip_xml]:
        p_rm.unlink(missing_ok=True)

    arrived = len(arrived_ids)
    b_set = caught | stuck
    mahsur_only = mahsur - b_set - arrived_ids
    n_dropped = max(0, vid - arrived - len(b_set) - len(mahsur_only))
    cikamayan = n_A_init + n_dropped + len(b_set) + len(mahsur_only)
    tot_v = cikamayan + arrived + n_C_zero

    pop_B = sum(veh_pop[v] for v in b_set)
    pop_mah = sum(veh_pop[v] for v in mahsur_only)
    pop_drop = n_dropped * 2.5
    cikamayan_pop_pct = 100.0 * (pop_A_init + pop_drop + pop_B + pop_mah) / tot_pop if tot_pop else 0.0
    valid = (n_coll == 0 and n_tele == 0 and n_no_route_err == 0)

    out = {
        "stage": task.get("stage", ""),
        "k": float(task.get("k", 1.5)),
        "mahalle": task["mahalle"],
        "temsilci_tip": task.get("temsilci_tip", ""),
        "run_id": task.get("run_id", ""),
        "kural": kural,
        "info_mode": info_mode,
        "t0_min": int(t0_min),
        "seed": seed,
        "durum": "gecerli" if valid else "gecersiz",
        "carpisma": n_coll, "isinlanma": n_tele, "no_route_uyarisi_arac": n_no_route_err,
        "cikis_degistiren_arac": len(changed_dest),
        "A_init": n_A_init, "dusen": n_dropped, "B": len(b_set), "mahsur": len(mahsur_only),
        "cikamayan": cikamayan, "cikan_arac": arrived, "C_sinif": arrived + n_C_zero,
        "C_zero": n_C_zero, "toplam_arac": tot_v,
        "AB_nufus_pct": cikamayan_pop_pct,
        "B_nufus_pct": 100.0 * pop_B / tot_pop if tot_pop else 0.0,
        "mahsur_nufus_pct": 100.0 * pop_mah / tot_pop if tot_pop else 0.0,
        "ff48_ab_nufus_pct": float(task.get("ff48_ab_nufus_pct", np.nan)),
        "timeLoss_p50_dk": float(np.median(tloss)) if tloss else np.nan,
        "timeLoss_p90_dk": float(np.percentile(tloss, 90)) if tloss else np.nan,
        "waitingTime_p50_dk": float(np.median(wtime)) if wtime else np.nan,
        "waitingTime_p90_dk": float(np.percentile(wtime, 90)) if wtime else np.nan,
        "departDelay_p50_dk": float(np.median(ddelay)) if ddelay else np.nan,
        "departDelay_p90_dk": float(np.percentile(ddelay, 90)) if ddelay else np.nan,
        "t95_cikis_dk": float(np.percentile(arrs, 95)) if arrs else np.nan,
        "maks_kuyruk_arac": int(max_q),
    }
    if track_edges:
        t10 = sorted(edge_q_vmin.items(), key=lambda x: x[1], reverse=True)[:10]
        out["top10_edges"] = [(e, int(edge_max_q.get(e, 0)), float(q)) for e, q in t10]
    return out


def agg_summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    num_cols = [
        "A_init", "dusen", "B", "mahsur", "cikamayan", "cikan_arac", "C_sinif", "toplam_arac",
        "AB_nufus_pct", "B_nufus_pct", "mahsur_nufus_pct", "cikis_degistiren_arac",
        "timeLoss_p50_dk", "timeLoss_p90_dk", "waitingTime_p50_dk", "waitingTime_p90_dk",
        "departDelay_p50_dk", "departDelay_p90_dk", "t95_cikis_dk", "maks_kuyruk_arac",
    ]
    g = df.groupby(group_cols, sort=False)
    oz = g[num_cols].median().reset_index()
    oz["carpisma_sum"] = g["carpisma"].sum().values
    oz["isinlanma_sum"] = g["isinlanma"].sum().values
    oz["no_route_sum"] = g["no_route_uyarisi_arac"].sum().values
    oz["gecersiz_kosu"] = g["durum"].apply(lambda s: int((s == "gecersiz").sum())).values
    return oz


def main() -> None:
    t_all0 = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")
    reps_55n = pd.read_csv(TAB_DIR / "sumo_k_duyarlilik_temsilciler.csv")

    area_cache = {}
    for area in ["bornova_yakakoy", "buca"]:
        ctx = m22.prepare_area_context(area)
        gm = build_base_graph_maps(area)
        hdf, _ = m26.build_area_household_routes(area)
        area_cache[area] = {"ctx": ctx, "gm": gm, "hdf": hdf}

    csr_cache, vmap_cache = {}, {}

    def get_vmap(rid: str, k_val: float):
        key = (rid, k_val)
        if key in vmap_cache:
            return vmap_cache[key]
        rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
        area = str(rdict["area"])
        ac = area_cache[area]
        ck = (area, rdict["mahalle"], rdict["period"], rdict["wind_source"], rdict["fuel_set"], rdict["moisture_level"])
        if ck not in csr_cache:
            rcfg = dict(rdict)
            rcfg["forest_waf"] = 1.00
            csr_cache[ck], _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rcfg)
        rs, cs = ac["ctx"]["shape"]
        ir = ign_f.loc[rdict["point_id"]]
        t_arr = dijkstra(csgraph=csr_cache[ck], directed=True, indices=[int(ir["row"]) * cs + int(ir["col"])], min_only=True).reshape((rs, cs)) / k_val
        vm = {}
        for u, v, _, _, _, _, ig, bufs in ac["ctx"]["egress_pix"][rdict["fuel_set"]]:
            if not ig:
                continue
            v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
            if math.isfinite(v30):
                vm[(int(u), int(v))] = min(vm.get((int(u), int(v)), 1e18), v30)
        vbi = dict(vm)
        for (u, v), vt in list(vm.items()):
            if ac["gm"]["D"].has_edge(v, u):
                vbi[(v, u)] = min(vbi.get((v, u), 1e18), vt)
        e2c = {}
        for (u, v), vt in vm.items():
            for a, b in [(u, v), (v, u)]:
                for eid in ac["gm"]["uv_to_eids"].get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)
        vmap_cache[key] = (area, str(rdict["mahalle"]), vbi, e2c)
        return vmap_cache[key]

    reps_15 = reps_55n[reps_55n["k"] == 1.5].copy()
    l3a_tasks, l3b_tasks, l3c_tasks = [], [], []
    port_i = 41000

    for row in reps_15.itertuples(index=False):
        area, mah, vbi, e2c = get_vmap(str(row.run_id), 1.5)
        ac = area_cache[area]
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in ac["hdf"][ac["hdf"]["mahalle"] == mah].itertuples(index=False)]
        for t0_v in [30.0, 45.0, 60.0]:
            sn_opt, sn_A = prep_options(ac["gm"], mah_rows, vbi, e2c, t0_v)
            for seed in range(42, 52):
                port_i += 1
                l3a_tasks.append({
                    "stage": "L3a_52b_s2", "k": 1.5, "area": area, "mahalle": mah,
                    "temsilci_tip": str(row.temsilci_tip), "run_id": str(row.run_id),
                    "kural": "K0", "info_mode": "i_hemen", "t0_min": t0_v, "seed": seed,
                    "port": 41000 + (port_i % 900), "tag": f"l3a_{row.run_id}_t{int(t0_v)}_s{seed}",
                    "out_dir": str(CELL_DIR), "mah_rows": mah_rows,
                    "sn_options": sn_opt, "sn_is_A": sn_A, "eid_to_close_s": e2c,
                })
        sn_opt45, sn_A45 = prep_options(ac["gm"], mah_rows, vbi, e2c, 45.0)
        for kural in ["K0", "K1", "K2"]:
            for seed in range(42, 52):
                port_i += 1
                l3b_tasks.append({
                    "stage": "L3b_54c_s2", "k": 1.5, "area": area, "mahalle": mah,
                    "temsilci_tip": str(row.temsilci_tip), "run_id": str(row.run_id),
                    "kural": kural, "info_mode": "i_hemen", "t0_min": 45.0, "seed": seed,
                    "port": 42000 + (port_i % 900), "tag": f"l3b_{row.run_id}_{kural}_s{seed}",
                    "out_dir": str(CELL_DIR), "mah_rows": mah_rows,
                    "sn_options": sn_opt45, "sn_is_A": sn_A45, "eid_to_close_s": e2c,
                })

    for row in reps_55n.itertuples(index=False):
        k_v = float(row.k)
        area, mah, vbi, e2c = get_vmap(str(row.run_id), k_v)
        ac = area_cache[area]
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in ac["hdf"][ac["hdf"]["mahalle"] == mah].itertuples(index=False)]
        sn_opt45, sn_A45 = prep_options(ac["gm"], mah_rows, vbi, e2c, 45.0)
        for seed in range(42, 52):
            port_i += 1
            l3c_tasks.append({
                "stage": "L3c_55n_s2", "k": k_v, "area": area, "mahalle": mah,
                "temsilci_tip": str(row.temsilci_tip), "run_id": str(row.run_id),
                "kural": "K0", "info_mode": "i_hemen", "t0_min": 45.0, "seed": seed,
                "port": 43000 + (port_i % 900), "tag": f"l3c_k{str(k_v).replace('.', '')}_{row.run_id}_s{seed}",
                "out_dir": str(CELL_DIR), "mah_rows": mah_rows,
                "sn_options": sn_opt45, "sn_is_A": sn_A45, "eid_to_close_s": e2c,
            })

    stages = [
        ("L3a_52b_s2", l3a_tasks, CELL_DIR / "l3a_tohumlar_s2.csv", TAB_DIR / "sumo_tek_tanim_tablosu_s2.csv", ["mahalle", "temsilci_tip", "run_id", "t0_min"]),
        ("L3b_54c_s2", l3b_tasks, CELL_DIR / "l3b_tohumlar_s2.csv", TAB_DIR / "sumo_cikis_dagitimi_duyarlilik_s2.csv", ["mahalle", "temsilci_tip", "run_id", "kural"]),
        ("L3c_55n_s2", l3c_tasks, CELL_DIR / "l3c_tohumlar_s2.csv", TAB_DIR / "sumo_k_duyarlilik_tek_tanim_s2.csv", ["k", "mahalle", "temsilci_tip", "run_id"]),
    ]

    for sname, tasks, raw_csv, oz_csv, gcols in stages:
        if raw_csv.exists():
            df_old = pd.read_csv(raw_csv)
            if len(df_old) == len(tasks):
                print(f"[{datetime.now().strftime('%H:%M:%S')}] SKIP {sname}: zaten tam ({len(df_old)}/{len(tasks)})", flush=True)
                agg_summary(df_old, gcols).to_csv(oz_csv, index=False)
                continue
        ts0 = time.perf_counter()
        print(f"[{datetime.now().strftime('%H:%M:%S')}] START {sname}: {len(tasks)} kosu (6 isci)...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=6, initializer=_init_worker, initargs=(["bornova_yakakoy", "buca"],)) as ex:
            res = list(ex.map(run_s2_worker, tasks))
        df_r = pd.DataFrame(res)
        df_r.to_csv(raw_csv, index=False)
        oz = agg_summary(df_r, gcols)
        oz.to_csv(oz_csv, index=False)
        n_bad = int((df_r["durum"] == "gecersiz").sum())
        print(f"[{datetime.now().strftime('%H:%M:%S')}] DONE {sname}: {len(df_r)} kosu, gecersiz={n_bad}, coll={int(df_r['carpisma'].sum())}, tele={int(df_r['isinlanma'].sum())}, nr={int(df_r['no_route_uyarisi_arac'].sum())}, sure={time.perf_counter()-ts0:.1f}s", flush=True)

    print(f"\n=== L3 _s2 TAMAMLANDI ({time.perf_counter()-t_all0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
