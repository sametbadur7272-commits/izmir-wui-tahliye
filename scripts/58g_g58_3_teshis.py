"""GOREV 58 (3. kisim, teshis). Mevcut dosyalari degistirme.
Kaynaklar F360 (k=1.5), Yakakoy F045 (k=3.0) ve F080 (k=4.5), t0=45, tohum=48:
1) B sinifindaki her arac icin: ilk durdugu yer ve an, yakalandigi kenar, kapanma ani, onundeki arac.
   Kaci kapanan kenarin uzerinde, kaci kuyruktayken yakalandi?
2) Rotasi kalmayan ("No route") arac var mi? Yolu tikayip arkasindakileri durduruyor mu?
   Bu yuzden yakalanan arac sayisini yaz.
3) Donus (U donusu) agda mumkun mu? Araclar kapanan yola gelince geri donebiliyor mu?
4) Uc deneme: (a) mevcut, (b) U donusu serbest (temp net + turnaround), (c) rotasi kalmayan arac yoldan cekilip B sayiliyor.
   Her birinde A_init, dusen, B, cikan ve t95.
5) Kavsak kilitlenmesi (karsilikli bekleme) var mi? Yer ve suresini yaz.
Ciktilar: outputs/tables/g58_3_teshis/
"""

from __future__ import annotations

import importlib.util
import math
import re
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
OUT_DIR = TAB_DIR / "g58_3_teshis"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMO_EXE = Path(sys.executable).parent / "sumo.exe"
NETCONVERT_EXE = Path(sys.executable).parent / "netconvert.exe"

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

CASES = [
    ("Kaynaklar", "F360", 1.5),
    ("Yakaköy", "F045", 3.0),
    ("Yakaköy", "F080", 4.5),
]
T0_MIN = 45.0
T0_S = T0_MIN * 60.0
SEED = 48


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


def prep_options(ac: dict, mah_rows: list, vbi: dict, e2c: dict, t0_min: float):
    cl_t0 = {uv for uv, vt in vbi.items() if vt <= t0_min and ac["D"].has_edge(uv[0], uv[1])}
    Dr = ac["D_rev"].copy()
    for u, v in cl_t0:
        if Dr.has_edge(v, u):
            Dr.remove_edge(v, u)
    sink_open = {sk: nx.single_source_dijkstra(Dr, sk, weight="travel_time_s") for sk in ac["sinks"]}
    sn_options, sn_is_A = {}, {}
    for sn in sorted(set(r[0] for r in mah_rows)):
        opts = []
        for sk in ac["sinks"]:
            d_s, p_s = sink_open[sk]
            if sn in d_s:
                p = p_s[sn]
                eids = [ac["uv_to_eid"][(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in ac["uv_to_eid"]]
                opts.append((sk, float(d_s[sn]), eids))
        opts.sort(key=lambda x: x[1])
        sn_options[sn] = opts
        is_A = (len(opts) == 0)
        if not is_A and opts[0][2] and e2c.get(opts[0][2][0], 1e18) <= t0_min * 60.0:
            is_A = True
        sn_is_A[sn] = is_A
    return sn_options, sn_is_A


def build_turnaround_net(src_net: Path, out_net: Path) -> tuple[int, int]:
    """Temp net with all turnarounds enabled."""
    def count_turns(p: Path) -> int:
        r = ET.parse(p).getroot()
        return sum(1 for c in r.findall("connection") if c.attrib.get("dir") == "t")

    n_old = count_turns(src_net)
    if not NETCONVERT_EXE.exists():
        return n_old, n_old
    subprocess.run(
        [
            str(NETCONVERT_EXE),
            "--sumo-net-file", str(src_net),
            "--no-turnarounds", "false",
            "--no-turnarounds.tls", "false",
            "--no-turnarounds.geometry", "false",
            "--output-file", str(out_net),
        ],
        capture_output=True, text=True, check=True,
    )
    n_new = count_turns(out_net)
    return n_old, n_new


def run_diagnostic_trial(
    mah: str,
    rid: str,
    k_val: float,
    trial: str,
    net_xml: Path,
    mah_rows: list,
    sn_options: dict,
    sn_is_A: dict,
    e2c: dict,
    port: int,
) -> tuple[dict, pd.DataFrame, dict]:
    tag = f"{mah[:2]}_{rid}_k{str(k_val).replace('.', '')}_{trial}"
    rou_xml = OUT_DIR / f"{tag}.rou.xml"
    stat_xml = OUT_DIR / f"{tag}_stat.xml"
    coll_xml = OUT_DIR / f"{tag}_coll.xml"
    trip_xml = OUT_DIR / f"{tag}_trip.xml"
    err_log = OUT_DIR / f"{tag}_err.log"

    pops = np.array([r[1] for r in mah_rows], dtype=float)
    rng = np.random.default_rng(SEED)
    alloc = allocate_vehicles(pops, 2.5, rng)

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    n_A_init, n_C_zero, vid = 0, 0, 0
    veh_dest: dict[str, str] = {}
    for (sn, _), nv in zip(mah_rows, alloc):
        if sn_is_A[sn]:
            n_A_init += int(nv)
            continue
        opts = sn_options.get(sn, [])
        if not opts or len(opts[0][2]) == 0:
            n_C_zero += int(nv)
            continue
        chosen_eids = opts[0][2]
        for _ in range(int(nv)):
            vid += 1
            vn = f"v_{vid}"
            veh_dest[vn] = chosen_eids[-1]
            veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{T0_S:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(chosen_eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
    cp, cl = 0, set()
    caught: dict[str, dict] = {}
    removed_no_route: dict[str, dict] = {}
    stuck: set[str] = set()
    arrived = 0

    first_stop: dict[str, tuple[float, str]] = {}
    cur_leader: dict[str, str] = {}
    wait_pairs_dur: dict[tuple[str, str], dict] = {}
    u_turns_observed: list[tuple[float, str, str, str]] = []
    prev_road: dict[str, str] = {}
    # For trial (b) explicit U-turn check: we also allow SUMO's own turnarounds via net_xml
    no_route_runtime_vehs: set[str] = set()

    traci.start([
        str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
        "--begin", str(int(T0_S)), "--step-length", "1.0",
        "--collision.action", "warn",
        "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
        "--seed", str(SEED), "--ignore-route-errors", "true", "--time-to-teleport", "-1",
        "--statistic-output", str(stat_xml),
        "--collision-output", str(coll_xml),
        "--tripinfo-output", str(trip_xml),
        "--error-log", str(err_log),
        "--no-step-log", "true",
    ], port=port)

    while cp < len(cs) and cs[cp][0] <= T0_S:
        traci.edge.setDisallowed(cs[cp][1], ["passenger"])
        cl.add(cs[cp][1])
        cp += 1

    deadlock_events: list[dict] = []
    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            tc = traci.simulation.getTime()
            if tc > T0_S + 14400.0:
                stuck.update(traci.vehicle.getIDList())
                break
            newly_closed = False
            while cp < len(cs) and cs[cp][0] <= tc:
                eid = cs[cp][1]
                if eid not in cl:
                    for cv in traci.edge.getLastStepVehicleIDs(eid):
                        if cv not in caught and cv not in removed_no_route:
                            sp = traci.vehicle.getSpeed(cv)
                            ld = traci.vehicle.getLeader(cv, 60.0)
                            ld_id = ld[0] if ld else ""
                            ld_dist = float(ld[1]) if ld else np.nan
                            fs = first_stop.get(cv, (np.nan, ""))
                            caught[cv] = {
                                "veh_id": cv,
                                "reason": "on_closing_edge",
                                "catch_time_dk": (tc - T0_S) / 60.0,
                                "catch_edge": eid,
                                "edge_close_time_dk": (e2c.get(eid, np.nan) - T0_S) / 60.0,
                                "speed_at_catch_ms": float(sp),
                                "was_in_queue": sp < 0.2,
                                "first_stop_time_dk": (fs[0] - T0_S) / 60.0 if math.isfinite(fs[0]) else np.nan,
                                "first_stop_edge": fs[1],
                                "leader_id": ld_id,
                                "leader_dist_m": ld_dist,
                            }
                            traci.vehicle.remove(cv)
                    traci.edge.setDisallowed(eid, ["passenger"])
                    cl.add(eid)
                    newly_closed = True
                cp += 1

            # Trial (c): remove vehicles whose route is broken / no route to destination
            if trial == "c_no_route_kaldir" and (newly_closed or int(round(tc)) % 5 == 0):
                for v_id in list(traci.vehicle.getIDList()):
                    if v_id in caught or v_id in removed_no_route:
                        continue
                    r_id = traci.vehicle.getRoadID(v_id)
                    if not r_id or r_id.startswith(":"):
                        continue
                    dest_e = veh_dest.get(v_id, "")
                    if not dest_e:
                        continue
                    # Quick check: does current remaining route contain any closed edge OR can findRoute reach dest?
                    try:
                        fr = traci.simulation.findRoute(r_id, dest_e, vType="car")
                        no_rt = (len(fr.edges) == 0)
                    except Exception:
                        no_rt = True
                    if no_rt:
                        no_route_runtime_vehs.add(v_id)
                        sp = traci.vehicle.getSpeed(v_id)
                        ld = traci.vehicle.getLeader(v_id, 60.0)
                        fs = first_stop.get(v_id, (np.nan, ""))
                        removed_no_route[v_id] = {
                            "veh_id": v_id,
                            "reason": "removed_no_route",
                            "catch_time_dk": (tc - T0_S) / 60.0,
                            "catch_edge": r_id,
                            "edge_close_time_dk": (e2c.get(r_id, np.nan) - T0_S) / 60.0 if r_id in e2c else np.nan,
                            "speed_at_catch_ms": float(sp),
                            "was_in_queue": sp < 0.2,
                            "first_stop_time_dk": (fs[0] - T0_S) / 60.0 if math.isfinite(fs[0]) else np.nan,
                            "first_stop_edge": fs[1],
                            "leader_id": ld[0] if ld else "",
                            "leader_dist_m": float(ld[1]) if ld else np.nan,
                        }
                        traci.vehicle.remove(v_id)

            traci.simulationStep()
            tn = traci.simulation.getTime()
            arrived += len(traci.simulation.getArrivedIDList())
            act = traci.vehicle.getIDList()

            if act:
                leader_map_step = {}
                stopped_set = set()
                for v_id in act:
                    sp = traci.vehicle.getSpeed(v_id)
                    r_id = traci.vehicle.getRoadID(v_id)
                    if r_id and not r_id.startswith(":"):
                        pr = prev_road.get(v_id)
                        if pr and pr != r_id:
                            # detect U-turn (reverse edge: a_b_x -> b_a_y)
                            ps = pr.split("_")
                            rs_ = r_id.split("_")
                            if len(ps) >= 2 and len(rs_) >= 2 and ps[0] == rs_[1] and ps[1] == rs_[0]:
                                u_turns_observed.append(((tn - T0_S) / 60.0, v_id, pr, r_id))
                        prev_road[v_id] = r_id
                    if sp < 0.2:
                        stopped_set.add(v_id)
                        if v_id not in first_stop and r_id and not r_id.startswith(":"):
                            first_stop[v_id] = (tn, r_id)
                    # check every 5 s for leader graph / deadlocks
                    if int(round(tn)) % 5 == 0:
                        ld = traci.vehicle.getLeader(v_id, 25.0)
                        if ld:
                            leader_map_step[v_id] = ld[0]
                            cur_leader[v_id] = ld[0]

                if int(round(tn)) % 5 == 0 and leader_map_step:
                    # Find cycles in stopped vehicle leader graph (mutual waiting / deadlock)
                    G_l = nx.DiGraph()
                    for v_u, v_v in leader_map_step.items():
                        if v_u in stopped_set and v_v in stopped_set:
                            G_l.add_edge(v_u, v_v)
                    for cyc in nx.simple_cycles(G_l):
                        key = tuple(sorted(cyc))
                        if key not in wait_pairs_dur:
                            edges_in_cyc = sorted({traci.vehicle.getRoadID(v) for v in cyc})
                            wait_pairs_dur[key] = {
                                "vehs": list(key),
                                "edges": edges_in_cyc,
                                "start_dk": (tn - T0_S) / 60.0,
                                "end_dk": (tn - T0_S) / 60.0,
                                "dur_s": 5.0,
                            }
                        else:
                            wait_pairs_dur[key]["end_dk"] = (tn - T0_S) / 60.0
                            wait_pairs_dur[key]["dur_s"] += 5.0

                if (tn - T0_S) > 3600.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                    stuck.update(act)
                    break
            elif traci.simulation.getMinExpectedNumber() == 0:
                break
    finally:
        traci.close()

    # Parse error log for "No route" / "not allowed" messages
    err_no_route_vehs: set[str] = set()
    err_not_allowed_vehs: set[str] = set()
    err_first_time: dict[str, float] = {}
    if err_log.exists():
        txt = err_log.read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            m_v = re.search(r"Vehicle '([^']+)'", line)
            m_t = re.search(r"time=([0-9.]+)", line)
            if m_v:
                vn = m_v.group(1)
                if "No route" in line or "no route" in line or "not allowed" in line:
                    err_no_route_vehs.add(vn)
                    if m_t and vn not in err_first_time:
                        err_first_time[vn] = float(m_t.group(1))
                if "not allowed" in line:
                    err_not_allowed_vehs.add(vn)
        err_log.unlink(missing_ok=True)

    # Stats & tripinfo
    n_tele = n_coll = 0
    if stat_xml.exists():
        st = ET.parse(stat_xml).getroot()
        tl = st.find("teleports")
        if tl is not None:
            n_tele = int(tl.attrib.get("total", "0"))
        sf = st.find("safety")
        if sf is not None:
            n_coll = int(sf.attrib.get("collisions", "0"))
    arrs = []
    if trip_xml.exists():
        for ti in ET.parse(trip_xml).getroot().findall("tripinfo"):
            arrs.append((float(ti.attrib.get("arrival", "0")) - T0_S) / 60.0)

    for p_rm in [rou_xml, stat_xml, coll_xml, trip_xml]:
        p_rm.unlink(missing_ok=True)

    # Build full B dataframe
    b_rows = list(caught.values()) + list(removed_no_route.values())
    for sv in stuck:
        if sv not in caught and sv not in removed_no_route:
            fs = first_stop.get(sv, (np.nan, ""))
            b_rows.append({
                "veh_id": sv, "reason": "stuck_timeout",
                "catch_time_dk": np.nan, "catch_edge": fs[1],
                "edge_close_time_dk": np.nan, "speed_at_catch_ms": 0.0, "was_in_queue": True,
                "first_stop_time_dk": (fs[0] - T0_S) / 60.0 if math.isfinite(fs[0]) else np.nan,
                "first_stop_edge": fs[1],
                "leader_id": cur_leader.get(sv, ""), "leader_dist_m": np.nan,
            })
    df_b = pd.DataFrame(b_rows)
    if len(df_b):
        df_b["self_no_route_err"] = df_b["veh_id"].isin(err_no_route_vehs)
        # Trace leader chain to see if upstream of a no-route vehicle
        ld_of = dict(zip(df_b["veh_id"], df_b["leader_id"]))
        for k_v, v_l in cur_leader.items():
            ld_of.setdefault(k_v, v_l)
        blocked_by_nr = []
        for vid_i in df_b["veh_id"]:
            seen = set()
            cur = ld_of.get(vid_i, "")
            hit = False
            while cur and cur not in seen:
                seen.add(cur)
                if cur in err_no_route_vehs:
                    hit = True
                    break
                cur = ld_of.get(cur, "")
            blocked_by_nr.append(hit)
        df_b["upstream_of_no_route_blocker"] = blocked_by_nr

    b_set = set(caught.keys()) | set(removed_no_route.keys()) | stuck
    n_dropped = max(0, vid - arrived - len(b_set))

    summary = {
        "mahalle": mah, "run_id": rid, "k": k_val, "trial": trial,
        "carpisma": n_coll, "isinlanma": n_tele,
        "A_init": n_A_init, "dusen": n_dropped, "B": len(b_set),
        "cikan": arrived, "C_zero": n_C_zero,
        "toplam": n_A_init + n_dropped + len(b_set) + arrived + n_C_zero,
        "t95_cikis_dk": float(np.percentile(arrs, 95)) if arrs else np.nan,
        "n_caught_closing": len(caught),
        "n_removed_no_route": len(removed_no_route),
        "n_stuck": len(stuck),
        "n_no_route_err_vehs": len(err_no_route_vehs),
        "n_not_allowed_err_vehs": len(err_not_allowed_vehs),
        "n_u_turns_observed": len(u_turns_observed),
        "n_deadlock_cycles": len(wait_pairs_dur),
    }
    extra = {
        "deadlocks": list(wait_pairs_dur.values()),
        "u_turns_sample": u_turns_observed[:10],
        "no_route_err_vehs": sorted(err_no_route_vehs)[:20],
        "err_first_time_sample": sorted(err_first_time.items(), key=lambda x: x[1])[:10],
    }
    return summary, df_b, extra


def main() -> None:
    t0 = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")

    area_cache = {}
    turn_nets = {}
    for area in ["buca", "bornova_yakakoy"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        hdf, _ = m26.build_area_household_routes(area)
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eids = {}
        for el in edg_tree.getroot().findall("edge"):
            uv_to_eids.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), []).append(el.attrib["id"])
        src_net = SUMO_DIR / f"{area}.net.xml"
        turn_net = OUT_DIR / f"{area}_turnarounds.net.xml"
        n_old, n_new = build_turnaround_net(src_net, turn_net)
        print(f"NET {area}: dir='t' eski={n_old}, turnaround_serbest={n_new}", flush=True)
        turn_nets[area] = (turn_net if turn_net.exists() else src_net, n_old, n_new)
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "hdf": hdf,
            "uv_to_eid": {k: v[0] for k, v in uv_to_eids.items()},
            "uv_to_eids": uv_to_eids, "net_xml": src_net,
        }

    sum_rows = []
    port_i = 49100
    for mah, rid, k_val in CASES:
        rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
        area = str(rdict["area"])
        ac = area_cache[area]
        rcfg = dict(rdict)
        rcfg["forest_waf"] = 1.00
        csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rcfg)
        rs, cs = ac["ctx"]["shape"]
        ir = ign_f.loc[rdict["point_id"]]
        t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[int(ir["row"]) * cs + int(ir["col"])], min_only=True).reshape((rs, cs)) / k_val
        vm = {}
        for u, v, _, _, _, _, ig, bufs in ac["ctx"]["egress_pix"][rdict["fuel_set"]]:
            if not ig:
                continue
            v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
            if math.isfinite(v30):
                vm[(int(u), int(v))] = min(vm.get((int(u), int(v)), 1e18), v30)
        vbi = dict(vm)
        for (u, v), vt in list(vm.items()):
            if ac["D"].has_edge(v, u):
                vbi[(v, u)] = min(vbi.get((v, u), 1e18), vt)
        e2c = {}
        for (u, v), vt in vm.items():
            for a, b in [(u, v), (v, u)]:
                for eid in ac["uv_to_eids"].get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in ac["hdf"][ac["hdf"]["mahalle"] == mah].itertuples(index=False)]
        sn_options, sn_is_A = prep_options(ac, mah_rows, vbi, e2c, T0_MIN)

        for trial in ["a_mevcut", "b_u_donusu_serbest", "c_no_route_kaldir"]:
            net_use = turn_nets[area][0] if trial == "b_u_donusu_serbest" else ac["net_xml"]
            port_i += 1
            s, df_b, extra = run_diagnostic_trial(
                mah, rid, k_val, trial, net_use, mah_rows, sn_options, sn_is_A, e2c, port_i
            )
            sum_rows.append(s)
            if trial == "a_mevcut" and len(df_b):
                df_b.to_csv(OUT_DIR / f"b_detay_{mah}_{rid}_k{str(k_val).replace('.', '')}.csv", index=False)
            print(f"\n[{mah} {rid} k={k_val} | {trial}]", flush=True)
            print(f"  A_init={s['A_init']} dusen={s['dusen']} B={s['B']} cikan={s['cikan']} toplam={s['toplam']} t95={s['t95_cikis_dk']:.2f} dk | coll={s['carpisma']} tele={s['isinlanma']}", flush=True)
            print(f"  caught_closing={s['n_caught_closing']} removed_nr={s['n_removed_no_route']} stuck={s['n_stuck']} | err_no_route_vehs={s['n_no_route_err_vehs']} err_not_allowed_vehs={s['n_not_allowed_err_vehs']} | u_turns_obs={s['n_u_turns_observed']} | deadlocks={s['n_deadlock_cycles']}", flush=True)
            if trial == "a_mevcut" and len(df_b):
                print(f"  B kuyrukta (speed<0.2): {int(df_b['was_in_queue'].sum())}/{len(df_b)} | hareket halinde: {int((~df_b['was_in_queue']).sum())}/{len(df_b)}", flush=True)
                print(f"  B kendi no-route hatasi olan: {int(df_b['self_no_route_err'].sum())} | no-route aracin arkasinda yakalanan: {int(df_b['upstream_of_no_route_blocker'].sum())}", flush=True)
                print("  En cok yakalanma kenarlari:", df_b["catch_edge"].value_counts().head(5).to_dict(), flush=True)
            if extra["deadlocks"]:
                print("  Deadlock cycles:", extra["deadlocks"][:5], flush=True)
            if extra["err_first_time_sample"]:
                print("  Ilk no-route ornekleri:", extra["err_first_time_sample"][:5], flush=True)
            if extra["u_turns_sample"]:
                print("  U-donusu ornekleri:", extra["u_turns_sample"][:5], flush=True)

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "g58_3_teshis_ozet.csv", index=False)
    print("\n=== OZET TABLO ===")
    print(df_sum[["mahalle", "run_id", "k", "trial", "A_init", "dusen", "B", "cikan", "t95_cikis_dk", "n_no_route_err_vehs", "n_u_turns_observed", "n_deadlock_cycles"]].round(2).to_string(index=False))

    # Temp turnaround netleri temizle (isteyen yeniden uretebilir, disk sisirmesin)
    for area in ["buca", "bornova_yakakoy"]:
        p = OUT_DIR / f"{area}_turnarounds.net.xml"
        p.unlink(missing_ok=True)
    print(f"\nTOPLAM SURE: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
