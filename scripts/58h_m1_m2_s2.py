"""GOREV 58 (4. kisim) - M1 & M2 (_s2, step-length = 1.0, dinamik cikis degisimi):
Kural:
  - Bir aracin hedef cikisi kapaninca veya hedefe acik rota kalmayinca, o anki yolculuk suresine gore
    en yakin ACIK ve ulasilabilir cikisa yonelt (ayni cikis kumesi, yeni cikis ekleme).
  - Hicbir acik cikisa ulasamayan arac "mahsur" sayilir (B'den ayri) ve yolu tikamamak icin kaldirilir.
  - Kapanan kenarin uzerindeki arac B sayilmaya devam eder.
M1: (i) surucu kapanmayi hemen ogreniyor (F360 k=1.5, F045 k=3.0, F080 k=4.5, t0=45, seed=48).
M2: (ii) surucu kapanmayi yalnizca kapanan yola 200 m kalinca ogreniyor (ayni 3 kosu).
Ciktilar: outputs/tables/g58_4_s2/m1_m2_ozet_s2.csv
"""

from __future__ import annotations

import importlib.util
import math
import re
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
OUT_DIR = TAB_DIR / "g58_4_s2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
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


def compute_open_sink_routes(Dr_open: nx.DiGraph, sinks: set[int]) -> tuple[dict, dict]:
    """Current open graph'te her dugumden en yakin acik sink'e olan yollar."""
    return nx.multi_source_dijkstra(Dr_open, sinks, weight="travel_time_s")


def run_dynamic_sink_sim(
    mah: str,
    rid: str,
    k_val: float,
    info_mode: str,  # "i_hemen" or "ii_200m"
    ac: dict,
    mah_rows: list,
    sn_options: dict,
    sn_is_A: dict,
    e2c: dict,
    port: int,
    t0_min: float = T0_MIN,
    seed: int = SEED,
    fcd_path: Path | None = None,
    fcd_period: float = 2.0,
) -> dict:
    t0_s = t0_min * 60.0
    tag = f"s2_{mah[:2]}_{rid}_k{str(k_val).replace('.', '')}_{info_mode}_t{int(t0_min)}"
    rou_xml = OUT_DIR / f"{tag}.rou.xml"
    stat_xml = OUT_DIR / f"{tag}_stat.xml"
    coll_xml = OUT_DIR / f"{tag}_coll.xml"
    trip_xml = OUT_DIR / f"{tag}_trip.xml"
    err_log = OUT_DIR / f"{tag}_err.log"

    pops = np.array([r[1] for r in mah_rows], dtype=float)
    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, 2.5, rng)

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    n_A_init, n_C_zero, vid = 0, 0, 0
    veh_dest: dict[str, str] = {}
    veh_init_dest: dict[str, str] = {}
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
            veh_init_dest[vn] = chosen_eids[-1]
            veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(chosen_eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
    cp = 0
    closed_eids: set[str] = set()
    Dr_open = ac["D_rev"].copy()
    eid_to_uv = ac["eid_to_uv"]
    uv_to_eid = ac["uv_to_eid"]
    eid_len = ac["eid_len"]
    sinks = ac["sinks"]

    def close_edge_in_graph(eid: str) -> None:
        uv = eid_to_uv.get(eid)
        if uv is not None:
            u, v = uv
            if Dr_open.has_edge(v, u):
                Dr_open.remove_edge(v, u)

    caught: set[str] = set()
    mahsur: set[str] = set()
    stuck: set[str] = set()
    changed_dest_vehs: set[str] = set()
    arrived_ids: set[str] = set()
    max_q = 0

    cmd = [
        str(SUMO_EXE), "-n", str(ac["net_xml"]), "-r", str(rou_xml),
        "--begin", str(int(t0_s)), "--step-length", "1.0",
        "--collision.action", "warn",
        # (i) modunda SUMO global rerouter kapali degil ama biz her kapanista aninda Python'dan acik sink atariz;
        # (ii) modunda surucu kapanmayi yalnizca 200 m kalinca ogrensin diye SUMO'nun global rerouter'i kapali.
        "--device.rerouting.probability", "0.0",
        "--seed", str(seed), "--ignore-route-errors", "true", "--time-to-teleport", "-1",
        "--statistic-output", str(stat_xml),
        "--collision-output", str(coll_xml),
        "--tripinfo-output", str(trip_xml),
        "--error-log", str(err_log),
        "--no-step-log", "true",
    ]
    if fcd_path is not None:
        cmd.extend(["--fcd-output", str(fcd_path), "--device.fcd.period", str(fcd_period)])

    traci.start(cmd, port=port)

    # Apply initial closures (t <= t0)
    while cp < len(cs) and cs[cp][0] <= t0_s:
        eid = cs[cp][1]
        if eid not in closed_eids:
            traci.edge.setDisallowed(eid, ["passenger"])
            closed_eids.add(eid)
            close_edge_in_graph(eid)
        cp += 1

    open_dists, open_paths = compute_open_sink_routes(Dr_open, sinks)

    def reroute_vehicle_to_nearest_open_sink(v_id: str, r_id: str) -> str:
        """Returns: 'ok', 'changed', 'mahsur', or 'skip'."""
        uv = eid_to_uv.get(r_id)
        if uv is None:
            return "skip"
        _, v_cur = uv
        if v_cur in sinks:
            # Already on a sink edge heading into sink node
            return "ok"
        if v_cur not in open_paths:
            return "mahsur"
        p = open_paths[v_cur]
        if len(p) <= 1:
            return "mahsur"
        tail_eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in uv_to_eid]
        if not tail_eids:
            return "mahsur"
        # Ensure none of tail_eids are closed
        if any(e in closed_eids for e in tail_eids):
            return "mahsur"
        new_route = [r_id] + tail_eids
        new_dest = tail_eids[-1]
        try:
            traci.vehicle.setRoute(v_id, new_route)
        except Exception:
            try:
                # Fallback: changeTarget + findRoute
                fr = traci.simulation.findRoute(r_id, new_dest, vType="car")
                if not fr.edges or any(e in closed_eids for e in fr.edges):
                    return "mahsur"
                traci.vehicle.setRoute(v_id, list(fr.edges))
            except Exception:
                return "mahsur"
        old_dest = veh_dest.get(v_id, "")
        veh_dest[v_id] = new_dest
        if new_dest != veh_init_dest.get(v_id, old_dest):
            changed_dest_vehs.add(v_id)
            return "changed"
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
                open_dists, open_paths = compute_open_sink_routes(Dr_open, sinks)

            act = traci.vehicle.getIDList()
            if act:
                if info_mode == "i_hemen":
                    # Immediately reroute any vehicle whose destination closed OR whose remaining route hits a closed edge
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
                            need_reroute = (cur_dest in closed_eids)
                            if not need_reroute:
                                rt = traci.vehicle.getRoute(v_id)
                                ri = traci.vehicle.getRouteIndex(v_id)
                                if any(e in closed_eids for e in rt[max(0, ri):]):
                                    need_reroute = True
                            if need_reroute:
                                res = reroute_vehicle_to_nearest_open_sink(v_id, r_id)
                                if res == "mahsur":
                                    mahsur.add(v_id)
                                    traci.vehicle.remove(v_id)
                else:
                    # (ii) 200 m info horizon: driver only learns about a closure when <= 200 m away along its current route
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
                        # Distance from current position to the first closed edge ahead
                        lane_pos = traci.vehicle.getLanePosition(v_id)
                        rem_on_cur = max(0.0, eid_len.get(r_id, 0.0) - lane_pos)
                        dist = rem_on_cur
                        hit_closed = False
                        for e_ahead in rt[ri + 1:]:
                            if e_ahead in closed_eids:
                                hit_closed = True
                                break
                            dist += eid_len.get(e_ahead, 0.0)
                            if dist > 200.0:
                                break
                        if hit_closed and dist <= 200.0:
                            res = reroute_vehicle_to_nearest_open_sink(v_id, r_id)
                            if res == "mahsur":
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
                if (tn - t0_s) > 3600.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act2[:10]):
                    stuck.update(act2)
                    break
            elif traci.simulation.getMinExpectedNumber() == 0:
                break
    finally:
        traci.close()

    n_no_route_err = 0
    no_route_vehs: set[str] = set()
    if err_log.exists():
        txt = err_log.read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            if "No route" in line or "no route" in line or "not allowed on destination" in line:
                m_v = re.search(r"Vehicle '([^']+)'", line)
                if m_v:
                    no_route_vehs.add(m_v.group(1))
        n_no_route_err = len(no_route_vehs)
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

    arrs = []
    if trip_xml.exists():
        for ti in ET.parse(trip_xml).getroot().findall("tripinfo"):
            arrs.append((float(ti.attrib.get("arrival", "0")) - t0_s) / 60.0)

    for p_rm in [rou_xml, stat_xml, coll_xml, trip_xml]:
        p_rm.unlink(missing_ok=True)

    arrived = len(arrived_ids)
    b_set = caught | stuck
    # Make sure disjoint
    mahsur_only = mahsur - b_set - arrived_ids
    n_dropped = max(0, vid - arrived - len(b_set) - len(mahsur_only))
    tot = n_A_init + n_dropped + len(b_set) + len(mahsur_only) + arrived + n_C_zero

    return {
        "mahalle": mah, "run_id": rid, "k": k_val, "t0_min": int(t0_min), "info_mode": info_mode,
        "A_init": n_A_init, "dusen": n_dropped, "B": len(b_set), "mahsur": len(mahsur_only),
        "cikan": arrived, "C_zero": n_C_zero, "toplam": tot,
        "t95_cikis_dk": float(np.percentile(arrs, 95)) if arrs else np.nan,
        "maks_kuyruk": int(max_q),
        "cikis_degistiren_arac": len(changed_dest_vehs),
        "no_route_uyarisi_arac": n_no_route_err,
        "carpisma": n_coll, "isinlanma": n_tele,
        "_outcomes": {
            "caught": sorted(b_set), "mahsur": sorted(mahsur_only), "arrived": sorted(arrived_ids),
            "dropped": sorted(set(veh_init_dest.keys()) - b_set - mahsur_only - arrived_ids),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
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
        uv_to_eids, eid_to_uv = {}, {}
        for el in edg_tree.getroot().findall("edge"):
            u, v = int(el.attrib["from"]), int(el.attrib["to"])
            eid = el.attrib["id"]
            uv_to_eids.setdefault((u, v), []).append(eid)
            eid_to_uv[eid] = (u, v)
        # Parse edge lengths from net.xml
        eid_len = {}
        net_root = ET.parse(SUMO_DIR / f"{area}.net.xml").getroot()
        for el in net_root.findall("edge"):
            eid = el.attrib["id"]
            if eid.startswith(":"):
                continue
            lanes = el.findall("lane")
            if lanes:
                eid_len[eid] = float(lanes[0].attrib.get("length", "0.0"))
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "hdf": hdf,
            "uv_to_eid": {k: v[0] for k, v in uv_to_eids.items()},
            "uv_to_eids": uv_to_eids, "eid_to_uv": eid_to_uv, "eid_len": eid_len,
            "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    rows = []
    port = 49300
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

        for info_mode in ["i_hemen", "ii_200m"]:
            port += 1
            res = run_dynamic_sink_sim(mah, rid, k_val, info_mode, ac, mah_rows, sn_options, sn_is_A, e2c, port)
            res_clean = {k: v for k, v in res.items() if k != "_outcomes"}
            rows.append(res_clean)
            print(f"[{mah} {rid} k={k_val} | {info_mode}] A_init={res['A_init']} dusen={res['dusen']} B={res['B']} mahsur={res['mahsur']} cikan={res['cikan']} C0={res['C_zero']} tot={res['toplam']} | t95={res['t95_cikis_dk']:.2f} maxQ={res['maks_kuyruk']} degisen={res['cikis_degistiren_arac']} no_route={res['no_route_uyarisi_arac']} coll={res['carpisma']} tele={res['isinlanma']}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "m1_m2_ozet_s2.csv", index=False)
    print("\n=== M1 & M2 OZET (_s2) ===")
    print(df.round(2).to_string(index=False))
    print(f"\nTOPLAM SURE: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
