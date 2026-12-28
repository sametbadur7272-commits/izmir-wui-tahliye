"""GOREV 58 (1. kisim) - Yalnizca teshis:
Yildizlar F232 ve Zafer F132 (t0=45, seed=48, waf=1.00, k=1.5) kosularini
step-length in {5.0, 1.0, 0.5} ile uyarilar ACIK, --statistic-output, --collision-output,
--tripinfo-output ve --fcd-output ile calistirir. Mevcut dosyalara dokunmaz.
"""

from __future__ import annotations

import importlib.util
import math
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
DIAG_DIR = TAB_DIR / "diag_g58"
DIAG_DIR.mkdir(parents=True, exist_ok=True)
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


def analyze_fcd(fcd_xml: Path, step_len: float) -> tuple[int, int, int]:
    """(n_veh_time_gap, n_veh_gt30ms, n_jumps_gt50m_per_s)."""
    last_t: dict[str, float] = {}
    last_xy: dict[str, tuple[float, float]] = {}
    gap_vehs = set()
    spd_vehs = set()
    jump_events = 0
    for event, elem in ET.iterparse(str(fcd_xml), events=("end",)):
        if elem.tag == "timestep":
            t = float(elem.attrib["time"])
            for v in elem.findall("vehicle"):
                vid = v.attrib["id"]
                spd = float(v.attrib.get("speed", "0"))
                x = float(v.attrib.get("x", "0"))
                y = float(v.attrib.get("y", "0"))
                if spd > 30.0:
                    spd_vehs.add(vid)
                if vid in last_t:
                    dt = t - last_t[vid]
                    if dt > step_len + 0.05:
                        gap_vehs.add(vid)
                    else:
                        dxy = math.hypot(x - last_xy[vid][0], y - last_xy[vid][1])
                        if dxy > 50.0 * max(dt, step_len):
                            jump_events += 1
                last_t[vid] = t
                last_xy[vid] = (x, y)
            elem.clear()
    return len(gap_vehs), len(spd_vehs), jump_events


def run_one(mah: str, rid: str, step_len: float, port: int, ac: dict, paths_t0: dict, base_paths: dict, mah_rows: list, e2c: dict) -> dict:
    t0_s = 2700.0
    seed = 48
    tag = f"{rid}_sl{str(step_len).replace('.', 'p')}"
    rou_xml = DIAG_DIR / f"{tag}.rou.xml"
    stat_xml = DIAG_DIR / f"{tag}_stat.xml"
    coll_xml = DIAG_DIR / f"{tag}_coll.xml"
    trip_xml = DIAG_DIR / f"{tag}_trip.xml"
    fcd_xml = DIAG_DIR / f"{tag}_fcd.xml"
    log_txt = DIAG_DIR / f"{tag}_warn.log"

    pops = np.array([r[1] for r in mah_rows], dtype=float)
    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, 2.5, rng)

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    n_A_init = 0
    n_C_zero = 0
    vid = 0
    for (sn, pop_b), nv in zip(mah_rows, alloc):
        pb0 = base_paths.get(sn)
        p0 = paths_t0.get(sn)
        ec = None
        if p0 is not None and len(p0) > 1:
            ec = ac["uv_to_eid"].get((p0[-1], p0[-2]))
        elif pb0 is not None and len(pb0) > 1:
            ec = ac["uv_to_eid"].get((pb0[-1], pb0[-2]))
        is_A = (p0 is None) or (ec is not None and e2c.get(ec, 1e18) <= t0_s)
        if nv <= 0:
            continue
        if is_A:
            n_A_init += int(nv)
            continue
        if len(p0) <= 1:
            n_C_zero += int(nv)
            continue
        eids = [ac["uv_to_eid"][(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in ac["uv_to_eid"]]
        if not eids:
            n_C_zero += int(nv)
            continue
        for _ in range(int(nv)):
            vid += 1
            veh = ET.SubElement(r_root, "vehicle", id=f"v_{vid}", type="car", depart=f"{t0_s:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
    cp, cl = 0, set()
    caught, stuck = set(), set()
    arrived = 0
    max_q = 0

    t_wall0 = time.perf_counter()
    traci.start([
        str(SUMO_EXE), "-n", str(ac["net_xml"]), "-r", str(rou_xml),
        "--begin", str(int(t0_s)), "--step-length", str(step_len),
        "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
        "--seed", str(seed), "--ignore-route-errors", "true",
        "--time-to-teleport", "-1",
        "--statistic-output", str(stat_xml),
        "--collision-output", str(coll_xml),
        "--tripinfo-output", str(trip_xml),
        "--fcd-output", str(fcd_xml),
        "--error-log", str(log_txt),
        "--no-step-log", "true",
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
            if act:
                qn = {}
                for v_id in act:
                    if traci.vehicle.getSpeed(v_id) < 0.2:
                        r_id = traci.vehicle.getRoadID(v_id)
                        if r_id and not r_id.startswith(":"):
                            qn[r_id] = qn.get(r_id, 0) + 1
                if qn:
                    max_q = max(max_q, max(qn.values()))
                if (tn - t0_s) > 3600.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                    stuck.update(act)
                    break
            elif traci.simulation.getMinExpectedNumber() == 0:
                break
    finally:
        traci.close()
    wall_s = time.perf_counter() - t_wall0

    # Parse statistic-output
    n_tele = 0
    n_coll_stat = 0
    if stat_xml.exists():
        st = ET.parse(stat_xml).getroot()
        tl = st.find("teleports")
        if tl is not None:
            n_tele = int(tl.attrib.get("total", "0"))
        sf = st.find("safety")
        if sf is not None:
            n_coll_stat = int(sf.attrib.get("collisions", "0"))

    # Parse collision-output
    n_coll_file = 0
    coll_samples = []
    if coll_xml.exists():
        ct = ET.parse(coll_xml).getroot()
        colls = ct.findall("collision")
        n_coll_file = len(colls)
        for c in colls[:5]:
            coll_samples.append(dict(c.attrib))

    # Parse tripinfo
    durs = []
    max_arr_min = 0.0
    if trip_xml.exists():
        tt = ET.parse(trip_xml).getroot()
        for ti in tt.findall("tripinfo"):
            durs.append(float(ti.attrib.get("duration", "0")) / 60.0)
            arr_s = float(ti.attrib.get("arrival", "0"))
            max_arr_min = max(max_arr_min, (arr_s - t0_s) / 60.0)

    n_gap, n_gt30, n_jumps = analyze_fcd(fcd_xml, step_len)
    # Remove large FCD xml to keep disk tidy after extracting metrics
    fcd_xml.unlink(missing_ok=True)
    rou_xml.unlink(missing_ok=True)

    b_set = caught | stuck
    n_dropped = max(0, vid - arrived - len(b_set))
    warn_lines = log_txt.read_text(encoding="utf-8", errors="replace").splitlines() if log_txt.exists() else []
    print(f"  {mah} {rid} sl={step_len}: coll={n_coll_file} (stat={n_coll_stat}), tele={n_tele}, gap_v={n_gap}, gt30={n_gt30}, jumps={n_jumps}, "
          f"A_i={n_A_init}, drop={n_dropped}, B={len(b_set)}, arr={arrived}, dur_ort={np.mean(durs):.2f}dk, P90={np.percentile(durs,90):.2f}dk, "
          f"maxQ={max_q}, son_cik={max_arr_min:.2f}dk, wall={wall_s:.1f}s, warn={len(warn_lines)}", flush=True)
    if coll_samples:
        print("    Ornek carpisma:", coll_samples[0], flush=True)

    return {
        "mahalle": mah, "run_id": rid, "step_length": step_len,
        "carpisma_dosya": n_coll_file, "carpisma_stat": n_coll_stat, "isinlanma": n_tele,
        "fcd_zaman_bosluk_arac": n_gap, "hiz_gt30ms_arac": n_gt30, "sicrama_gt50ms": n_jumps,
        "A_init": n_A_init, "dusen": n_dropped, "B": len(b_set), "cikan": arrived, "C_zero": n_C_zero,
        "ort_seyahat_dk": round(float(np.mean(durs)), 2) if durs else np.nan,
        "p90_seyahat_dk": round(float(np.percentile(durs, 90)), 2) if durs else np.nan,
        "maks_kuyruk_arac": max_q, "son_cikis_dk": round(max_arr_min, 2),
        "kosu_suresi_s": round(wall_s, 1), "uyari_satir": len(warn_lines),
    }


def main() -> None:
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")

    ctx = m22.prepare_area_context("buca")
    G, sinks = m27._prepare_graph_and_sinks("buca")
    D = m27._build_simple_digraph(G)
    D_rev = D.reverse(copy=False)
    _, base_paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
    hdf, _ = m26.build_area_household_routes("buca")
    edg_tree = ET.parse(SUMO_DIR / "buca.edg.xml")
    uv_to_eids, eid_to_uv = {}, {}
    for el in edg_tree.getroot().findall("edge"):
        u, v = int(el.attrib["from"]), int(el.attrib["to"])
        uv_to_eids.setdefault((u, v), []).append(el.attrib["id"])
        eid_to_uv[el.attrib["id"]] = (u, v)
    ac = {
        "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks,
        "uv_to_eid": {k: v[0] for k, v in uv_to_eids.items()},
        "uv_to_eids": uv_to_eids, "eid_to_uv": eid_to_uv,
        "net_xml": SUMO_DIR / "buca.net.xml",
    }

    rows = []
    port = 39100
    for mah, rid in [("Yıldızlar", "F232"), ("Zafer", "F132")]:
        rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
        rdict["forest_waf"] = 1.00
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
        vbi = dict(vmap_k)
        for (u, v), vt in list(vmap_k.items()):
            if D.has_edge(v, u):
                vbi[(v, u)] = min(vbi.get((v, u), 1e18), vt)
        e2c = {}
        for (u, v), vt in vmap_k.items():
            for a, b in [(u, v), (v, u)]:
                for eid in uv_to_eids.get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)
        cl_t0 = {uv for uv, vt in vbi.items() if vt <= 45.0 and D.has_edge(uv[0], uv[1])}
        Dr = D_rev.copy()
        for u, v in cl_t0:
            if Dr.has_edge(v, u):
                Dr.remove_edge(v, u)
        _, paths_t0 = nx.multi_source_dijkstra(Dr, sinks, weight="travel_time_s")
        mah_df = hdf[hdf["mahalle"] == mah].copy().reset_index(drop=True)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]

        for sl in [5.0, 1.0, 0.5]:
            rows.append(run_one(mah, rid, sl, port, ac, paths_t0, base_paths, mah_rows, e2c))
            port += 1

    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / "diag_g58_step_length.csv", index=False)
    print("\n=== OZET TABLO ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
