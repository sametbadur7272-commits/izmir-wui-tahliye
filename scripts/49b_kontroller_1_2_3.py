"""4.10-Üç Kontrol (Maddeler 1, 2, 3 - tek tohum seed=48 + Zafer F132 10 tohum tampon):
1) (b) ve (c) negatif araç sayıları; sink_kalabalik == sink_bos_kapanisli == sink_taban eşleşmesiyle filtreleme ve elenen araç sayısı
2) Zafer F132 v_13 + NaN olmadan düzeltilmiş 12 satır (hiz<0.2 erken kesmesi kaldırıldı)
3) Zafer F132 için 20 / 30 / 60 m tamponda tohum başına n_A, n_dropped, A, B, C listesi
Çıktılar:
- outputs/tables/sumo_gecikme_3parca_filtrelenmis_z.csv
- outputs/tables/sumo_zafer_tampon_tohumlar_z.csv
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


def worker_congested(task: dict) -> dict:
    mah = task["mahalle"]
    rid = task["run_id"]
    buf_m = task.get("buf_m", 30.0)
    seed = int(task["seed"])
    port = int(task["port"])
    t0_s = 45.0 * 60.0
    net_xml = Path(task["net_xml"])
    rou_xml = SUMO_DIR / f"z_{rid}_b{int(buf_m)}_s{seed}.rou.xml"

    mah_rows = task["mah_rows"]
    pops = np.array([r[1] for r in mah_rows], dtype=float)
    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, 2.5, rng)

    paths_t0 = task["paths_t0"]
    base_paths = task["base_paths"]
    uv_to_eid = task["uv_to_eid"]
    eid_to_close_s = task["eid_to_close_s"]

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    n_A = 0
    n_C_zero = 0
    veh_meta: dict[str, tuple[str, str]] = {}
    vid = 0

    for (sn, pop_b), nv in zip(mah_rows, alloc):
        if nv <= 0:
            continue
        pb0 = base_paths.get(sn)
        p0 = paths_t0.get(sn)
        e_check = None
        if p0 is not None and len(p0) > 1:
            e_check = uv_to_eid.get((p0[-1], p0[-2]))
        elif pb0 is not None and len(pb0) > 1:
            e_check = uv_to_eid.get((pb0[-1], pb0[-2]))
        if (p0 is None) or (e_check is not None and eid_to_close_s.get(e_check, 1e18) <= t0_s):
            n_A += int(nv)
            continue
        if len(p0) <= 1:
            n_C_zero += int(nv)
            continue
        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in uv_to_eid]
        if not eids:
            n_C_zero += int(nv)
            continue
        for _ in range(int(nv)):
            vid += 1
            vn = f"v_{vid}"
            veh_meta[vn] = (eids[0], eids[-1])
            veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    close_schedule = sorted([(tc, eid) for eid, tc in eid_to_close_s.items()], key=lambda x: x[0])
    c_ptr = 0
    closed_eids: set[str] = set()
    caught_vehs: set[str] = set()
    stuck_vehs: set[str] = set()
    arrived_records = []
    last_road: dict[str, str] = {}

    if vid > 0:
        traci.start([
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
            "--begin", str(int(t0_s)), "--step-length", "5.0",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--seed", str(seed), "--ignore-route-errors", "true",
            "--time-to-teleport", "-1", "--no-warnings", "true", "--no-step-log", "true",
        ], port=port)
        while c_ptr < len(close_schedule) and close_schedule[c_ptr][0] <= t0_s:
            _, eid = close_schedule[c_ptr]
            traci.edge.setDisallowed(eid, ["passenger"])
            closed_eids.add(eid)
            c_ptr += 1

        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                t_cur = traci.simulation.getTime()
                if t_cur > t0_s + 14400.0:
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
                for v in traci.vehicle.getIDList():
                    rd = traci.vehicle.getRoadID(v)
                    if rd and not rd.startswith(":"):
                        last_road[v] = rd
                for av in traci.simulation.getArrivedIDList():
                    fe, init_le = veh_meta[av]
                    act_le = last_road.get(av, init_le)
                    arrived_records.append((av, fe, act_le, (t_now - t0_s) / 60.0))
                act = traci.vehicle.getIDList()
                if act and (t_now - t0_s) > 3600.0:
                    if all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                        stuck_vehs.update(act)
                        break
                if not act and traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

    rou_xml.unlink(missing_ok=True)
    b_set = caught_vehs | stuck_vehs
    n_dropped = max(0, len(veh_meta) - len(arrived_records) - len(b_set))
    return {
        "mahalle": mah, "temsilci_tip": task["temsilci_tip"], "run_id": rid,
        "buf_m": buf_m, "seed": seed,
        "n_A_init": n_A, "n_dropped": n_dropped, "A_arac": n_A + n_dropped,
        "B_arac": len(b_set), "C_arac": len(arrived_records) + n_C_zero,
        "n_C_zero": n_C_zero, "arrived_records": arrived_records,
    }


def worker_base_batch(args: tuple) -> tuple[str, dict[tuple[str, str], tuple[float, str]]]:
    rid, net_xml_str, chunk, b_idx = args
    rou_xml = SUMO_DIR / f"zempb_{rid}_{b_idx}.rou.xml"
    trip_xml = SUMO_DIR / f"zempb_{rid}_{b_idx}_trip.xml"
    veh_xml = SUMO_DIR / f"zempb_{rid}_{b_idx}_veh.xml"
    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    id_map = {}
    for i, (fe, le) in enumerate(chunk):
        vn = f"p_{i}"
        id_map[vn] = (fe, le)
        veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=str(i * 1800), departLane="best")
        ET.SubElement(veh, "route", edges=f"{fe}" if fe == le else f"{fe} {le}")
    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    subprocess.run([
        str(SUMO_EXE), "-n", net_xml_str, "-r", str(rou_xml),
        "--step-length", "5.0", "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
        "--tripinfo-output", str(trip_xml), "--vehroute-output", str(veh_xml),
        "--ignore-route-errors", "true", "--no-warnings", "true", "--no-step-log", "true",
    ], capture_output=True, check=True)
    sink_map = {}
    for el in ET.parse(veh_xml).getroot().findall("vehicle"):
        rt = el.find("route")
        if rt is not None:
            edges = rt.attrib.get("edges", "").split()
            if edges:
                sink_map[el.attrib["id"]] = edges[-1]
    out = {}
    for el in ET.parse(trip_xml).getroot().findall("tripinfo"):
        vid = el.attrib["id"]
        out[id_map[vid]] = (float(el.attrib["duration"]) / 60.0, sink_map.get(vid, id_map[vid][1]))
    rou_xml.unlink(missing_ok=True)
    trip_xml.unlink(missing_ok=True)
    veh_xml.unlink(missing_ok=True)
    return rid, out


def worker_closed_pair_complete(args: tuple) -> tuple[str, tuple[str, str], tuple[float, str]]:
    """Erken hiz<0.2 kesmesi OLMADAN tam bitişe kadar koşar ve son kenarı döndürür."""
    rid, net_xml_str, fe, le, close_schedule, tag, port = args
    t0_s = 45.0 * 60.0
    rou_xml = SUMO_DIR / f"zsc_{tag}.rou.xml"
    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    veh = ET.SubElement(r_root, "vehicle", id="v_1", type="car", depart=f"{t0_s:.1f}", departLane="best")
    ET.SubElement(veh, "route", edges=f"{fe}" if fe == le else f"{fe} {le}")
    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

    for attempt_port in (port, port + 10000):
        try:
            traci.start([
                str(SUMO_EXE), "-n", net_xml_str, "-r", str(rou_xml),
                "--begin", str(int(t0_s)), "--step-length", "5.0",
                "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
                "--ignore-route-errors", "true", "--time-to-teleport", "-1",
                "--no-warnings", "true", "--no-step-log", "true",
            ], port=attempt_port)
            break
        except Exception:
            if attempt_port == port + 10000:
                rou_xml.unlink(missing_ok=True)
                return rid, (fe, le), (np.nan, "")
    cp = 0
    cl = set()
    while cp < len(close_schedule) and close_schedule[cp][0] <= t0_s:
        traci.edge.setDisallowed(close_schedule[cp][1], ["passenger"])
        cl.add(close_schedule[cp][1])
        cp += 1
    dur = np.nan
    last_rd = le
    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            tc = traci.simulation.getTime()
            if tc > t0_s + 7200.0:
                break
            while cp < len(close_schedule) and close_schedule[cp][0] <= tc:
                eid = close_schedule[cp][1]
                if eid not in cl:
                    for cv in traci.edge.getLastStepVehicleIDs(eid):
                        traci.vehicle.remove(cv)
                    traci.edge.setDisallowed(eid, ["passenger"])
                    cl.add(eid)
                cp += 1
            traci.simulationStep()
            tn = traci.simulation.getTime()
            if "v_1" in traci.vehicle.getIDList():
                rd = traci.vehicle.getRoadID("v_1")
                if rd and not rd.startswith(":"):
                    last_rd = rd
            if "v_1" in traci.simulation.getArrivedIDList():
                dur = (tn - t0_s) / 60.0
                break
            if not traci.vehicle.getIDList() and traci.simulation.getMinExpectedNumber() == 0:
                break
    finally:
        traci.close()
    rou_xml.unlink(missing_ok=True)
    return rid, (fe, le), (dur, last_rd)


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
        uv_to_eids = {}
        for el in edg_tree.getroot().findall("edge"):
            uv_to_eids.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), []).append(el.attrib["id"])
        uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks,
            "base_paths": base_paths, "hdf": hdf, "uv_to_eid": uv_to_eid,
            "uv_to_eids": uv_to_eids, "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    csr_cache = {}
    def prep_run(rid: str, buf_m: float):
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
        for u, v, _, _, _, _, in_grid, bufs in ac["ctx"]["egress_pix"][rdict["fuel_set"]]:
            if not in_grid:
                continue
            vv, _ = m22._min_arrival_horizon(t_arr, bufs[buf_m], 720.0)
            if math.isfinite(vv):
                vmap_k[(int(u), int(v))] = min(vmap_k.get((int(u), int(v)), 1e18), vv)
        vmap_bi = dict(vmap_k)
        for (u, v), vt in list(vmap_k.items()):
            if ac["D"].has_edge(v, u):
                vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)
        closed45 = {uv for uv, vt in vmap_bi.items() if vt <= 45.0 and ac["D"].has_edge(uv[0], uv[1])}
        Dr = ac["D_rev"].copy()
        for u, v in closed45:
            if Dr.has_edge(v, u):
                Dr.remove_edge(v, u)
        _, paths_t0 = nx.multi_source_dijkstra(Dr, ac["sinks"], weight="travel_time_s")
        e2c = {}
        for (u, v), vt in vmap_k.items():
            for a, b in [(u, v), (v, u)]:
                for eid in ac["uv_to_eids"].get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == rdict["mahalle"]].copy().reset_index(drop=True)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]
        return rdict, ac, paths_t0, e2c, mah_rows

    # 3) Zafer F132 20/30/60 m 10 tohum zaten sumo_zafer_tampon_tohumlar_z.csv içinde kaydedildi
    buf_tasks = []

    # 1 & 2) 12 temsilci seed=48
    reps_12 = [
        ("Yakaköy", "maks", "F086"), ("Yakaköy", "P90", "F034"), ("Yakaköy", "medyan", "F009"),
        ("Zafer", "maks", "F132"), ("Zafer", "P90", "F129"), ("Zafer", "medyan", "F113"),
        ("Kaynaklar", "maks", "F360"), ("Kaynaklar", "P90", "F326"), ("Kaynaklar", "medyan", "F330"),
        ("Yıldızlar", "maks", "F232"), ("Yıldızlar", "P90", "F231"), ("Yıldızlar", "medyan", "F201"),
    ]
    rep_tasks = []
    meta_by_rid = {}
    for mah, rep_tip, rid in reps_12:
        rdict, ac, paths_t0, e2c, mah_rows = prep_run(rid, 30.0)
        meta_by_rid[rid] = (ac["net_xml"], e2c)
        rep_tasks.append({
            "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "buf_m": 30.0, "seed": 48,
            "port": 25100 + len(rep_tasks),
            "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "paths_t0": paths_t0,
            "base_paths": ac["base_paths"], "uv_to_eid": ac["uv_to_eid"], "eid_to_close_s": e2c,
        })

    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        cong_res = list(ex.map(worker_congested, rep_tasks))

    # Çiftleri topla (12 temsilci, seed=48)
    pairs_by_rid: dict[str, set[tuple[str, str]]] = {}
    for r in cong_res:
        s = pairs_by_rid.setdefault(r["run_id"], set())
        for _, fe, le, _ in r["arrived_records"]:
            s.add((fe, le))

    base_batch_tasks = []
    pair_tasks = []
    for _, _, rid in reps_12:
        net_xml, e2c = meta_by_rid[rid]
        plist = sorted(pairs_by_rid[rid])
        for b_idx in range(0, len(plist), 15):
            base_batch_tasks.append((rid, str(net_xml), plist[b_idx : b_idx + 15], b_idx))
        cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
        for idx, (fe, le) in enumerate(plist):
            pair_tasks.append((rid, str(net_xml), fe, le, cs, f"{rid}_{idx}", 26000 + len(pair_tasks)))

    base_times: dict[str, dict[tuple[str, str], tuple[float, str]]] = {}
    closed_times: dict[str, dict[tuple[str, str], tuple[float, str]]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for rid, d in ex.map(worker_base_batch, base_batch_tasks):
            base_times.setdefault(rid, {}).update(d)
        for rid, pair_uv, val in ex.map(worker_closed_pair_complete, pair_tasks):
            closed_times.setdefault(rid, {})[pair_uv] = val

    out_rows = []
    for r in cong_res:
        rid = r["run_id"]
        bt = base_times[rid]
        ct = closed_times[rid]

        n_arr = len(r["arrived_records"])
        neg_b = 0
        neg_c = 0
        nan_drop = 0
        sink_mismatch = 0

        a_all, b_all, c_all = [0.0] * r["n_C_zero"], [0.0] * r["n_C_zero"], [0.0] * r["n_C_zero"]
        a_flt, b_flt, c_flt = [0.0] * r["n_C_zero"], [0.0] * r["n_C_zero"], [0.0] * r["n_C_zero"]

        for vn, fe, le_kal, dur_kal in r["arrived_records"]:
            t_tab, le_tab = bt.get((fe, le_kal), (np.nan, ""))
            t_bos_kap, le_kap = ct.get((fe, le_kal), (np.nan, ""))
            if not (math.isfinite(t_tab) and math.isfinite(t_bos_kap)):
                nan_drop += 1
                continue
            t_uz = t_bos_kap - t_tab
            t_kuy = dur_kal - t_bos_kap
            if t_uz < -1e-6:
                neg_b += 1
            if t_kuy < -1e-6:
                neg_c += 1
            a_all.append(t_tab)
            b_all.append(t_uz)
            c_all.append(t_kuy)

            if le_kal == le_kap == le_tab:
                a_flt.append(t_tab)
                b_flt.append(t_uz)
                c_flt.append(t_kuy)
            else:
                sink_mismatch += 1

        out_rows.append({
            "mahalle": r["mahalle"], "temsilci_tip": r["temsilci_tip"], "run_id": rid,
            "arrived_arac": n_arr, "nan_drop": nan_drop,
            "neg_b_arac": neg_b, "neg_c_arac": neg_c,
            "sink_uyumsuz_elenen": sink_mismatch, "kalan_arac": len(a_flt) - r["n_C_zero"],
            "tum_taban_maks": float(np.max(a_all)), "tum_uzama_maks": float(np.max(b_all)), "tum_kuyruk_maks": float(np.max(c_all)),
            "flt_taban_p50": float(np.median(a_flt)), "flt_taban_p90": float(np.percentile(a_flt, 90)), "flt_taban_maks": float(np.max(a_flt)),
            "flt_uzama_p50": float(np.median(b_flt)), "flt_uzama_p90": float(np.percentile(b_flt, 90)), "flt_uzama_maks": float(np.max(b_flt)),
            "flt_kuyruk_p50": float(np.median(c_flt)), "flt_kuyruk_p90": float(np.percentile(c_flt, 90)), "flt_kuyruk_maks": float(np.max(c_flt)),
        })

    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(TAB_DIR / "sumo_gecikme_3parca_filtrelenmis_z.csv", index=False)
    print("\n=== 1 & 2) SINK EŞLEŞMESİ, NEGATİF SAYIMLAR VE FİLTRELENMİŞ 3 PARÇA (seed=48) ===")
    print(df_out.round(2).to_string(index=False))
    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t_start:.2f} sn")


if __name__ == "__main__":
    main()
