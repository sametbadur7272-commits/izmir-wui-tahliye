"""GOREV 58 (2. kisim) - L3:
Ortak kurallar: --step-length 1.0, uyarilar acik, --collision.action warn,
statistic/collision/tripinfo, dusen ayri sinif (B'ye veya A_init'e eklenmez),
timeLoss/waitingTime/departDelay P50/P90 ve t95_cikis_dk.
Kapsam:
- L3a: 52b_s1 (12 temsilci x t0={30,45,60} x 10 tohum = 360 kosu) -> sumo_tek_tanim_tablosu_s1.csv
- L3b: 54c_s1 (12 temsilci x t0=45 x K0/K1/K2 x 10 tohum = 360 kosu) -> sumo_cikis_dagitimi_duyarlilik_s1.csv
- L3c: 55n_s1 (k in {1.5, 3.0, 4.5} x 12 temsilci x t0=45 x 10 tohum = 360 kosu) -> sumo_k_duyarlilik_tek_tanim_s1.csv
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
CELL_DIR = TAB_DIR / "g58_l3_cells"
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


def run_sumo_s1_worker(task: dict) -> dict:
    tag = task["tag"]
    mah = task["mahalle"]
    t0_min = float(task["t0_min"])
    t0_s = t0_min * 60.0
    kural = task["kural"]
    seed = int(task["seed"])
    port = int(task["port"])
    net_xml = Path(task["net_xml"])

    rou_xml = CELL_DIR / f"{tag}.rou.xml"
    stat_xml = CELL_DIR / f"{tag}_stat.xml"
    coll_xml = CELL_DIR / f"{tag}_coll.xml"
    trip_xml = CELL_DIR / f"{tag}_trip.xml"

    mah_rows = task["mah_rows"]
    pops = np.array([r[1] for r in mah_rows], dtype=float)
    tot_pop = float(np.sum(pops))
    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, 2.5, rng)

    sn_options = task["sn_options"]
    sn_is_A = task["sn_is_A"]
    eid_to_close_s = task["eid_to_close_s"]

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    n_A_init, pop_A_init, n_C_zero, vid = 0, 0.0, 0, 0
    veh_pop = {}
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
            veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(chosen_eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    cs = sorted([(tc, eid) for eid, tc in eid_to_close_s.items()], key=lambda x: x[0])
    cp, cl = 0, set()
    caught, stuck = set(), set()
    arrived = 0
    max_q = 0

    if vid > 0:
        traci.start([
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
            "--begin", str(int(t0_s)), "--step-length", "1.0",
            "--collision.action", "warn",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--seed", str(seed), "--ignore-route-errors", "true", "--time-to-teleport", "-1",
            "--statistic-output", str(stat_xml),
            "--collision-output", str(coll_xml),
            "--tripinfo-output", str(trip_xml),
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
                    if int(round(tn)) % 5 == 0:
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

    b_set = caught | stuck
    n_dropped = max(0, vid - arrived - len(b_set))
    pop_B = sum(veh_pop[v] for v in b_set)
    pop_drop = n_dropped * 2.5
    tot_arac = n_A_init + n_dropped + len(b_set) + arrived + n_C_zero

    return {
        "stage": task["stage"], "k": task["k"], "mahalle": mah, "temsilci_tip": task["temsilci_tip"],
        "run_id": task["run_id"], "kural": kural, "t0_min": int(t0_min), "seed": seed,
        "durum": "gecerli" if (n_coll == 0 and n_tele == 0) else "gecersiz",
        "carpisma": n_coll, "isinlanma": n_tele,
        "A_init": n_A_init, "dusen": n_dropped, "B": len(b_set),
        "C_sinif": arrived + n_C_zero, "cikan_arac": arrived, "toplam_arac": tot_arac,
        "AB_nufus_pct": 100.0 * (pop_A_init + pop_drop + pop_B) / tot_pop if tot_pop else 0.0,
        "B_nufus_pct": 100.0 * pop_B / tot_pop if tot_pop else 0.0,
        "timeLoss_p50_dk": float(np.median(tloss)) if tloss else np.nan,
        "timeLoss_p90_dk": float(np.percentile(tloss, 90)) if tloss else np.nan,
        "waitingTime_p50_dk": float(np.median(wtime)) if wtime else np.nan,
        "waitingTime_p90_dk": float(np.percentile(wtime, 90)) if wtime else np.nan,
        "departDelay_p50_dk": float(np.median(ddelay)) if ddelay else np.nan,
        "departDelay_p90_dk": float(np.percentile(ddelay, 90)) if ddelay else np.nan,
        "t95_cikis_dk": float(np.percentile(arrs, 95)) if arrs else np.nan,
        "maks_kuyruk_arac": max_q,
    }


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


def main() -> None:
    t_all0 = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")
    reps_55n = pd.read_csv(TAB_DIR / "sumo_k_duyarlilik_temsilciler.csv")

    area_cache = {}
    for area in ["bornova_yakakoy", "buca"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        hdf, _ = m26.build_area_household_routes(area)
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eids = {}
        for el in edg_tree.getroot().findall("edge"):
            uv_to_eids.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), []).append(el.attrib["id"])
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "hdf": hdf,
            "uv_to_eid": {k: v[0] for k, v in uv_to_eids.items()},
            "uv_to_eids": uv_to_eids, "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    csr_cache = {}
    vmap_cache = {}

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
            if ac["D"].has_edge(v, u):
                vbi[(v, u)] = min(vbi.get((v, u), 1e18), vt)
        e2c = {}
        for (u, v), vt in vm.items():
            for a, b in [(u, v), (v, u)]:
                for eid in ac["uv_to_eids"].get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)
        vmap_cache[key] = (vbi, e2c)
        return vbi, e2c

    reps_12 = [
        ("Yakaköy", "maks", "F086"), ("Yakaköy", "P90", "F034"), ("Yakaköy", "medyan", "F009"),
        ("Zafer", "maks", "F132"), ("Zafer", "P90", "F129"), ("Zafer", "medyan", "F113"),
        ("Kaynaklar", "maks", "F360"), ("Kaynaklar", "P90", "F326"), ("Kaynaklar", "medyan", "F330"),
        ("Yıldızlar", "maks", "F232"), ("Yıldızlar", "P90", "F231"), ("Yıldızlar", "medyan", "F201"),
    ]

    def run_stage(stage_name: str, tasks: list[dict], out_csv: Path, grp_cols: list[str], out_med_csv: Path):
        if out_csv.exists():
            print(f"SKIP {stage_name}: {out_csv.name} mevcut.", flush=True)
            return
        t0 = time.perf_counter()
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {stage_name}: {len(tasks)} SUMO kosusu (6 isci)...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
            res = list(ex.map(run_sumo_s1_worker, tasks))
        df = pd.DataFrame(res)
        df.to_csv(out_csv, index=False)
        n_bad = int((df["durum"] == "gecersiz").sum())
        num_cols = ["A_init", "dusen", "B", "C_sinif", "cikan_arac", "toplam_arac", "AB_nufus_pct", "B_nufus_pct",
                    "timeLoss_p50_dk", "timeLoss_p90_dk", "waitingTime_p50_dk", "waitingTime_p90_dk",
                    "departDelay_p50_dk", "departDelay_p90_dk", "t95_cikis_dk", "maks_kuyruk_arac"]
        df_med = df.groupby(grp_cols, sort=False)[num_cols].median().reset_index()
        df_med.to_csv(out_med_csv, index=False)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] DONE {stage_name}: {len(df)} kosu, gecersiz={n_bad}, sure={time.perf_counter()-t0:.1f}s", flush=True)

    # L3a: 52b_s1 (t0=30, 45, 60; k=1.5; K0; 10 tohum)
    tasks_a = []
    for mah, rt, rid in reps_12:
        area = "bornova_yakakoy" if mah == "Yakaköy" else "buca"
        ac = area_cache[area]
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in ac["hdf"][ac["hdf"]["mahalle"] == mah].itertuples(index=False)]
        vbi, e2c = get_vmap(rid, 1.5)
        for t0_v in [30.0, 45.0, 60.0]:
            opts, is_A = prep_options(ac, mah_rows, vbi, e2c, t0_v)
            for seed in range(42, 52):
                tasks_a.append({
                    "stage": "L3a_52b", "tag": f"l3a_{rid}_t{int(t0_v)}_s{seed}", "k": 1.5,
                    "mahalle": mah, "temsilci_tip": rt, "run_id": rid, "kural": "K0", "t0_min": t0_v,
                    "seed": seed, "port": 41000 + (len(tasks_a) % 1000), "net_xml": str(ac["net_xml"]),
                    "mah_rows": mah_rows, "sn_options": opts, "sn_is_A": is_A, "eid_to_close_s": e2c,
                })
    run_stage("L3a_52b_s1", tasks_a, CELL_DIR / "l3a_tohumlar_s1.csv", ["mahalle", "temsilci_tip", "run_id", "t0_min"], TAB_DIR / "sumo_tek_tanim_tablosu_s1.csv")

    # L3b: 54c_s1 (t0=45; k=1.5; K0/K1/K2; 10 tohum)
    tasks_b = []
    for mah, rt, rid in reps_12:
        area = "bornova_yakakoy" if mah == "Yakaköy" else "buca"
        ac = area_cache[area]
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in ac["hdf"][ac["hdf"]["mahalle"] == mah].itertuples(index=False)]
        vbi, e2c = get_vmap(rid, 1.5)
        opts, is_A = prep_options(ac, mah_rows, vbi, e2c, 45.0)
        for kural in ["K0", "K1", "K2"]:
            for seed in range(42, 52):
                tasks_b.append({
                    "stage": "L3b_54c", "tag": f"l3b_{rid}_{kural}_s{seed}", "k": 1.5,
                    "mahalle": mah, "temsilci_tip": rt, "run_id": rid, "kural": kural, "t0_min": 45.0,
                    "seed": seed, "port": 42000 + (len(tasks_b) % 1000), "net_xml": str(ac["net_xml"]),
                    "mah_rows": mah_rows, "sn_options": opts, "sn_is_A": is_A, "eid_to_close_s": e2c,
                })
    run_stage("L3b_54c_s1", tasks_b, CELL_DIR / "l3b_tohumlar_s1.csv", ["mahalle", "temsilci_tip", "run_id", "kural"], TAB_DIR / "sumo_cikis_dagitimi_duyarlilik_s1.csv")

    # L3c: 55n_s1 (k=1.5, 3.0, 4.5; t0=45; K0; 10 tohum)
    tasks_c = []
    for r in reps_55n.itertuples(index=False):
        k_val, mah, rt, rid = float(r.k), str(r.mahalle), str(r.temsilci_tip), str(r.run_id)
        area = "bornova_yakakoy" if mah == "Yakaköy" else "buca"
        ac = area_cache[area]
        mah_rows = [(int(x.snap_node), float(x.pop_area_bina)) for x in ac["hdf"][ac["hdf"]["mahalle"] == mah].itertuples(index=False)]
        vbi, e2c = get_vmap(rid, k_val)
        opts, is_A = prep_options(ac, mah_rows, vbi, e2c, 45.0)
        for seed in range(42, 52):
            tasks_c.append({
                "stage": "L3c_55n", "tag": f"l3c_k{int(round(k_val*10))}_{rid}_s{seed}", "k": k_val,
                "mahalle": mah, "temsilci_tip": rt, "run_id": rid, "kural": "K0", "t0_min": 45.0,
                "seed": seed, "port": 43000 + (len(tasks_c) % 1000), "net_xml": str(ac["net_xml"]),
                "mah_rows": mah_rows, "sn_options": opts, "sn_is_A": is_A, "eid_to_close_s": e2c,
            })
    run_stage("L3c_55n_s1", tasks_c, CELL_DIR / "l3c_tohumlar_s1.csv", ["k", "mahalle", "temsilci_tip", "run_id"], TAB_DIR / "sumo_k_duyarlilik_tek_tanim_s1.csv")

    print(f"=== L3 TAMAMLANDI ({time.perf_counter()-t_all0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
