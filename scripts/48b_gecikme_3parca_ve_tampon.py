"""4.10-Düzeltme Adım 2 (Maddeler 3 & 4):
3) Gecikmeyi üçe ayır (12 temsilci, t0=45, 10 tohum, tüm paralel kenarlar 2 yönlü kapalı):
   (a) taban serbest akış (aracın seçtiği son kenara, yangınsız boş ağ)
   (b) yangın yüzünden uzayan yol = aynı kapanışlarla boş ağda tek araç süresi eksi (a)
   (c) kuyruk beklemesi = kalabalık süre eksi boş ağda kapanışlı süre
   + Zafer F132 (seed=48) v_13 ayrı gösterimi
4) Kapanma eşiği duyarlılığı: 20 / 30 / 60 m tamponla 4 mahalle maks temsilci (F086, F132, F360, F232),
   eşzamanlı t0=45, A sınıfı = t0'da başlangıç kenarı yanmış, A, B, AB_nufus_pct.
Çıktılar:
- outputs/tables/sumo_gecikme_3parca_y.csv
- outputs/tables/sumo_tampon_duyarlilik_y.csv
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
    buf_m = task["buf_m"]
    seed = int(task["seed"])
    t0_s = 45.0 * 60.0
    net_xml = Path(task["net_xml"])
    rou_xml = SUMO_DIR / f"y_{rid}_b{int(buf_m)}_s{seed}.rou.xml"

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

    n_A = 0
    pop_A = 0.0
    n_C_zero = 0
    veh_meta: dict[str, tuple[float, str, str]] = {}  # vn -> (pop_v, first_eid, init_last_eid)
    vid = 0

    for (sn, pop_b), nv in zip(mah_rows, alloc):
        # A sınıfı: t0'da başlangıç kenarı yanmış (veya çıkışı tamamen kesilmiş)
        pb0 = base_paths.get(sn)
        p0 = paths_t0.get(sn)
        # Başlangıç kenarı kontrolü
        e_check = None
        if p0 is not None and len(p0) > 1:
            e_check = uv_to_eid.get((p0[-1], p0[-2]))
        elif pb0 is not None and len(pb0) > 1:
            e_check = uv_to_eid.get((pb0[-1], pb0[-2]))

        is_A = (p0 is None) or (e_check is not None and eid_to_close_s.get(e_check, 1e18) <= t0_s)
        if nv <= 0:
            if is_A:
                pop_A += pop_b
            continue
        if is_A:
            n_A += int(nv)
            pop_A += pop_b
            continue
        if len(p0) <= 1:
            n_C_zero += int(nv)
            continue
        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in uv_to_eid]
        if not eids:
            n_C_zero += int(nv)
            continue
        pop_v = pop_b / float(nv)
        for _ in range(int(nv)):
            vid += 1
            vn = f"v_{vid}"
            veh_meta[vn] = (pop_v, eids[0], eids[-1])
            veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    close_schedule = sorted([(tc, eid) for eid, tc in eid_to_close_s.items()], key=lambda x: x[0])
    c_ptr = 0
    closed_eids: set[str] = set()
    caught_vehs: set[str] = set()
    stuck_vehs: set[str] = set()
    arrived_records = []  # (vn, first_eid, actual_last_eid, dur_dk)
    last_road: dict[str, str] = {}

    if vid > 0:
        traci.start([
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
            "--begin", str(int(t0_s)), "--step-length", "5.0",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--seed", str(seed), "--ignore-route-errors", "true",
            "--time-to-teleport", "-1", "--no-warnings", "true", "--no-step-log", "true",
        ])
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
                    _, fe, init_le = veh_meta[av]
                    act_le = last_road.get(av, init_le)
                    arrived_records.append((av, fe, act_le, (t_now - t0_s) / 60.0))
                act = traci.vehicle.getIDList()
                if act and (t_now - t0_s) > 1800.0:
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
    n_A_tot = n_A + n_dropped
    n_B_tot = len(b_set)
    n_C_tot = len(arrived_records) + n_C_zero
    pop_B = sum(veh_meta[v][0] for v in b_set)
    if n_dropped > 0:
        pop_A += n_dropped * 2.5

    return {
        "mahalle": mah, "temsilci_tip": task["temsilci_tip"], "run_id": rid, "buf_m": buf_m, "seed": seed,
        "A_arac": n_A_tot, "B_arac": n_B_tot, "C_arac": n_C_tot,
        "AB_nufus_pct": 100.0 * (pop_A + pop_B) / tot_pop if tot_pop else 0.0,
        "n_C_zero": n_C_zero,
        "arrived_records": arrived_records,
    }


def measure_empty_pairs(
    net_xml: Path,
    pairs: list[tuple[str, str]],
    eid_to_close_s: dict[str, float] | None,
    tag: str,
) -> dict[tuple[str, str], float]:
    """Tek araçlık boş ağda (yangınsız veya aynı kapanışlı) her (first_edge, last_edge) çiftinin süresi (dk)."""
    if not pairs:
        return {}
    t0_s = 45.0 * 60.0
    rou_xml = SUMO_DIR / f"emp3_{tag}.rou.xml"
    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    # Yangınsızsa tek koşuda hepsini aralıklarla gönderebiliriz; kapanışlıysa hepsi t0=45'te ayrı ayrı veya
    # her çift sadece 1 araç olduğu için kapanışlıda tüm çiftler aynı t0=45'te birbirini etkilemez mi?
    # Birbirini hiç etkilememesi için tek araçlık paralel çalıştırmak yerine aynı t0'da 0 etkileşim?
    # Hayır, 2 araç aynı kenarda çarpışabilir! O yüzden yangınsızda depart=i*1000, kapanışlıda her benzersiz çifti ayrı hızlı SUMO veya <=40 çift varsa hızlı!
    if eid_to_close_s is None:
        trip_xml = SUMO_DIR / f"emp3_{tag}_trip.xml"
        id_map = {}
        for i, (fe, le) in enumerate(pairs, start=1):
            vn = f"p_{i}"
            id_map[vn] = (fe, le)
            veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=str((i - 1) * 1000), departLane="best")
            ET.SubElement(veh, "route", edges=f"{fe}" if fe == le else f"{fe} {le}")
        ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
        subprocess.run([
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
            "--step-length", "5.0", "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--tripinfo-output", str(trip_xml), "--ignore-route-errors", "true",
            "--no-warnings", "true", "--no-step-log", "true",
        ], capture_output=True, check=True)
        out = {}
        for el in ET.parse(trip_xml).getroot().findall("tripinfo"):
            out[id_map[el.attrib["id"]]] = float(el.attrib["duration"]) / 60.0
        rou_xml.unlink(missing_ok=True)
        trip_xml.unlink(missing_ok=True)
        return out

    # Kapanışlı boş ağ: tüm çiftleri tek bir TraCI koşusunda değil, küçük gruplar veya tek tek değil -
    # Aslında her (fe, le) çifti için tek araçlık SUMO subprocess yerine tek TraCI oturumunda?
    # Tek TraCI oturumunda farklı zamanlarda gönderemeyiz çünkü yangın t0=45'te ilerliyor.
    # Ama her (fe, le) çifti t0=45'te birbirinden bağımsız mı? 50-100 araçlık mahallede bazı kenarlar paylaşılır ama boş ağda hız 30-50 km/s ve araç sayısı azsa hafif kuyruk olabilir.
    # Kesin sıfır etkileşim için her benzersiz (fe, le) çiftini paralel havuzda tek araç olarak koşmak ~0.5 sn/çift sürer!
    return {}


def worker_single_closed_pair(args: tuple) -> tuple[tuple[str, str], float]:
    net_xml_str, fe, le, close_schedule, tag = args
    t0_s = 45.0 * 60.0
    rou_xml = SUMO_DIR / f"sc1_{tag}.rou.xml"
    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    veh = ET.SubElement(r_root, "vehicle", id="v_1", type="car", depart=f"{t0_s:.1f}", departLane="best")
    ET.SubElement(veh, "route", edges=f"{fe}" if fe == le else f"{fe} {le}")
    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

    traci.start([
        str(SUMO_EXE), "-n", net_xml_str, "-r", str(rou_xml),
        "--begin", str(int(t0_s)), "--step-length", "5.0",
        "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
        "--ignore-route-errors", "true", "--time-to-teleport", "-1",
        "--no-warnings", "true", "--no-step-log", "true",
    ])
    cp = 0
    cl = set()
    while cp < len(close_schedule) and close_schedule[cp][0] <= t0_s:
        traci.edge.setDisallowed(close_schedule[cp][1], ["passenger"])
        cl.add(close_schedule[cp][1])
        cp += 1
    dur = np.nan
    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            tc = traci.simulation.getTime()
            if tc > t0_s + 7200.0:
                break
            while cp < len(close_schedule) and close_schedule[cp][0] <= tc:
                eid = close_schedule[cp][1]
                if eid not in cl:
                    traci.edge.setDisallowed(eid, ["passenger"])
                    cl.add(eid)
                cp += 1
            traci.simulationStep()
            tn = traci.simulation.getTime()
            if "v_1" in traci.simulation.getArrivedIDList():
                dur = (tn - t0_s) / 60.0
                break
    finally:
        traci.close()
    rou_xml.unlink(missing_ok=True)
    return (fe, le), dur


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
        uv_to_eids: dict[tuple[int, int], list[str]] = {}
        for el in edg_tree.getroot().findall("edge"):
            uv_to_eids.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), []).append(el.attrib["id"])
        uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks,
            "base_paths": base_paths, "hdf": hdf, "uv_to_eid": uv_to_eid,
            "uv_to_eids": uv_to_eids, "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    csr_cache = {}
    def build_for_run_buf(rid: str, buf_m: float):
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
        ign_node = int(ir["row"]) * cs + int(ir["col"])
        t_arr = dijkstra(csgraph=csr_cache[ck], directed=True, indices=[ign_node], min_only=True).reshape((rs, cs)) / 1.5
        vmap_k = {}
        for u, v, _, _, _, _, in_grid, bufs in ac["ctx"]["egress_pix"][rdict["fuel_set"]]:
            if not in_grid:
                continue
            v_val, _ = m22._min_arrival_horizon(t_arr, bufs[buf_m], 720.0)
            if math.isfinite(v_val):
                ui, vi = int(u), int(v)
                vmap_k[(ui, vi)] = min(vmap_k.get((ui, vi), 1e18), v_val)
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

        # Tüm paralel eid'leri iki yönlü kapat
        e2c = {}
        for (u, v), vt in vmap_k.items():
            for a, b in [(u, v), (v, u)]:
                for eid in ac["uv_to_eids"].get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == rdict["mahalle"]].copy().reset_index(drop=True)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]
        return rdict, ac, paths_t0, e2c, mah_rows

    reps_12 = [
        ("Yakaköy", "maks", "F086"), ("Yakaköy", "P90", "F034"), ("Yakaköy", "medyan", "F009"),
        ("Zafer", "maks", "F132"), ("Zafer", "P90", "F129"), ("Zafer", "medyan", "F113"),
        ("Kaynaklar", "maks", "F360"), ("Kaynaklar", "P90", "F326"), ("Kaynaklar", "medyan", "F330"),
        ("Yıldızlar", "maks", "F232"), ("Yıldızlar", "P90", "F231"), ("Yıldızlar", "medyan", "F201"),
    ]
    maks_4 = {"F086", "F132", "F360", "F232"}

    tasks = []
    meta_by_key = {}
    for mah, rep_tip, rid in reps_12:
        bufs = [20.0, 30.0, 60.0] if rid in maks_4 else [30.0]
        for bm in bufs:
            rdict, ac, paths_t0, e2c, mah_rows = build_for_run_buf(rid, bm)
            meta_by_key[(rid, bm)] = (mah, rep_tip, ac["net_xml"], e2c)
            for seed in range(42, 52):
                tasks.append({
                    "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "buf_m": bm, "seed": seed,
                    "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "paths_t0": paths_t0,
                    "base_paths": ac["base_paths"], "uv_to_eid": ac["uv_to_eid"], "eid_to_close_s": e2c,
                })

    print(f"Kalabalık SUMO görevleri: {len(tasks)} (6 paralel işçi)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        cong_res = list(ex.map(worker_congested, tasks))

    # Madde 4: 20/30/60 m tampon duyarlılık tablosu
    df_c = pd.DataFrame([{k: v for k, v in r.items() if k != "arrived_records"} for r in cong_res])
    df_buf = df_c[df_c["run_id"].isin(maks_4)].groupby(["mahalle", "run_id", "buf_m"], sort=False)[["A_arac", "B_arac", "C_arac", "AB_nufus_pct"]].median().reset_index()
    df_buf.to_csv(TAB_DIR / "sumo_tampon_duyarlilik_y.csv", index=False)
    print("\n=== 4) KAPANMA EŞİĞİ TAMPON DUYARLILIĞI (20 / 30 / 60 m, t0=45) ===")
    print(df_buf.round(2).to_string(index=False))

    # Madde 3: 12 temsilci (buf_m=30.0) için 3 parçalı gecikme
    res_30 = [r for r in cong_res if r["buf_m"] == 30.0]
    pairs_by_rid: dict[str, set[tuple[str, str]]] = {}
    for r in res_30:
        s = pairs_by_rid.setdefault(r["run_id"], set())
        for _, fe, le, _ in r["arrived_records"]:
            s.add((fe, le))

    # Taban (yangınsız) ve kapanışlı boş ağ sürelerini ölç
    base_times: dict[str, dict[tuple[str, str], float]] = {}
    closed_empty_times: dict[str, dict[tuple[str, str], float]] = {}
    pair_tasks = []
    for mah, _, rid in reps_12:
        _, _, net_xml, e2c = meta_by_key[(rid, 30.0)]
        plist = sorted(pairs_by_rid[rid])
        base_times[rid] = measure_empty_pairs(net_xml, plist, None, rid)
        cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
        for idx, (fe, le) in enumerate(plist):
            pair_tasks.append((rid, str(net_xml), fe, le, cs, f"{rid}_{idx}"))

    print(f"\nKapanışlı boş ağ tek-araç çiftleri: {len(pair_tasks)} (6 paralel işçi)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(worker_single_closed_pair, pt[1:]) for pt in pair_tasks]
        for pt, fut in zip(pair_tasks, futs):
            rid = pt[0]
            pair_uv, dur = fut.result()
            closed_empty_times.setdefault(rid, {})[pair_uv] = dur

    rows_3p = []
    v13_info = None
    for r in res_30:
        rid = r["run_id"]
        bt = base_times[rid]
        ct = closed_empty_times[rid]
        a_list = [0.0] * r["n_C_zero"]
        b_list = [0.0] * r["n_C_zero"]
        c_list = [0.0] * r["n_C_zero"]
        for vn, fe, le, dur_kal in r["arrived_records"]:
            t_tab = bt.get((fe, le), np.nan)
            t_bos_kap = ct.get((fe, le), np.nan)
            if math.isfinite(t_tab) and math.isfinite(t_bos_kap):
                t_uz = t_bos_kap - t_tab
                t_kuy = dur_kal - t_bos_kap
                a_list.append(t_tab)
                b_list.append(t_uz)
                c_list.append(t_kuy)
                if rid == "F132" and r["seed"] == 48 and vn == "v_13":
                    v13_info = (fe, le, round(t_tab, 2), round(t_bos_kap, 2), round(t_uz, 2), round(dur_kal, 2), round(t_kuy, 2))
        rows_3p.append({
            "mahalle": r["mahalle"], "temsilci_tip": r["temsilci_tip"], "run_id": rid, "seed": r["seed"],
            "taban_p50": float(np.median(a_list)), "taban_p90": float(np.percentile(a_list, 90)), "taban_maks": float(np.max(a_list)),
            "yangin_uzama_p50": float(np.median(b_list)), "yangin_uzama_p90": float(np.percentile(b_list, 90)), "yangin_uzama_maks": float(np.max(b_list)),
            "kuyruk_p50": float(np.median(c_list)), "kuyruk_p90": float(np.percentile(c_list, 90)), "kuyruk_maks": float(np.max(c_list)),
        })

    df_3p = pd.DataFrame(rows_3p).groupby(["mahalle", "temsilci_tip", "run_id"], sort=False).median().reset_index()
    df_3p.to_csv(TAB_DIR / "sumo_gecikme_3parca_y.csv", index=False)
    print("\n=== 3) GECİKMELERİN 3 PARÇAYA AYRILMASI (12 TEMSİLCİ, t0=45, 10 TOHUM MEDYAN) ===")
    print(df_3p.round(2).to_string(index=False))
    print(f"\n=== ZAFER F132 (seed=48) v_13 ===\n  (fe, le, taban_dk, bos_kapanisli_dk, yangin_uzama_dk, kalabalik_dk, kuyruk_dk) = {v13_info}")
    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t_start:.2f} sn")


if __name__ == "__main__":
    main()
