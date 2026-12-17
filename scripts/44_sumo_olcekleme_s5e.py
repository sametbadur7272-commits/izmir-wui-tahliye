"""4.10-Ölçekleme Adım 3 (Madde 7):
S5E_f, waf=1.00, k=1.5:
- 4 mahallenin her biri için 4.8'deki en ağır (maks), P90 ve medyan temsilci koşuyu seç
- t0 = 30, 45, 60 dk, çıkış seçeneği (a) eşzamanlı, ppv = 2.5, 10 tohum (42..51)
- Toplam 4 × 3 × 3 × 10 = 360 SUMO koşusu (paralel işçi havuzu ile)
Çıktılar:
- outputs/tables/sumo_olcekleme_tohumlar_u.csv
- outputs/tables/sumo_olcekleme_ozet_u.csv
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


def get_empty_road_times(
    mah_df: pd.DataFrame,
    paths: dict,
    uv_to_eid: dict[tuple[int, int], str],
    net_xml: Path,
    tag: str,
) -> dict[int, float]:
    rou_xml = SUMO_DIR / f"emp_{tag}.rou.xml"
    trip_xml = SUMO_DIR / f"emp_{tag}_trip.xml"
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
        vname = f"e_{vid}"
        vid_to_sn[vname] = sn
        veh = ET.SubElement(r_root, "vehicle", id=vname, type="car", depart=str((vid - 1) * 1000), departSpeed="max")
        ET.SubElement(veh, "route", edges=" ".join(eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    out = {sn: 0.0 for sn in sn_zero}
    if vid > 0:
        subprocess.run(
            [str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml), "--tripinfo-output", str(trip_xml), "--no-warnings", "true", "--no-step-log", "true"],
            capture_output=True, text=True, check=True,
        )
        for el in ET.parse(trip_xml).getroot().findall("tripinfo"):
            out[vid_to_sn[el.attrib["id"]]] = float(el.attrib["duration"]) / 60.0
    rou_xml.unlink(missing_ok=True)
    trip_xml.unlink(missing_ok=True)
    return out


def eval_48_run(
    D: nx.DiGraph,
    D_rev: nx.DiGraph,
    sinks: set[int],
    mah_df: pd.DataFrame,
    vmap_k: dict[tuple[int, int], float],
    t0: float,
) -> tuple[float, dict[int, list[int]]]:
    vmap_bi = dict(vmap_k)
    for (u, v), vt in list(vmap_k.items()):
        if D.has_edge(v, u):
            vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)

    closed = {uv for uv, vt in vmap_bi.items() if vt <= t0 and D.has_edge(uv[0], uv[1])}
    if not closed:
        dists, paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
    else:
        Dr = D_rev.copy()
        for u, v in closed:
            if Dr.has_edge(v, u):
                Dr.remove_edge(v, u)
        dists, paths = nx.multi_source_dijkstra(Dr, sinks, weight="travel_time_s")

    tot_pop = float(mah_df["pop_area_bina"].sum())
    fail_pop = 0.0
    for sr in mah_df.itertuples(index=False):
        sn = int(sr.snap_node)
        if sn not in dists:
            fail_pop += float(sr.pop_area_bina)
        else:
            p = paths[sn]
            tc = t0
            for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                tc += float(D[a][b]["travel_time_s"]) / 60.0
                vt = vmap_bi.get((a, b))
                if vt is not None and vt <= tc:
                    fail_pop += float(sr.pop_area_bina)
                    break
    return 100.0 * fail_pop / tot_pop, paths


def run_single_sumo(task: dict) -> dict:
    t_run = time.perf_counter()
    mah = task["mahalle"]
    area = task["area"]
    rep_tip = task["temsilci_tip"]
    run_id = task["run_id"]
    t0 = float(task["t0_min"])
    t0_s = t0 * 60.0
    seed = int(task["seed"])
    net_xml = Path(task["net_xml"])
    rou_xml = SUMO_DIR / f"sc_{mah}_{rep_tip}_t{int(t0)}_s{seed}.rou.xml"

    mah_df_rows = task["mah_rows"]  # list of (snap_node, pop_area_bina)
    pops = np.array([r[1] for r in mah_df_rows], dtype=float)
    tot_pop = float(np.sum(pops))
    ppv = 2.5

    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, ppv, rng)

    paths_t0: dict[int, list[int]] = task["paths_t0"]
    uv_to_eid: dict[tuple[int, int], str] = task["uv_to_eid"]
    eid_to_close_s: dict[str, float] = task["eid_to_close_s"]
    emp_sn_times: dict[int, float] = task["emp_sn_times"]

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    n_A = 0
    pop_A = 0.0
    n_C_zero = 0
    durs_C = []
    delays_C = []
    veh_meta: dict[str, tuple[float, float]] = {}
    watch_eids_set: set[str] = set()
    vid = 0

    for (sn, pop_b), n_veh in zip(mah_df_rows, alloc):
        if n_veh <= 0:
            continue
        pop_v = pop_b / float(n_veh)
        p_open = paths_t0.get(sn)
        if p_open is None:
            n_A += int(n_veh)
            pop_A += pop_b
            continue
        if len(p_open) <= 1:
            n_C_zero += int(n_veh)
            durs_C.extend([0.0] * int(n_veh))
            delays_C.extend([0.0] * int(n_veh))
            continue
        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p_open[1:]), reversed(p_open[:-1])) if (a, b) in uv_to_eid]
        if not eids:
            n_C_zero += int(n_veh)
            durs_C.extend([0.0] * int(n_veh))
            delays_C.extend([0.0] * int(n_veh))
            continue
        if eid_to_close_s.get(eids[0], 1e18) <= t0_s:
            n_A += int(n_veh)
            pop_A += pop_b
            continue
        watch_eids_set.update(eids)
        for _ in range(int(n_veh)):
            vid += 1
            vname = f"v_{vid}"
            veh_meta[vname] = (pop_v, emp_sn_times.get(sn, 0.0))
            veh = ET.SubElement(r_root, "vehicle", id=vname, type="car", depart=f"{t0_s:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

    close_schedule = sorted([(tc, eid) for eid, tc in eid_to_close_s.items()], key=lambda x: x[0])
    c_ptr = 0
    closed_eids: set[str] = set()
    caught_vehs: set[str] = set()
    stuck_vehs: set[str] = set()
    arrived_C = 0
    watch_eids = sorted(watch_eids_set)
    max_halt = 0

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
                for av in traci.simulation.getArrivedIDList():
                    arrived_C += 1
                    dur_dk = (t_now - t0_s) / 60.0
                    durs_C.append(dur_dk)
                    _, emp_dk = veh_meta[av]
                    delays_C.append(dur_dk - emp_dk)
                if watch_eids:
                    nh = sum(traci.edge.getLastStepHaltingNumber(e) for e in watch_eids)
                    if nh > max_halt:
                        max_halt = nh
                act = traci.vehicle.getIDList()
                if act and (t_now - t0_s) > 1200.0:
                    if all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                        stuck_vehs.update(act)
                        break
                if not act and c_ptr >= len(close_schedule):
                    break
        finally:
            traci.close()

    rou_xml.unlink(missing_ok=True)
    sn_kosu = time.perf_counter() - t_run

    n_entered = len(veh_meta)
    n_dropped_extra = max(0, n_entered - arrived_C - len(caught_vehs | stuck_vehs))
    n_A_tot = n_A + n_dropped_extra
    n_B_tot = len(caught_vehs | stuck_vehs)
    n_C_tot = arrived_C + n_C_zero
    tot_v = n_A_tot + n_B_tot + n_C_tot
    pop_B = sum(veh_meta[v][0] for v in (caught_vehs | stuck_vehs))

    return {
        "mahalle": mah,
        "area": area,
        "temsilci_tip": rep_tip,
        "run_id": run_id,
        "point_id": task["point_id"],
        "t0_min": int(t0),
        "seed": seed,
        "sn_kosu": sn_kosu,
        "toplam_arac": tot_v,
        "A_arac": n_A_tot,
        "B_arac": n_B_tot,
        "C_arac": n_C_tot,
        "AB_arac_pct": 100.0 * (n_A_tot + n_B_tot) / tot_v if tot_v else 0.0,
        "AB_nufus_pct": 100.0 * (pop_A + pop_B) / tot_pop if tot_pop else 0.0,
        "ff48_nufus_pct": task["ff48_nufus_pct"],
        "bireysel_p50_dk": float(np.median(durs_C)) if durs_C else np.nan,
        "bireysel_p90_dk": float(np.percentile(durs_C, 90)) if durs_C else np.nan,
        "gecikme_p50_dk": float(np.median(delays_C)) if delays_C else np.nan,
        "gecikme_p90_dk": float(np.percentile(delays_C, 90)) if delays_C else np.nan,
        "maks_kuyruk_arac": int(max_halt),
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
        uv_to_eid: dict[tuple[int, int], str] = {}
        for el in edg_tree.getroot().findall("edge"):
            uv_to_eid.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), el.attrib["id"])

        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks,
            "base_paths": base_paths, "hdf": hdf, "uv_to_eid": uv_to_eid,
            "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    # Her mahalle için 96 koşunun waf=1.00, k=1.5, t0=45 dk 4.8 skorunu hesapla
    tasks = []
    rep_info = []
    for mah in ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]:
        sub = mat_f[mat_f["mahalle"] == mah].copy()
        area = str(sub["area"].iloc[0])
        ac = area_cache[area]
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        emp_sn = get_empty_road_times(mah_df, ac["base_paths"], ac["uv_to_eid"], ac["net_xml"], f"sc_{mah}")

        scored = []
        vmap_by_rid = {}
        for row in sub.itertuples(index=False):
            rcfg = row._asdict()
            rcfg["forest_waf"] = 1.00
            csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rcfg)
            rows, cols = ac["ctx"]["shape"]
            ir = ign_f.loc[row.point_id]
            ign_node = int(ir["row"]) * cols + int(ir["col"])
            t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[ign_node], min_only=True).reshape((rows, cols)) / 1.5
            vmap_k: dict[tuple[int, int], float] = {}
            for u, v, _, _, _, _, in_grid, bufs in ac["ctx"]["egress_pix"][row.fuel_set]:
                if not in_grid:
                    continue
                v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
                if math.isfinite(v30):
                    ui, vi = int(u), int(v)
                    vmap_k[(ui, vi)] = min(vmap_k.get((ui, vi), 1e18), v30)
            p45, _ = eval_48_run(ac["D"], ac["D_rev"], ac["sinks"], mah_df, vmap_k, 45.0)
            vmap_by_rid[row.run_id] = (vmap_k, row.point_id)
            scored.append((p45, row.run_id, row.point_id))

        vals = np.array([s[0] for s in scored])
        p90_val = float(np.percentile(vals, 90))
        med_val = float(np.median(vals))

        idx_max = int(np.argmax(vals))
        idx_p90 = int(np.argmin(np.abs(vals - p90_val)))
        idx_med = int(np.argmin(np.abs(vals - med_val)))

        picks = [("maks", scored[idx_max]), ("P90", scored[idx_p90]), ("medyan", scored[idx_med])]
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]

        for rep_tip, (p45_val, rid, pid) in picks:
            rep_info.append({"mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "point_id": pid, "ff48_t45_pct": round(p45_val, 2)})
            vmap_k, _ = vmap_by_rid[rid]
            eid_to_close_s: dict[str, float] = {}
            for (u, v), vt in vmap_k.items():
                for a, b in [(u, v), (v, u)]:
                    eid = ac["uv_to_eid"].get((a, b))
                    if eid:
                        eid_to_close_s[eid] = min(eid_to_close_s.get(eid, 1e18), vt * 60.0)

            for t0 in [30.0, 45.0, 60.0]:
                p48_t0, paths_t0 = eval_48_run(ac["D"], ac["D_rev"], ac["sinks"], mah_df, vmap_k, t0)
                for seed in range(42, 52):
                    tasks.append({
                        "mahalle": mah, "area": area, "temsilci_tip": rep_tip,
                        "run_id": rid, "point_id": pid, "t0_min": t0, "seed": seed,
                        "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows,
                        "paths_t0": paths_t0, "uv_to_eid": ac["uv_to_eid"],
                        "eid_to_close_s": eid_to_close_s, "emp_sn_times": emp_sn,
                        "ff48_nufus_pct": p48_t0,
                    })

    print("=== SEÇİLEN 12 TEMSİLCİ KOŞU (S5E_f, waf=1.00, k=1.5, t0=45 dk) ===", flush=True)
    print(pd.DataFrame(rep_info).to_string(index=False), flush=True)
    print(f"\nToplam SUMO görevi: {len(tasks)} (4 paralel işçi ile başlatılıyor)...", flush=True)

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for i, res in enumerate(ex.map(run_single_sumo, tasks), start=1):
            results.append(res)
            if i % 30 == 0:
                print(f"  İlerleme: {i}/{len(tasks)} koşu ({time.perf_counter() - t_start:.1f} sn)", flush=True)

    df_all = pd.DataFrame(results)
    df_all.to_csv(TAB_DIR / "sumo_olcekleme_tohumlar_u.csv", index=False)

    grp = df_all.groupby(["mahalle", "temsilci_tip", "run_id", "point_id", "t0_min"], sort=False).agg(
        sn_kosu_ort=("sn_kosu", "mean"),
        toplam_arac=("toplam_arac", "median"),
        A_arac=("A_arac", "median"),
        B_arac=("B_arac", "median"),
        C_arac=("C_arac", "median"),
        AB_nufus_pct=("AB_nufus_pct", "median"),
        ff48_nufus_pct=("ff48_nufus_pct", "median"),
        bireysel_p50_dk=("bireysel_p50_dk", "median"),
        bireysel_p90_dk=("bireysel_p90_dk", "median"),
        gecikme_p50_dk=("gecikme_p50_dk", "median"),
        gecikme_p90_dk=("gecikme_p90_dk", "median"),
        maks_kuyruk_arac=("maks_kuyruk_arac", "median"),
    ).reset_index()
    grp.to_csv(TAB_DIR / "sumo_olcekleme_ozet_u.csv", index=False)

    print("\n=== ÖLÇEKLEME ÖZETİ (10 TOHUM MEDYAN) ===")
    print(grp.round(2).to_string(index=False))
    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t_start:.2f} sn, ORT KOŞU: {df_all['sn_kosu'].mean():.2f} sn/koşu")


if __name__ == "__main__":
    main()
