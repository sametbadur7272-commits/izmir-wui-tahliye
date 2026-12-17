"""4.10-Kontrol Adım 2 (Maddeler 2, 4, 5):
2) Boş yol referansını kalabalık koşuyla aynı ayarlarla (--step-length 5.0, departLane=best, varsayılan departSpeed) yenile:
   - Yıldızlar pilotu (30 koşu) -> sumo_pilot_muhasebe_ve_gecikme_w.csv
   - Ölçekleme 12 temsilci (360 koşu) -> sumo_olcekleme_ozet_w.csv
4) Yayılmış çıkış + yangın (8 temsilci maks/P90, 4 mahalle, t_uyari=0,15,30, (b) U(0,45) ve (c) N(40,20)[0,80] ABD bağlamı, 10 tohum = 480 koşu)
   -> sumo_yayilmis_cikis_w.csv
5) AB_nufus_pct düzeltmesi (0 araçlı küçük binalar dahil) ve CSV başlığında sütun tanımı.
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


def write_csv_with_def(df: pd.DataFrame, path: Path) -> None:
    header_comment = (
        "# AB_nufus_pct = (pop_A_tum_binalar + pop_B) / toplam_mahalle_nufusu * 100 "
        "[0 arac dusen kucuk binalarin A sinifi nufusu dahil]; "
        "gecikme_dk = SUMO(kalabalik) - SUMO(ayni ayarli bos yol tek arac)\n"
    )
    path.write_text(header_comment + df.to_csv(index=False), encoding="utf-8")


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


def get_empty_road_times_matched(
    mah_df: pd.DataFrame,
    paths: dict,
    uv_to_eid: dict[tuple[int, int], str],
    net_xml: Path,
    tag: str,
) -> dict[int, float]:
    """Kalabalık koşuyla birebir aynı ayarlarla (--step-length 5.0, departLane=best, varsayılan departSpeed) boş yol süresi."""
    rou_xml = SUMO_DIR / f"emp_m_{tag}.rou.xml"
    trip_xml = SUMO_DIR / f"emp_m_{tag}_trip.xml"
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
        vname = f"em_{vid}"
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


def eval_48_at_time(
    D: nx.DiGraph,
    D_rev: nx.DiGraph,
    sinks: set[int],
    mah_df: pd.DataFrame,
    vmap_k: dict[tuple[int, int], float],
    t_min: float,
) -> tuple[float, dict[int, list[int]]]:
    vmap_bi = dict(vmap_k)
    for (u, v), vt in list(vmap_k.items()):
        if D.has_edge(v, u):
            vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)

    closed = {uv for uv, vt in vmap_bi.items() if vt <= t_min and D.has_edge(uv[0], uv[1])}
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
            tc = t_min
            for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                tc += float(D[a][b]["travel_time_s"]) / 60.0
                vt = vmap_bi.get((a, b))
                if vt is not None and vt <= tc:
                    fail_pop += float(sr.pop_area_bina)
                    break
    return 100.0 * fail_pop / tot_pop, paths


def run_sumo_worker(task: dict) -> dict:
    t_run = time.perf_counter()
    mah = task["mahalle"]
    rep_tip = task["temsilci_tip"]
    mode_id = task["cikis_modu"]
    t_base_min = float(task["t_base_min"])
    seed = int(task["seed"])
    net_xml = Path(task["net_xml"])
    rou_xml = SUMO_DIR / f"w_{mah}_{rep_tip}_{mode_id}_t{int(t_base_min)}_s{seed}.rou.xml"

    mah_rows = task["mah_rows"]
    pops = np.array([r[1] for r in mah_rows], dtype=float)
    tot_pop = float(np.sum(pops))
    ppv = 2.5

    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, ppv, rng)
    n_tot_alloc = int(np.sum(alloc))
    offsets_s = sample_offsets_sec(mode_id, n_tot_alloc, rng)

    paths_bins: dict[int, dict[int, list[int]]] = task["paths_bins"]  # bin_min -> paths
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
    veh_items = []
    watch_eids_set: set[str] = set()
    d_idx = 0

    for (sn, pop_b), n_veh in zip(mah_rows, alloc):
        if n_veh <= 0:
            # 0 araç düşen küçük binaları t_base_min anındaki açıklığa göre A/C nüfusuna say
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
                continue
            watch_eids_set.update(eids)
            veh_items.append((dep_s, pop_v, emp_sn_times.get(sn, 0.0), eids))

    veh_items.sort(key=lambda x: x[0])
    veh_meta: dict[str, tuple[float, float, float]] = {}
    for i, (dep_s, pop_v, emp_dk, eids) in enumerate(veh_items, start=1):
        vname = f"v_{i}"
        veh_meta[vname] = (dep_s, pop_v, emp_dk)
        veh = ET.SubElement(r_root, "vehicle", id=vname, type="car", depart=f"{dep_s:.1f}", departLane="best")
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
    t_begin_s = int(t_base_min * 60.0)

    if veh_items:
        traci.start([
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
            "--begin", str(t_begin_s), "--step-length", "5.0",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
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
                    arrived_C += 1
                    dep_s, _, emp_dk = veh_meta[av]
                    dur_dk = (t_now - dep_s) / 60.0
                    durs_C.append(dur_dk)
                    delays_C.append(dur_dk - emp_dk)
                if watch_eids:
                    nh = sum(traci.edge.getLastStepHaltingNumber(e) for e in watch_eids)
                    if nh > max_halt:
                        max_halt = nh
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
    sn_kosu = time.perf_counter() - t_run

    n_entered = len(veh_meta)
    n_dropped_extra = max(0, n_entered - arrived_C - len(caught_vehs | stuck_vehs))
    n_A_tot = n_A + n_dropped_extra
    n_B_tot = len(caught_vehs | stuck_vehs)
    n_C_tot = arrived_C + n_C_zero
    tot_v = n_A_tot + n_B_tot + n_C_tot

    pop_B = sum(veh_meta[v][1] for v in (caught_vehs | stuck_vehs))
    # Ek olarak SUMO tarafından düşürülenlerin nüfusu
    if n_dropped_extra > 0:
        pop_A += n_dropped_extra * ppv

    return {
        "mahalle": mah,
        "temsilci_tip": rep_tip,
        "run_id": task["run_id"],
        "point_id": task["point_id"],
        "cikis_modu": mode_id,
        "t_base_min": int(t_base_min),
        "seed": seed,
        "sn_kosu": sn_kosu,
        "toplam_arac": tot_v,
        "A_arac": n_A_tot,
        "B_arac": n_B_tot,
        "C_arac": n_C_tot,
        "yolda_yakalanan_pct": 100.0 * n_B_tot / tot_v if tot_v else 0.0,
        "AB_arac_pct": 100.0 * (n_A_tot + n_B_tot) / tot_v if tot_v else 0.0,
        "AB_nufus_pct": 100.0 * (pop_A + pop_B) / tot_pop if tot_pop else 0.0,
        "ff48_nufus_pct": task["ff48_nufus_pct"],
        "bireysel_p50_dk": float(np.median(durs_C)) if durs_C else np.nan,
        "bireysel_p90_dk": float(np.percentile(durs_C, 90)) if durs_C else np.nan,
        "gecikme_p50_dk": float(np.median(delays_C)) if delays_C else np.nan,
        "gecikme_p90_dk": float(np.percentile(delays_C, 90)) if delays_C else np.nan,
        "gecikme_maks_dk": float(np.max(delays_C)) if delays_C else np.nan,
        "maks_kuyruk_arac": int(max_halt),
    }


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

    # Önbellekli csr_g ile 384 koşunun waf=1.00, k=1.5 t0=45 skorunu hızlıca hesapla
    csr_cache = {}
    pilot_tasks = []
    scale_tasks = []
    staggered_tasks = []

    for mah in ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]:
        sub = mat_f[mat_f["mahalle"] == mah].copy()
        area = str(sub["area"].iloc[0])
        ac = area_cache[area]
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        emp_sn = get_empty_road_times_matched(mah_df, ac["base_paths"], ac["uv_to_eid"], ac["net_xml"], f"w_{mah}")
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]

        scored = []
        vmap_by_rid = {}
        for row in sub.itertuples(index=False):
            ck = (area, row.period, row.wind_source, row.fuel_set, row.moisture_level)
            if ck not in csr_cache:
                rcfg = row._asdict()
                rcfg["forest_waf"] = 1.00
                csr_cache[ck], _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rcfg)
            csr_g = csr_cache[ck]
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
            p45, _ = eval_48_at_time(ac["D"], ac["D_rev"], ac["sinks"], mah_df, vmap_k, 45.0)
            vmap_by_rid[row.run_id] = (vmap_k, row.point_id)
            scored.append((p45, row.run_id, row.point_id))

            # Yıldızlar pilotu (YL_S5E_100m_1, Gunduz/LTBJ_P95/yuksek/kuru)
            if mah == "Yıldızlar" and row.point_id == "YL_S5E_100m_1" and row.period == "Gunduz" and row.wind_source == "LTBJ_P95" and row.fuel_set == "yuksek" and row.moisture_level == "kuru":
                pb_p = build_paths_bins(ac["D"], ac["D_rev"], ac["sinks"], vmap_k)
                e2c_p = {}
                for (u, v), vt in vmap_k.items():
                    for a, b in [(u, v), (v, u)]:
                        eid = ac["uv_to_eid"].get((a, b))
                        if eid:
                            e2c_p[eid] = min(e2c_p.get(eid, 1e18), vt * 60.0)
                for t0 in [30.0, 45.0, 60.0]:
                    p48, _ = eval_48_at_time(ac["D"], ac["D_rev"], ac["sinks"], mah_df, vmap_k, t0)
                    for seed in range(42, 52):
                        pilot_tasks.append({
                            "mahalle": mah, "temsilci_tip": "pilot", "run_id": row.run_id, "point_id": row.point_id,
                            "cikis_modu": "a_eszamanli", "t_base_min": t0, "seed": seed,
                            "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "paths_bins": pb_p,
                            "uv_to_eid": ac["uv_to_eid"], "eid_to_close_s": e2c_p, "emp_sn_times": emp_sn,
                            "ff48_nufus_pct": p48,
                        })

        vals = np.array([s[0] for s in scored])
        picks = [
            ("maks", scored[int(np.argmax(vals))]),
            ("P90", scored[int(np.argmin(np.abs(vals - float(np.percentile(vals, 90)))))]),
            ("medyan", scored[int(np.argmin(np.abs(vals - float(np.median(vals)))))]),
        ]
        for rep_tip, (_, rid, pid) in picks:
            vmap_k, _ = vmap_by_rid[rid]
            pb = build_paths_bins(ac["D"], ac["D_rev"], ac["sinks"], vmap_k)
            e2c = {}
            for (u, v), vt in vmap_k.items():
                for a, b in [(u, v), (v, u)]:
                    eid = ac["uv_to_eid"].get((a, b))
                    if eid:
                        e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)
            for t0 in [30.0, 45.0, 60.0]:
                p48, _ = eval_48_at_time(ac["D"], ac["D_rev"], ac["sinks"], mah_df, vmap_k, t0)
                for seed in range(42, 52):
                    scale_tasks.append({
                        "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "point_id": pid,
                        "cikis_modu": "a_eszamanli", "t_base_min": t0, "seed": seed,
                        "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "paths_bins": pb,
                        "uv_to_eid": ac["uv_to_eid"], "eid_to_close_s": e2c, "emp_sn_times": emp_sn,
                        "ff48_nufus_pct": p48,
                    })
            if rep_tip in ("maks", "P90"):
                for tu in [0.0, 15.0, 30.0]:
                    p48_u, _ = eval_48_at_time(ac["D"], ac["D_rev"], ac["sinks"], mah_df, vmap_k, tu)
                    for mode_id in ["b_uniform_0_45", "c_normal_40_20_ABD"]:
                        for seed in range(42, 52):
                            staggered_tasks.append({
                                "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "point_id": pid,
                                "cikis_modu": mode_id, "t_base_min": tu, "seed": seed,
                                "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "paths_bins": pb,
                                "uv_to_eid": ac["uv_to_eid"], "eid_to_close_s": e2c, "emp_sn_times": emp_sn,
                                "ff48_nufus_pct": p48_u,
                            })

    all_tasks = pilot_tasks + scale_tasks + staggered_tasks
    n_p, n_s, n_st = len(pilot_tasks), len(scale_tasks), len(staggered_tasks)
    print(f"Görevler: pilot={n_p}, olcekleme={n_s}, yayilmis={n_st}, toplam={len(all_tasks)} (6 paralel işçi)...", flush=True)

    all_res = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for i, res in enumerate(ex.map(run_sumo_worker, all_tasks), start=1):
            all_res.append(res)
            if i % 60 == 0:
                print(f"  İlerleme: {i}/{len(all_tasks)} ({time.perf_counter() - t_start:.1f} sn)", flush=True)

    df_pilot = pd.DataFrame(all_res[:n_p])
    df_scale = pd.DataFrame(all_res[n_p : n_p + n_s])
    df_stag = pd.DataFrame(all_res[n_p + n_s :])

    agg_cols = {
        "sn_kosu": "mean", "toplam_arac": "median", "A_arac": "median", "B_arac": "median", "C_arac": "median",
        "yolda_yakalanan_pct": "median", "AB_arac_pct": "median", "AB_nufus_pct": "median", "ff48_nufus_pct": "median",
        "bireysel_p50_dk": "median", "bireysel_p90_dk": "median",
        "gecikme_p50_dk": "median", "gecikme_p90_dk": "median", "gecikme_maks_dk": "median",
        "maks_kuyruk_arac": "median",
    }

    p_sum = df_pilot.groupby(["t_base_min"], sort=False).agg(agg_cols).reset_index()
    s_sum = df_scale.groupby(["mahalle", "temsilci_tip", "run_id", "point_id", "t_base_min"], sort=False).agg(agg_cols).reset_index()
    st_sum = df_stag.groupby(["mahalle", "temsilci_tip", "run_id", "point_id", "cikis_modu", "t_base_min"], sort=False).agg(agg_cols).reset_index()

    write_csv_with_def(p_sum, TAB_DIR / "sumo_pilot_muhasebe_ve_gecikme_w.csv")
    write_csv_with_def(s_sum, TAB_DIR / "sumo_olcekleme_ozet_w.csv")
    write_csv_with_def(st_sum, TAB_DIR / "sumo_yayilmis_cikis_w.csv")

    print("\n=== 2 & 5) YILDIZLAR PİLOTU (AYNI AYARLI BOŞ YOL + DÜZELTİLMİŞ AB_nufus_pct) ===")
    print(p_sum.round(2).to_string(index=False))
    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t_start:.2f} sn")


if __name__ == "__main__":
    main()
