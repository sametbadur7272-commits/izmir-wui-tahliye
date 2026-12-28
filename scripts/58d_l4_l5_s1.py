"""GOREV 58 (2. kisim) - L4 & L5 (_s1, step-length = 1.0):
- L4: 56i + 56o tekrari. 5 tutusma YALNIZCA rastgele noktalardan (S5E haric) tabakali (P10/P30/P50/P70/P90).
  Yeni t0: Yakakoy 30/35/40, Kaynaklar 20/25/30, Yildizlar 25/30/35, Zafer 80/85/90.
  K0: 10 tohum (42..51), K1 ve K2: 5'er tohum (42..46) -> toplam 1200 kosu (6 paralel isci).
  SUMO - 4.8 farki yalnizca AB > 0 kosularinda.
- L5: 56k (yanginsiz K0 referans, 10 tohum, 40 kosu) ve dayanikli darbogaz listesi (K0 & K1 & K2 ilk 10).
Ciktilar (_s1):
  - outputs/tables/karar_h4_sumo_fark_tohumlar_s1.csv
  - outputs/tables/karar_h4_sumo_fark_ozet_s1.csv
  - outputs/tables/karar_darbogaz_kenarlar_s1.csv
  - outputs/tables/karar_j6_nofire_ortusme_s1.csv
  - outputs/tables/karar_j7_dayanikli_darbogazlar_s1.csv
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

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import traci
from pyproj import Transformer
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
SUMO_DIR = PROC_DIR / "sumo"
TAB_DIR = ROOT / "outputs" / "tables"
CELL_DIR = TAB_DIR / "g58_l4_cells"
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

_spec44 = importlib.util.spec_from_file_location("m44", ROOT / "scripts" / "44_sumo_olcekleme_s5e.py")
m44 = importlib.util.module_from_spec(_spec44)
assert _spec44.loader is not None
_spec44.loader.exec_module(m44)

MAHS = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
K_VAL = 3.0
T0_MAP = {
    "Yakaköy": [30.0, 35.0, 40.0],
    "Kaynaklar": [20.0, 25.0, 30.0],
    "Yıldızlar": [25.0, 30.0, 35.0],
    "Zafer": [80.0, 85.0, 90.0],
}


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


def worker_l4(task: dict) -> dict:
    mah = task["mahalle"]
    ign_id = task["ign_id"]
    kural = task["kural"]
    t0_min = float(task["t0_min"])
    t0_s = t0_min * 60.0
    seed = int(task["seed"])
    port = int(task["port"])
    net_xml = Path(task["net_xml"])
    tag = f"l4_{mah[:2]}_{ign_id}_{kural}_t{int(t0_min)}_s{seed}"
    rou_xml = CELL_DIR / f"{tag}.rou.xml"
    stat_xml = CELL_DIR / f"{tag}_stat.xml"
    coll_xml = CELL_DIR / f"{tag}_coll.xml"
    trip_xml = CELL_DIR / f"{tag}_trip.xml"
    err_log = CELL_DIR / f"{tag}_err.log"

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
    edge_max_q: dict[str, int] = {}
    edge_q_vmin: dict[str, float] = {}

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
            "--error-log", str(err_log),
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
                        for r_id, qc in qn.items():
                            if qc > edge_max_q.get(r_id, 0):
                                edge_max_q[r_id] = qc
                            edge_q_vmin[r_id] = edge_q_vmin.get(r_id, 0.0) + qc * (5.0 / 60.0)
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

    for p_rm in [rou_xml, stat_xml, coll_xml, trip_xml, err_log]:
        p_rm.unlink(missing_ok=True)

    b_set = caught | stuck
    n_dropped = max(0, vid - arrived - len(b_set))
    pop_B = sum(veh_pop[v] for v in b_set)
    pop_drop = n_dropped * 2.5
    ab_nufus_pct = 100.0 * (pop_A_init + pop_drop + pop_B) / tot_pop if tot_pop else 0.0
    top10 = sorted(edge_q_vmin.items(), key=lambda x: x[1], reverse=True)[:10]
    return {
        "mahalle": mah, "ign_id": ign_id, "kural": kural, "t0_min": int(t0_min), "seed": seed,
        "durum": "gecerli" if (n_coll == 0 and n_tele == 0) else "gecersiz",
        "carpisma": n_coll, "isinlanma": n_tele,
        "A_init": n_A_init, "dusen": n_dropped, "B": len(b_set),
        "C_sinif": arrived + n_C_zero, "cikan_arac": arrived,
        "toplam_arac": n_A_init + n_dropped + len(b_set) + arrived + n_C_zero,
        "AB_nufus_pct": ab_nufus_pct, "B_nufus_pct": 100.0 * pop_B / tot_pop if tot_pop else 0.0,
        "ff48_ab_nufus_pct": float(task["ff48_ab_nufus_pct"]),
        "fark_sumo_eksi_48_pp": ab_nufus_pct - float(task["ff48_ab_nufus_pct"]),
        "timeLoss_p50_dk": float(np.median(tloss)) if tloss else np.nan,
        "timeLoss_p90_dk": float(np.percentile(tloss, 90)) if tloss else np.nan,
        "waitingTime_p50_dk": float(np.median(wtime)) if wtime else np.nan,
        "waitingTime_p90_dk": float(np.percentile(wtime, 90)) if wtime else np.nan,
        "departDelay_p50_dk": float(np.median(ddelay)) if ddelay else np.nan,
        "departDelay_p90_dk": float(np.percentile(ddelay, 90)) if ddelay else np.nan,
        "t95_cikis_dk": float(np.percentile(arrs, 95)) if arrs else np.nan,
        "top10_edges": [(e, int(edge_max_q.get(e, 0)), float(q)) for e, q in top10],
    }


def main() -> None:
    t0_w = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    pts_500 = pd.read_csv(TAB_DIR / "karar_j3_noktalar_500.csv")
    s5e_ids = set(pts_500[pts_500["kaynak"] == "mevcut_S5E_f"]["ign_id"].astype(str))
    v2_cells = TAB_DIR / "karar_v2_cells"

    area_cache = {}
    for area in ["bornova_yakakoy", "buca"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        hdf, _ = m26.build_area_household_routes(area)
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eids, eid_to_uv = {}, {}
        for el in edg_tree.getroot().findall("edge"):
            u, v = int(el.attrib["from"]), int(el.attrib["to"])
            uv_to_eids.setdefault((u, v), []).append(el.attrib["id"])
            eid_to_uv[el.attrib["id"]] = (u, v)
        edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area}.gpkg", layer="edges").to_crs(5253)
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "hdf": hdf,
            "uv_to_eid": {k: v[0] for k, v in uv_to_eids.items()},
            "uv_to_eids": uv_to_eids, "eid_to_uv": eid_to_uv,
            "edges_gdf": edges_gdf, "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    # L5: Yanginsiz K0 referans (40 kosu)
    nf_tasks = []
    for mah in MAHS:
        area = "bornova_yakakoy" if mah == "Yakaköy" else "buca"
        ac = area_cache[area]
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in ac["hdf"][ac["hdf"]["mahalle"] == mah].itertuples(index=False)]
        sink_open = {sk: nx.single_source_dijkstra(ac["D_rev"], sk, weight="travel_time_s") for sk in ac["sinks"]}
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
            sn_is_A[sn] = (len(opts) == 0)
        for seed in range(42, 52):
            nf_tasks.append({
                "mahalle": mah, "ign_id": "NOFIRE", "kural": "K0", "t0_min": 0.0,
                "seed": seed, "port": 44000 + (len(nf_tasks) % 500), "net_xml": str(ac["net_xml"]),
                "mah_rows": mah_rows, "sn_options": sn_options, "sn_is_A": sn_is_A,
                "eid_to_close_s": {}, "ff48_ab_nufus_pct": 0.0,
            })

    print(f"[{datetime.now().strftime('%H:%M:%S')}] L5 yanginsiz K0 referans: {len(nf_tasks)} kosu...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        nf_res = list(ex.map(worker_l4, nf_tasks))

    # L4: 5 rastgele tehdit eden tutusma x 3 t0 x (K0x10 + K1x5 + K2x5) = 1200 kosu
    l4_tasks = []
    for mah in MAHS:
        area = "bornova_yakakoy" if mah == "Yakaköy" else "buca"
        ac = area_cache[area]
        ctx = ac["ctx"]
        rs, cs = ctx["shape"]
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]
        egress_dusuk = [x for x in ctx["egress_pix"]["dusuk"] if x[6]]

        c_df = pd.read_csv(v2_cells / f"cell_j3_500_{mah}_LTBJ_P95.csv")
        s_rnd = c_df[(c_df["k"] == K_VAL) & (~c_df["ign_id"].astype(str).isin(s5e_ids)) & (c_df["AB_90"] > 0.0)].sort_values("AB_90").reset_index(drop=True)
        q_idx = sorted(set(int(round(q * (len(s_rnd) - 1))) for q in [0.1, 0.3, 0.5, 0.7, 0.9]))
        picked_ids = s_rnd.iloc[q_idx]["ign_id"].astype(str).tolist()

        rcfg = mat_f[
            (mat_f["mahalle"] == mah) & (mat_f["period"] == "Gunduz")
            & (mat_f["wind_source"] == "LTBJ_P95") & (mat_f["fuel_set"] == "dusuk")
            & (mat_f["moisture_level"] == "tipik")
        ].iloc[0].to_dict()
        rcfg["forest_waf"] = 1.00
        csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)

        for ign_id in picked_ids:
            pr = pts_500[(pts_500["mahalle"] == mah) & (pts_500["ign_id"] == ign_id)].iloc[0]
            ign = int(pr["row"]) * cs + int(pr["col"])
            tk3 = dijkstra(csgraph=csr_g, directed=True, indices=[ign], min_only=True).reshape((rs, cs)) / K_VAL
            vm = {}
            for u, v, _, _, _, _, _, bufs in egress_dusuk:
                rr_e, cc_e = bufs[30.0]
                if len(rr_e) == 0:
                    continue
                vmin = float(np.min(tk3[rr_e, cc_e]))
                if math.isfinite(vmin) and vmin <= 720.0:
                    vm[(int(u), int(v))] = min(vm.get((int(u), int(v)), 1e18), vmin)
            vbi = dict(vm)
            for (u, v), vt in list(vm.items()):
                if ac["D"].has_edge(v, u):
                    vbi[(v, u)] = min(vbi.get((v, u), 1e18), vt)
            e2c = {}
            for (u, v), vt in vm.items():
                for a, b in [(u, v), (v, u)]:
                    for eid in ac["uv_to_eids"].get((a, b), []):
                        e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

            for t0_v in T0_MAP[mah]:
                p48_v, _ = m44.eval_48_run(ac["D"], ac["D_rev"], ac["sinks"], mah_df, vm, t0_v)
                cl_t0 = {uv for uv, vt in vbi.items() if vt <= t0_v and ac["D"].has_edge(uv[0], uv[1])}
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
                    if not is_A and opts[0][2] and e2c.get(opts[0][2][0], 1e18) <= t0_v * 60.0:
                        is_A = True
                    sn_is_A[sn] = is_A

                for kural, seeds in [("K0", range(42, 52)), ("K1", range(42, 47)), ("K2", range(42, 47))]:
                    for seed in seeds:
                        l4_tasks.append({
                            "mahalle": mah, "ign_id": ign_id, "kural": kural, "t0_min": t0_v,
                            "seed": seed, "port": 45000 + (len(l4_tasks) % 1000),
                            "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows,
                            "sn_options": sn_options, "sn_is_A": sn_is_A,
                            "eid_to_close_s": e2c, "ff48_ab_nufus_pct": p48_v,
                        })

    # Mahalle bazli calistir ve hemen kaydet (RAM dusuk, ilerleme gorunur)
    all_l4_res = []
    for mah in MAHS:
        sub_tasks = [t for t in l4_tasks if t["mahalle"] == mah]
        m_csv = CELL_DIR / f"l4_{mah}_s1.csv"
        t_m0 = time.perf_counter()
        print(f"[{datetime.now().strftime('%H:%M:%S')}] L4 {mah}: {len(sub_tasks)} kosu (6 isci)...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
            m_res = list(ex.map(worker_l4, sub_tasks))
        all_l4_res.extend(m_res)
        pd.DataFrame([{k: v for k, v in r.items() if k != "top10_edges"} for r in m_res]).to_csv(m_csv, index=False)
        n_bad = sum(1 for r in m_res if r["durum"] == "gecersiz")
        print(f"[{datetime.now().strftime('%H:%M:%S')}] DONE L4 {mah}: {len(m_res)} kosu, gecersiz={n_bad}, {time.perf_counter()-t_m0:.1f}s", flush=True)

    df_s = pd.DataFrame([{k: v for k, v in r.items() if k != "top10_edges"} for r in all_l4_res])
    df_s.to_csv(TAB_DIR / "karar_h4_sumo_fark_tohumlar_s1.csv", index=False)

    # H4 ozet (yalnizca K0 ve AB > 0)
    oz_rows = []
    for mah in MAHS:
        sub = df_s[(df_s["mahalle"] == mah) & (df_s["kural"] == "K0") & ((df_s["AB_nufus_pct"] > 0) | (df_s["ff48_ab_nufus_pct"] > 0))]
        d = sub["fark_sumo_eksi_48_pp"]
        oz_rows.append({
            "mahalle": mah, "n_ab_gt0": len(sub),
            "fark_min_pp": float(d.min()) if len(d) else np.nan,
            "fark_medyan_pp": float(d.median()) if len(d) else np.nan,
            "fark_p90_pp": float(np.percentile(d, 90)) if len(d) else np.nan,
            "fark_maks_pp": float(d.max()) if len(d) else np.nan,
            "fark_mutlak_p90_pp": float(np.percentile(d.abs(), 90)) if len(d) else np.nan,
        })
    pd.DataFrame(oz_rows).to_csv(TAB_DIR / "karar_h4_sumo_fark_ozet_s1.csv", index=False)

    # L5: nofire ortusme & dayanikli darbogazlar
    def get_top10(res_list):
        freq, qvm_d, mq_d = {}, {}, {}
        for r in res_list:
            for e, mq, qvm in r["top10_edges"]:
                freq[e] = freq.get(e, 0) + 1
                qvm_d.setdefault(e, []).append(qvm)
                mq_d.setdefault(e, []).append(mq)
        t10 = sorted(freq.items(), key=lambda x: (x[1], float(np.median(qvm_d[x[0]]))), reverse=True)[:10]
        return t10, qvm_d, mq_d

    ov_rows, rob_rows, k0_top_rows = [], [], []
    tr_to_4326 = Transformer.from_crs("EPSG:5253", "EPSG:4326", always_xy=True)
    for mah in MAHS:
        area = "bornova_yakakoy" if mah == "Yakaköy" else "buca"
        ac = area_cache[area]
        egdf = ac["edges_gdf"]
        nf_t10, _, _ = get_top10([r for r in nf_res if r["mahalle"] == mah])
        k0_t10, k0_q, k0_m = get_top10([r for r in all_l4_res if r["mahalle"] == mah and r["kural"] == "K0"])
        k1_t10, _, _ = get_top10([r for r in all_l4_res if r["mahalle"] == mah and r["kural"] == "K1"])
        k2_t10, _, _ = get_top10([r for r in all_l4_res if r["mahalle"] == mah and r["kural"] == "K2"])
        nf_set, k0_set, k1_set, k2_set = set(e for e, _ in nf_t10), set(e for e, _ in k0_t10), set(e for e, _ in k1_t10), set(e for e, _ in k2_t10)
        ov_rows.append({"mahalle": mah, "ortusen_k0_nofire": len(k0_set & nf_set), "toplam": 10, "ortusme_pct": 10.0 * len(k0_set & nf_set)})
        for rank_i, (e, freq_n) in enumerate(k0_t10, start=1):
            k0_top_rows.append({
                "mahalle": mah, "sira": rank_i, "eid": e, "ilk10_frekans": freq_n,
                "maks_kuyruk_arac_medyan": float(np.median(k0_m[e])),
                "kuyruk_arac_dk_medyan": float(np.median(k0_q[e])),
                "dayanikli_k0_k1_k2": e in (k0_set & k1_set & k2_set),
                "yanginsiz_ilk10_da": e in nf_set,
            })
        for e in sorted(k0_set & k1_set & k2_set):
            name_s, len_m, lon, lat = "isimsiz", np.nan, np.nan, np.nan
            if e in ac["eid_to_uv"]:
                u, v = ac["eid_to_uv"][e]
                eg = egdf[((egdf["u"] == u) & (egdf["v"] == v)) | ((egdf["u"] == v) & (egdf["v"] == u))]
                if len(eg):
                    r0 = eg.iloc[0]
                    name_s = str(r0["name"]) if pd.notna(r0.get("name")) else "isimsiz"
                    len_m = float(r0.geometry.length)
                    c = r0.geometry.centroid
                    lon, lat = tr_to_4326.transform(float(c.x), float(c.y))
            rob_rows.append({
                "mahalle": mah, "eid": e, "yol_adi": name_s, "uzunluk_m": round(len_m, 1) if pd.notna(len_m) else np.nan,
                "maks_kuyruk_arac_medyan": float(np.median(k0_m[e])),
                "kuyruk_arac_dk_medyan": float(np.median(k0_q[e])),
                "lon": round(lon, 5) if pd.notna(lon) else np.nan, "lat": round(lat, 5) if pd.notna(lat) else np.nan,
            })

    pd.DataFrame(k0_top_rows).to_csv(TAB_DIR / "karar_darbogaz_kenarlar_s1.csv", index=False)
    pd.DataFrame(ov_rows).to_csv(TAB_DIR / "karar_j6_nofire_ortusme_s1.csv", index=False)
    pd.DataFrame(rob_rows).to_csv(TAB_DIR / "karar_j7_dayanikli_darbogazlar_s1.csv", index=False)
    print(f"\n=== L4/L5 _s1 TAMAMLANDI ({time.perf_counter()-t0_w:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
