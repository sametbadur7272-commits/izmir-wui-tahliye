"""GÖREV 54 — İŞ B (Rotası değişen araçların gecikmesini ayırmak):
Zafer (F132, F129, F113) ve Kaynaklar (F360, F326, F330), t0=45, seed=48:
(i)   kalabalik == bos_kapanisli == serbest_akis (değişmeyen)
(ii-a) kalabalik == bos_kapanisli != serbest_akis (yalnızca kapanış kaynaklı sapma)
(ii-b) kalabalik != bos_kapanisli (kuyruk/kalabalık kaynaklı yeniden yönlenme)
Her alt grup için: n, toplam gecikme P50/P90/maks (dk), ek yol uzunluğu medyanı (m)
+ Zafer F132 v_13 alt grubu
Çıktı: outputs/tables/sumo_gecikme_uc_grup.csv
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import sumolib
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


def parse_final_routes(veh_xml: Path) -> dict[str, list[str]]:
    out = {}
    if not veh_xml.exists():
        return out
    for el in ET.parse(veh_xml).getroot().findall("vehicle"):
        rts = el.findall(".//route")
        if rts:
            ed = rts[-1].attrib.get("edges", "").split()
            if ed:
                out[el.attrib["id"]] = ed
    return out


def worker_kap_pair(args: tuple) -> tuple[str, tuple[str, str], float, list[str]]:
    rid, net_xml_str, fe, le, cs, idx_p = args
    krou = SUMO_DIR / f"b54k_{rid}_{idx_p}.rou.xml"
    kveh = SUMO_DIR / f"b54k_{rid}_{idx_p}_v.xml"
    r1 = ET.Element("routes")
    ET.SubElement(r1, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    ET.SubElement(r1, "trip", id="v_1", type="car", depart="2700.0", departLane="best", **{"from": fe, "to": le})
    ET.ElementTree(r1).write(krou, encoding="utf-8", xml_declaration=True)
    wp = 26000 + (os.getpid() % 20000)
    started = False
    for p_try in (wp, wp + 1, wp + 2):
        try:
            traci.start([
                str(SUMO_EXE), "-n", net_xml_str, "-r", str(krou),
                "--begin", "2700", "--step-length", "5.0",
                "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
                "--vehroute-output", str(kveh), "--ignore-route-errors", "true", "--time-to-teleport", "-1",
                "--no-warnings", "true", "--no-step-log", "true",
            ], port=p_try)
            started = True
            break
        except Exception:
            continue
    if not started:
        krou.unlink(missing_ok=True)
        return rid, (fe, le), np.nan, []
    cp2, cl2 = 0, set()
    while cp2 < len(cs) and cs[cp2][0] <= 2700.0:
        traci.edge.setDisallowed(cs[cp2][1], ["passenger"])
        cl2.add(cs[cp2][1])
        cp2 += 1
    dur_k = np.nan
    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            tc2 = traci.simulation.getTime()
            if tc2 > 7200.0:
                break
            while cp2 < len(cs) and cs[cp2][0] <= tc2:
                eid = cs[cp2][1]
                if eid not in cl2:
                    for cv in traci.edge.getLastStepVehicleIDs(eid):
                        traci.vehicle.remove(cv)
                    traci.edge.setDisallowed(eid, ["passenger"])
                    cl2.add(eid)
                cp2 += 1
            traci.simulationStep()
            tn2 = traci.simulation.getTime()
            if "v_1" in traci.simulation.getArrivedIDList():
                dur_k = (tn2 - 2700.0) / 60.0
                break
            if not traci.vehicle.getIDList() and traci.simulation.getMinExpectedNumber() == 0:
                break
    finally:
        traci.close()
    rt_list = parse_final_routes(kveh).get("v_1", []) if math.isfinite(dur_k) else []
    krou.unlink(missing_ok=True)
    kveh.unlink(missing_ok=True)
    return rid, (fe, le), dur_k, rt_list


def main() -> None:
    t_start = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")

    net_xml = SUMO_DIR / "buca.net.xml"
    net = sumolib.net.readNet(str(net_xml))
    eid_len = {e.getID(): float(e.getLength()) for e in net.getEdges()}

    ctx = m22.prepare_area_context("buca")
    G, sinks = m27._prepare_graph_and_sinks("buca")
    D = m27._build_simple_digraph(G)
    D_rev = D.reverse(copy=False)
    _, base_paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
    hdf, _ = m26.build_area_household_routes("buca")

    edg_tree = ET.parse(SUMO_DIR / "buca.edg.xml")
    uv_to_eids = {}
    for el in edg_tree.getroot().findall("edge"):
        uv_to_eids.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), []).append(el.attrib["id"])
    uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}

    zk_rids = [("Zafer", "maks", "F132"), ("Zafer", "P90", "F129"), ("Zafer", "medyan", "F113"),
               ("Kaynaklar", "maks", "F360"), ("Kaynaklar", "P90", "F326"), ("Kaynaklar", "medyan", "F330")]

    csr_cache = {}
    kal_info = {}
    base_d_all, base_r_all = {}, {}
    kap_tasks = []

    for mah, rep_tip, rid in zk_rids:
        rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
        rdict["forest_waf"] = 1.00
        ck = (rdict["period"], rdict["wind_source"], rdict["fuel_set"], rdict["moisture_level"])
        if ck not in csr_cache:
            csr_cache[ck], _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rdict)
        rs, cs_s = ctx["shape"]
        ir = ign_f.loc[rdict["point_id"]]
        t_arr = dijkstra(csgraph=csr_cache[ck], directed=True, indices=[int(ir["row"]) * cs_s + int(ir["col"])], min_only=True).reshape((rs, cs_s)) / 1.5
        vmap_k = {}
        for u, v, _, _, _, _, ig, bufs in ctx["egress_pix"][rdict["fuel_set"]]:
            if not ig:
                continue
            v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
            if math.isfinite(v30):
                vmap_k[(int(u), int(v))] = min(vmap_k.get((int(u), int(v)), 1e18), v30)
        vmap_bi = dict(vmap_k)
        for (u, v), vt in list(vmap_k.items()):
            if D.has_edge(v, u):
                vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)
        cl_t0 = {uv for uv, vt in vmap_bi.items() if vt <= 45.0 and D.has_edge(uv[0], uv[1])}
        Dr = D_rev.copy()
        for u, v in cl_t0:
            if Dr.has_edge(v, u):
                Dr.remove_edge(v, u)
        _, paths_t0 = nx.multi_source_dijkstra(Dr, sinks, weight="travel_time_s")
        e2c = {}
        for (u, v), vt in vmap_k.items():
            for a, b in [(u, v), (v, u)]:
                for eid in uv_to_eids.get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

        mah_df = hdf[hdf["mahalle"] == mah].copy().reset_index(drop=True)
        alloc = allocate_vehicles(mah_df["pop_area_bina"].values, 2.5, np.random.default_rng(48))
        rou_xml = SUMO_DIR / f"b54_{rid}.rou.xml"
        veh_xml = SUMO_DIR / f"b54_{rid}_v.xml"
        r_root = ET.Element("routes")
        ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
        veh_fe = {}
        vid = 0
        t0_s = 2700.0
        for sr, nv in zip(mah_df.itertuples(index=False), alloc):
            if nv <= 0:
                continue
            sn = int(sr.snap_node)
            pb0 = base_paths.get(sn)
            p0 = paths_t0.get(sn)
            ec = uv_to_eid.get((p0[-1], p0[-2])) if (p0 and len(p0) > 1) else (uv_to_eid.get((pb0[-1], pb0[-2])) if (pb0 and len(pb0) > 1) else None)
            if (p0 is None) or (ec is not None and e2c.get(ec, 1e18) <= t0_s) or len(p0) <= 1:
                continue
            eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in uv_to_eid]
            if not eids:
                continue
            for _ in range(int(nv)):
                vid += 1
                vn = f"v_{vid}"
                veh_fe[vn] = eids[0]
                veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
                ET.SubElement(veh, "route", edges=" ".join(eids))
        ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

        cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
        cp, cl = 0, set()
        arr_t = {}
        traci.start([
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
            "--begin", "2700", "--step-length", "5.0",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--vehroute-output", str(veh_xml), "--seed", "48",
            "--ignore-route-errors", "true", "--time-to-teleport", "-1",
            "--no-warnings", "true", "--no-step-log", "true",
        ], port=35200)
        while cp < len(cs) and cs[cp][0] <= t0_s:
            traci.edge.setDisallowed(cs[cp][1], ["passenger"])
            cl.add(cs[cp][1])
            cp += 1
        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                tc = traci.simulation.getTime()
                if tc > t0_s + 14400.0:
                    break
                while cp < len(cs) and cs[cp][0] <= tc:
                    eid = cs[cp][1]
                    if eid not in cl:
                        for cv in traci.edge.getLastStepVehicleIDs(eid):
                            traci.vehicle.remove(cv)
                        traci.edge.setDisallowed(eid, ["passenger"])
                        cl.add(eid)
                    cp += 1
                traci.simulationStep()
                tn = traci.simulation.getTime()
                for av in traci.simulation.getArrivedIDList():
                    arr_t[av] = tn / 60.0
                if not traci.vehicle.getIDList() and traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

        kal_routes = parse_final_routes(veh_xml)
        rou_xml.unlink(missing_ok=True)
        veh_xml.unlink(missing_ok=True)
        kal_info[rid] = (mah, rep_tip, arr_t, veh_fe, kal_routes)

        pairs = sorted({(veh_fe[vn], kal_routes[vn][-1]) for vn in arr_t if vn in kal_routes})
        base_d, base_r = {}, {}
        for bi in range(0, len(pairs), 8):
            ch = pairs[bi : bi + 8]
            erou = SUMO_DIR / f"b54b_{rid}_{bi}.rou.xml"
            etrp = SUMO_DIR / f"b54b_{rid}_{bi}_t.xml"
            eveh = SUMO_DIR / f"b54b_{rid}_{bi}_v.xml"
            r0 = ET.Element("routes")
            ET.SubElement(r0, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
            imap = {}
            for k, (fe, le) in enumerate(ch):
                imap[f"p_{k}"] = (fe, le)
                ET.SubElement(r0, "trip", id=f"p_{k}", type="car", depart=str(k * 1200), departLane="best", **{"from": fe, "to": le})
            ET.ElementTree(r0).write(erou, encoding="utf-8", xml_declaration=True)
            subprocess.run([
                str(SUMO_EXE), "-n", str(net_xml), "-r", str(erou),
                "--step-length", "5.0", "--tripinfo-output", str(etrp), "--vehroute-output", str(eveh),
                "--ignore-route-errors", "true", "--no-warnings", "true", "--no-step-log", "true",
            ], capture_output=True, check=True)
            for el in ET.parse(etrp).getroot().findall("tripinfo"):
                base_d[imap[el.attrib["id"]]] = float(el.attrib["duration"]) / 60.0
            base_r_map = parse_final_routes(eveh)
            for pid_k, uv in imap.items():
                if pid_k in base_r_map:
                    base_r[uv] = base_r_map[pid_k]
            erou.unlink(missing_ok=True)
            etrp.unlink(missing_ok=True)
            eveh.unlink(missing_ok=True)
        base_d_all[rid] = base_d
        base_r_all[rid] = base_r
        for idx_p, (fe, le) in enumerate(pairs):
            kap_tasks.append((rid, str(net_xml), fe, le, cs, idx_p))
        print(f"  [İŞ B] {mah} {rid} kalabalık+taban tamamlandı ({len(pairs)} çift, {time.perf_counter() - t_start:.1f} sn)", flush=True)

    print(f"İŞ B kapanışlı çiftler={len(kap_tasks)} (6 işçi)...", flush=True)
    kap_d_all, kap_r_all = {}, {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for i, (rid, pair_uv, dur_k, rt_list) in enumerate(ex.map(worker_kap_pair, kap_tasks), start=1):
            if math.isfinite(dur_k) and rt_list:
                kap_d_all.setdefault(rid, {})[pair_uv] = dur_k
                kap_r_all.setdefault(rid, {})[pair_uv] = rt_list
            if i % 100 == 0:
                print(f"  [İŞ B] kapanışlı çift: {i}/{len(kap_tasks)} ({time.perf_counter() - t_start:.1f} sn)", flush=True)

    rows = []
    for mah, rep_tip, rid in zk_rids:
        _, _, arr_t, veh_fe, kal_routes = kal_info[rid]
        base_d = base_d_all[rid]
        base_r = base_r_all[rid]
        kap_d = kap_d_all.get(rid, {})
        kap_r = kap_r_all.get(rid, {})

        g_i, g_iia, g_iib = [], [], []
        dl_i, dl_iia, dl_iib = [], [], []
        v13_msg = "?"
        for vn, t_cik in arr_t.items():
            fe = veh_fe[vn]
            rk = kal_routes.get(vn, [])
            if not rk:
                continue
            le = rk[-1]
            if (fe, le) not in base_d or (fe, le) not in base_r or (fe, le) not in kap_r:
                continue
            rt_serb = base_r[(fe, le)]
            rt_kap = kap_r[(fe, le)]
            tot_del = (t_cik - 45.0) - base_d[(fe, le)]
            len_kal = sum(eid_len.get(e, 0.0) for e in rk)
            len_serb = sum(eid_len.get(e, 0.0) for e in rt_serb)
            ek_m = len_kal - len_serb

            if rk == rt_kap and rk == rt_serb:
                g_i.append(tot_del)
                dl_i.append(ek_m)
                subgrp = "(i)"
            elif rk == rt_kap and rk != rt_serb:
                g_iia.append(tot_del)
                dl_iia.append(ek_m)
                subgrp = "(ii-a)"
            else:
                g_iib.append(tot_del)
                dl_iib.append(ek_m)
                subgrp = "(ii-b)"

            if rid == "F132" and vn == "v_13":
                v13_msg = f"{subgrp} | gecikme={tot_del:.2f} dk | ek_yol={ek_m:.1f} m (kal={len(rk)}, kap={len(rt_kap)}, serb={len(rt_serb)} kenar)"

        if rid == "F132":
            print(f"\n=== ZAFER F132 v_13 ALT GRUBU: {v13_msg} ===")

        for gname, vals, dls in [
            ("i_ayni_rota", g_i, dl_i),
            ("ii_a_kapanis_sapmasi", g_iia, dl_iia),
            ("ii_b_kuyruk_yeniden_yonlenme", g_iib, dl_iib),
        ]:
            rows.append({
                "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "grup": gname,
                "n": len(vals),
                "gecikme_p50_dk": round(float(np.median(vals)), 2) if vals else np.nan,
                "gecikme_p90_dk": round(float(np.percentile(vals, 90)), 2) if vals else np.nan,
                "gecikme_maks_dk": round(float(np.max(vals)), 2) if vals else np.nan,
                "ek_yol_medyan_m": round(float(np.median(dls)), 1) if dls else np.nan,
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(TAB_DIR / "sumo_gecikme_uc_grup.csv", index=False)
    print("\n=== İŞ B: ÜÇ GRUPLU GECİKME TABLOSU ===")
    print(df_out.to_string(index=False))
    print(f"TOPLAM SÜRE: {time.perf_counter() - t_start:.2f} sn")


if __name__ == "__main__":
    main()
