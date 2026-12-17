"""4.10 Son Tur Düzeltmesi (Yeni senaryo yok):
1) Çıkış huniler tablosu TÜM çıkan araçlarla (el.findall('.//route')[-1] ile routeDistribution dahil)
2) Gecikmeyi iki gruba ayır: (i) aynı rotalılar, (ii) rotası değişenler (P50/P90/maks) + Zafer F132 v_13 grubu
3) fig1 (A_init / düşen / B / çıkan / toplam), fig3 (alt yazı notu), fig4 (gösterge dışarıda, (a) çıkarılmış)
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

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import traci
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
SUMO_DIR = PROC_DIR / "sumo"
TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
SUMO_EXE = Path(sys.executable).parent / "sumo.exe"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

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
    krou = SUMO_DIR / f"s3k_{rid}_{idx_p}.rou.xml"
    kveh = SUMO_DIR / f"s3k_{rid}_{idx_p}_v.xml"
    r1 = ET.Element("routes")
    ET.SubElement(r1, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    ET.SubElement(r1, "trip", id="v_1", type="car", depart="2700.0", departLane="best", **{"from": fe, "to": le})
    ET.ElementTree(r1).write(krou, encoding="utf-8", xml_declaration=True)
    wp = 25000 + (os.getpid() % 20000)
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
    cp2 = 0
    cl2 = set()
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
    df_can_all = pd.read_csv(TAB_DIR / "sumo_tek_tanim_tohumlar.csv")

    area_cache = {}
    for area in ["bornova_yakakoy", "buca"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        _, base_paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
        hdf, _ = m26.build_area_household_routes(area)
        edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area}.gpkg", layer="edges").to_crs(5253)
        nodes_gdf = gpd.read_file(PROC_DIR / f"roads_{area}.gpkg", layer="nodes").to_crs(5253)
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eids, eid_to_uv = {}, {}
        for el in edg_tree.getroot().findall("edge"):
            u, v = int(el.attrib["from"]), int(el.attrib["to"])
            uv_to_eids.setdefault((u, v), []).append(el.attrib["id"])
            eid_to_uv[el.attrib["id"]] = (u, v)
        uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "base_paths": base_paths,
            "hdf": hdf, "edges_gdf": edges_gdf, "nodes_gdf": nodes_gdf,
            "uv_to_eid": uv_to_eid, "uv_to_eids": uv_to_eids, "eid_to_uv": eid_to_uv,
            "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    zk_rids = ["F132", "F129", "F113", "F360", "F326", "F330"]
    maks_4 = ["F086", "F132", "F360", "F232"]
    target_rids = ["F086", "F132", "F129", "F113", "F360", "F326", "F330", "F232"]

    csr_cache = {}
    kal_info = {}
    kap_tasks = []
    funnel_rows = []
    base_all = {}
    fig1_data = {}

    for rid in target_rids:
        rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
        rdict["forest_waf"] = 1.00
        area = str(rdict["area"])
        mah = str(rdict["mahalle"])
        rep_tip = "maks" if rid in maks_4 else ("P90" if rid in ("F129", "F326") else "medyan")
        ac = area_cache[area]
        ck = (area, rdict["period"], rdict["wind_source"], rdict["fuel_set"], rdict["moisture_level"])
        if ck not in csr_cache:
            csr_cache[ck], _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rdict)
        rs, cs_s = ac["ctx"]["shape"]
        ir = ign_f.loc[rdict["point_id"]]
        t_arr = dijkstra(csgraph=csr_cache[ck], directed=True, indices=[int(ir["row"]) * cs_s + int(ir["col"])], min_only=True).reshape((rs, cs_s)) / 1.5
        vmap_k = {}
        for u, v, _, _, _, _, ig, bufs in ac["ctx"]["egress_pix"][rdict["fuel_set"]]:
            if not ig:
                continue
            v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
            if math.isfinite(v30):
                vmap_k[(int(u), int(v))] = min(vmap_k.get((int(u), int(v)), 1e18), v30)
        vmap_bi = dict(vmap_k)
        for (u, v), vt in list(vmap_k.items()):
            if ac["D"].has_edge(v, u):
                vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)
        cl_t0 = {uv for uv, vt in vmap_bi.items() if vt <= 45.0 and ac["D"].has_edge(uv[0], uv[1])}
        Dr = ac["D_rev"].copy()
        for u, v in cl_t0:
            if Dr.has_edge(v, u):
                Dr.remove_edge(v, u)
        _, paths_t0 = nx.multi_source_dijkstra(Dr, ac["sinks"], weight="travel_time_s")
        e2c = {}
        for (u, v), vt in vmap_k.items():
            for a, b in [(u, v), (v, u)]:
                for eid in ac["uv_to_eids"].get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        alloc = allocate_vehicles(mah_df["pop_area_bina"].values, 2.5, np.random.default_rng(48))
        node_xy = {int(r.osmid): (float(r.geometry.x), float(r.geometry.y)) for r in ac["nodes_gdf"].itertuples(index=False)}

        rou_xml = SUMO_DIR / f"s3_{rid}.rou.xml"
        veh_xml = SUMO_DIR / f"s3_{rid}_veh.xml"
        r_root = ET.Element("routes")
        ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
        veh_fe, veh_xy = {}, {}
        pts_A = []
        n_A_init, n_C_zero, vid = 0, 0, 0
        watch_eids_set = set()
        t0_s = 2700.0

        for sr, nv in zip(mah_df.itertuples(index=False), alloc):
            if nv <= 0:
                continue
            sn = int(sr.snap_node)
            xy = node_xy.get(sn)
            pb0 = ac["base_paths"].get(sn)
            p0 = paths_t0.get(sn)
            ec = ac["uv_to_eid"].get((p0[-1], p0[-2])) if (p0 and len(p0) > 1) else (ac["uv_to_eid"].get((pb0[-1], pb0[-2])) if (pb0 and len(pb0) > 1) else None)
            if (p0 is None) or (ec is not None and e2c.get(ec, 1e18) <= t0_s):
                n_A_init += int(nv)
                if xy:
                    pts_A.extend([xy] * int(nv))
                continue
            if len(p0) <= 1:
                n_C_zero += int(nv)
                continue
            eids = [ac["uv_to_eid"][(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in ac["uv_to_eid"]]
            if not eids:
                n_C_zero += int(nv)
                continue
            watch_eids_set.update(eids)
            for _ in range(int(nv)):
                vid += 1
                vn = f"v_{vid}"
                veh_fe[vn] = eids[0]
                veh_xy[vn] = xy
                veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
                ET.SubElement(veh, "route", edges=" ".join(eids))
        ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

        cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
        cp, cl = 0, set()
        caught, arr_t = set(), {}
        edge_halt_hist: dict[str, list[int]] = {}
        traci.start([
            str(SUMO_EXE), "-n", str(ac["net_xml"]), "-r", str(rou_xml),
            "--begin", "2700", "--step-length", "5.0",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--vehroute-output", str(veh_xml), "--seed", "48",
            "--ignore-route-errors", "true", "--time-to-teleport", "-1",
            "--no-warnings", "true", "--no-step-log", "true",
        ], port=34500)
        while cp < len(cs) and cs[cp][0] <= t0_s:
            traci.edge.setDisallowed(cs[cp][1], ["passenger"])
            cl.add(cs[cp][1])
            cp += 1
        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                tc = traci.simulation.getTime()
                if tc > t0_s + 7200.0:
                    caught.update(traci.vehicle.getIDList())
                    break
                while cp < len(cs) and cs[cp][0] <= tc:
                    eid = cs[cp][1]
                    if eid not in cl:
                        for cv in traci.edge.getLastStepVehicleIDs(eid):
                            caught.add(cv)
                            traci.vehicle.remove(cv)
                        traci.edge.setDisallowed(eid, ["passenger"])
                        cl.add(eid)
                    cp += 1
                traci.simulationStep()
                tn = traci.simulation.getTime()
                for av in traci.simulation.getArrivedIDList():
                    arr_t[av] = tn / 60.0
                if rid in maks_4:
                    for eid in watch_eids_set:
                        edge_halt_hist.setdefault(eid, []).append(traci.edge.getLastStepHaltingNumber(eid))
                if not traci.vehicle.getIDList() and traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

        kal_routes = parse_final_routes(veh_xml)
        rou_xml.unlink(missing_ok=True)
        veh_xml.unlink(missing_ok=True)

        if rid in maks_4:
            n_drop = max(0, vid - len(arr_t) - len(caught))
            fig1_data[rid] = {
                "mah": mah, "ac": ac, "t_arr": t_arr, "closed45": cl_t0,
                "pts_A": pts_A,
                "pts_B": [veh_xy[v] for v in caught if v in veh_xy and veh_xy[v]],
                "pts_C": [veh_xy[v] for v in arr_t if v in veh_xy and veh_xy[v]],
                "used_sinks": sorted({kal_routes[v][-1] for v in arr_t if v in kal_routes}),
                "mah_df": mah_df, "node_xy": node_xy,
                "counts": (n_A_init, n_drop, len(caught), len(arr_t), int(alloc.sum())),
            }
            by_sink_node: dict[int, dict] = {}
            for vn, t_cikis in arr_t.items():
                ed = kal_routes.get(vn, [])
                if not ed:
                    continue
                last_e = ed[-1]
                sink_n = ac["eid_to_uv"][last_e][1]
                d = by_sink_node.setdefault(sink_n, {"cnt": 0, "edges": set(), "last_t": 0.0})
                d["cnt"] += 1
                d["edges"].add(last_e)
                if t_cikis > d["last_t"]:
                    d["last_t"] = t_cikis
            for sn_out, d in sorted(by_sink_node.items(), key=lambda x: -x[1]["cnt"]):
                max_len = max((len(edge_halt_hist.get(e, [])) for e in d["edges"]), default=1)
                hs = [sum(edge_halt_hist.get(e, [0])[i] for e in d["edges"] if i < len(edge_halt_hist.get(e, []))) for i in range(max_len)]
                funnel_rows.append({
                    "mahalle": mah, "run_id": rid, "cikis_dugumu": sn_out,
                    "arac_sayisi": d["cnt"], "maks_kuyruk_arac": int(max(hs)) if hs else 0,
                    "son_arac_cikis_dk": round(d["last_t"], 2),
                })

        if rid not in zk_rids:
            continue

        pairs = sorted({(veh_fe[vn], kal_routes[vn][-1]) for vn in arr_t if vn in kal_routes})
        kal_info[rid] = (mah, rep_tip, arr_t, veh_fe, kal_routes)
        base_d = {}
        for bi in range(0, len(pairs), 8):
            ch = pairs[bi : bi + 8]
            erou = SUMO_DIR / f"s3b_{rid}_{bi}.rou.xml"
            etrp = SUMO_DIR / f"s3b_{rid}_{bi}_t.xml"
            r0 = ET.Element("routes")
            ET.SubElement(r0, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
            imap = {}
            for k, (fe, le) in enumerate(ch):
                imap[f"p_{k}"] = (fe, le)
                ET.SubElement(r0, "trip", id=f"p_{k}", type="car", depart=str(k * 1200), departLane="best", **{"from": fe, "to": le})
            ET.ElementTree(r0).write(erou, encoding="utf-8", xml_declaration=True)
            subprocess.run([
                str(SUMO_EXE), "-n", str(ac["net_xml"]), "-r", str(erou),
                "--step-length", "5.0", "--tripinfo-output", str(etrp),
                "--ignore-route-errors", "true", "--no-warnings", "true", "--no-step-log", "true",
            ], capture_output=True, check=True)
            for el in ET.parse(etrp).getroot().findall("tripinfo"):
                base_d[imap[el.attrib["id"]]] = float(el.attrib["duration"]) / 60.0
            erou.unlink(missing_ok=True)
            etrp.unlink(missing_ok=True)
        base_all[rid] = base_d
        for idx_p, (fe, le) in enumerate(pairs):
            kap_tasks.append((rid, str(ac["net_xml"]), fe, le, cs, idx_p))

    print(f"Kapanisli tek-arac ciftleri={len(kap_tasks)} (6 isci)...", flush=True)
    kap_d_all, kap_r_all = {}, {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for rid, pair_uv, dur_k, rt_list in ex.map(worker_kap_pair, kap_tasks):
            if math.isfinite(dur_k) and rt_list:
                kap_d_all.setdefault(rid, {})[pair_uv] = dur_k
                kap_r_all.setdefault(rid, {})[pair_uv] = rt_list

    grp_rows = []
    sr_p50_rows = []
    fig4_box = {}
    for rid in zk_rids:
        mah, rep_tip, arr_t, veh_fe, kal_routes = kal_info[rid]
        base_d = base_all[rid]
        kap_d = kap_d_all.get(rid, {})
        kap_r = kap_r_all.get(rid, {})

        tot_same, tot_chg = [], []
        b_same, c_same = [], []
        v13_grp = "?"
        for vn, t_cik in arr_t.items():
            fe = veh_fe[vn]
            rk = kal_routes.get(vn, [])
            if not rk:
                continue
            le = rk[-1]
            if (fe, le) not in base_d or (fe, le) not in kap_d:
                continue
            t_tab = base_d[(fe, le)]
            t_kap = kap_d[(fe, le)]
            dur_kal = t_cik - 45.0
            tot_del = dur_kal - t_tab
            if rk == kap_r.get((fe, le)):
                tot_same.append(tot_del)
                b_same.append(t_kap - t_tab)
                c_same.append(dur_kal - t_kap)
                if rid == "F132" and vn == "v_13":
                    v13_grp = f"(i) aynı rotalı (tot={tot_del:.2f} dk)"
            else:
                tot_chg.append(tot_del)
                if rid == "F132" and vn == "v_13":
                    v13_grp = f"(ii) rotası değişen (tot={tot_del:.2f} dk, kal={len(rk)} kenar, kap={len(kap_r.get((fe,le), []))} kenar)"

        if rid in ("F132", "F360"):
            fig4_box[f"{mah} ({rid})\nAynı rota (n={len(tot_same)})"] = tot_same
            fig4_box[f"{mah} ({rid})\nRota değişti (n={len(tot_chg)})"] = tot_chg

        for gname, arr_v in [("i_ayni_rota", tot_same), ("ii_rotasi_degisen", tot_chg)]:
            grp_rows.append({
                "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "grup": gname,
                "arac_sayisi": len(arr_v),
                "gecikme_p50_dk": round(float(np.median(arr_v)), 2) if arr_v else np.nan,
                "gecikme_p90_dk": round(float(np.percentile(arr_v, 90)), 2) if arr_v else np.nan,
                "gecikme_maks_dk": round(float(np.max(arr_v)), 2) if arr_v else np.nan,
            })
        sr_p50_rows.append({
            "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid,
            "uzama_p50": float(np.median(b_same)), "c_p50": float(np.median(c_same)),
        })
        if rid == "F132":
            print(f"\n=== 2) ZAFER F132 v_13 GRUBU: {v13_grp} ===")

    df_fn = pd.DataFrame(funnel_rows)
    df_fn.to_csv(TAB_DIR / "sumo_cikis_huniler_tam_tablo.csv", index=False)
    df_grp = pd.DataFrame(grp_rows)
    df_grp.to_csv(TAB_DIR / "sumo_gecikme_iki_grup.csv", index=False)

    print("\n=== 1) ÇIKIŞ HUNİLER TABLOSU (TÜM ÇIKAN ARAÇLARLA, seed=48) ===")
    print(df_fn.to_string(index=False))
    print("Huni toplamları:", df_fn.groupby(["mahalle", "run_id"])["arac_sayisi"].sum().to_dict())
    print("\n=== 2) İKİ GRUPLU TOPLAM GECİKME (AYNI ROTA vs ROTASI DEĞİŞEN, seed=48) ===")
    print(df_grp.to_string(index=False))

    # fig1 yeniden çizim: başlık "A_init / düşen / B / çıkan / toplam"
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), dpi=200)
    for ax, rid in zip(axes.flat, ["F086", "F132", "F360", "F232"]):
        d = fig1_data[rid]
        ac = d["ac"]
        t_arr = d["t_arr"]
        rs_t, cs_t = t_arr.shape
        tr = ac["ctx"]["transform"]
        x0, y0 = tr.c, tr.f
        x1, y1 = tr.c + cs_t * tr.a, tr.f + rs_t * tr.e
        extent = [min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)]
        mah_xys = np.array([d["node_xy"][int(sn)] for sn in d["mah_df"]["snap_node"] if int(sn) in d["node_xy"]])
        xmin, xmax = float(mah_xys[:, 0].min()) - 900.0, float(mah_xys[:, 0].max()) + 900.0
        ymin, ymax = float(mah_xys[:, 1].min()) - 900.0, float(mah_xys[:, 1].max()) + 900.0

        ax.imshow(np.where(t_arr <= 45.0, 1.0, np.nan), extent=extent, origin="upper", cmap="Oranges", vmin=0.2, vmax=1.2, alpha=0.55, zorder=1)
        eg_sub = ac["edges_gdf"].cx[xmin:xmax, ymin:ymax]
        eg_sub.plot(ax=ax, color="#8c8c8c", lw=0.8, alpha=0.75, zorder=2)
        if d["closed45"]:
            cl_e = eg_sub[eg_sub.apply(lambda r: (int(r["u"]), int(r["v"])) in d["closed45"] or (int(r["v"]), int(r["u"])) in d["closed45"], axis=1)]
            if not cl_e.empty:
                cl_e.plot(ax=ax, color="#d62728", lw=2.0, zorder=3)
        sink_uvs = {ac["eid_to_uv"][e] for e in d["used_sinks"] if e in ac["eid_to_uv"]}
        if sink_uvs:
            sk_e = ac["edges_gdf"][ac["edges_gdf"].apply(lambda r: (int(r["u"]), int(r["v"])) in sink_uvs, axis=1)]
            if not sk_e.empty:
                sk_e.plot(ax=ax, color="#1f77b4", lw=2.6, zorder=4)
                for g in sk_e.geometry:
                    cx, cy = g.centroid.x, g.centroid.y
                    if xmin <= cx <= xmax and ymin <= cy <= ymax:
                        ax.scatter([cx], [cy], marker="*", s=110, color="#1f77b4", edgecolor="white", lw=0.5, zorder=7)
        for pts, col, z in [(d["pts_C"], "#2ca02c", 5), (d["pts_B"], "#9467bd", 6), (d["pts_A"], "#111111", 6)]:
            if pts:
                arr = np.array(pts)
                ax.scatter(arr[:, 0], arr[:, 1], s=14, color=col, alpha=0.85, edgecolor="white", lw=0.25, zorder=z)
        ai, nd, b_c, c_out, tot_c = d["counts"]
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{d['mah']} ({rid}) — {ai} / {nd} / {b_c} / {c_out} / {tot_c}\n(A_init / düşen / B / çıkan / toplam)", fontsize=9.8, fontweight="bold")
    legend_elems = [
        Line2D([0], [0], color="#8c8c8c", lw=1.2, label="Yol ağı"),
        Line2D([0], [0], color="#d62728", lw=2.2, label="t0=45 dk kapalı kenarlar"),
        Patch(facecolor="#ff8c2b", alpha=0.55, label="Yangın alanı (varış ≤ 45 dk)"),
        Line2D([0], [0], marker="*", color="#1f77b4", lw=2.0, markersize=10, label="Çıkış (sink) kenarları"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#111111", markersize=7, label="Sınıf A_init başlangıç"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#9467bd", markersize=7, label="Sınıf B (yolda)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ca02c", markersize=7, label="Sınıf C (çıkan)"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=4, frameon=True, fontsize=9.2)
    fig.suptitle("4 Mahalle Maksimum Temsilcisi (Tek Tanım Tablosu, t0=45 dk, tohum=48)", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(FIG_DIR / "fig1_sumo_4temsilci_harita.png", dpi=200)
    plt.close(fig)

    # fig3 yeniden çizim: alt yazı notuyla
    mah_order = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
    rep_order = ["medyan", "P90", "maks"]
    t0_vals = sorted(df_can_all["t0_min"].unique())
    fig, axes = plt.subplots(2, len(t0_vals), figsize=(15, 9.2), dpi=200, sharex=True)
    x = np.arange(len(mah_order))
    w = 0.25
    for c_idx, t0 in enumerate(t0_vals):
        sub_t = df_can_all[df_can_all["t0_min"] == t0]
        ax_top, ax_bot = axes[0, c_idx], axes[1, c_idx]
        for r_idx, rep in enumerate(rep_order):
            pos = x + (r_idx - 1) * w
            a_m, b_m, c_m, ab_m, ab_lo, ab_hi, tot_lo, tot_hi = [], [], [], [], [], [], [], []
            for mah in mah_order:
                g = sub_t[(sub_t["mahalle"] == mah) & (sub_t["temsilci_tip"] == rep)]
                a_m.append(float(g["A_toplam"].median()))
                b_m.append(float(g["B"].median()))
                c_m.append(float(g["C_sinif"].median()))
                ab_s = g["A_toplam"] + g["B"]
                tot_lo.append(max(0.0, float(ab_s.median() - ab_s.min())))
                tot_hi.append(max(0.0, float(ab_s.max() - ab_s.median())))
                m_ab = float(g["AB_nufus_pct"].median())
                ab_m.append(m_ab)
                ab_lo.append(max(0.0, m_ab - float(g["AB_nufus_pct"].min())))
                ab_hi.append(max(0.0, float(g["AB_nufus_pct"].max() - m_ab)))
            a_m, b_m, c_m = np.array(a_m), np.array(b_m), np.array(c_m)
            ax_top.bar(pos, a_m, w, color="#222222", edgecolor="white", lw=0.4, label="A (başlangıç/sıra)" if (c_idx == 0 and r_idx == 0) else None)
            ax_top.bar(pos, b_m, w, bottom=a_m, color="#9467bd", edgecolor="white", lw=0.4, label="B (yolda yakalandı)" if (c_idx == 0 and r_idx == 0) else None)
            ax_top.bar(pos, c_m, w, bottom=a_m + b_m, color="#2ca02c", edgecolor="white", lw=0.4, alpha=0.85, label="C (çıktı)" if (c_idx == 0 and r_idx == 0) else None)
            ax_top.errorbar(pos, a_m + b_m, yerr=[tot_lo, tot_hi], fmt="none", ecolor="#d62728", elinewidth=1.3, capsize=2.5, zorder=5, label="A+B tohum min–maks" if (c_idx == 0 and r_idx == 0) else None)
            rep_cols = {"medyan": "#6baed6", "P90": "#fd8d3c", "maks": "#de2d26"}
            ax_bot.bar(pos, ab_m, w, color=rep_cols[rep], edgecolor="white", lw=0.4, label=f"{rep} temsilci" if c_idx == 0 else None)
            ax_bot.errorbar(pos, ab_m, yerr=[ab_lo, ab_hi], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=2.5, zorder=5)
        ax_top.set_title(f"t0 = {int(t0)} dk", fontsize=11, fontweight="bold")
        ax_top.grid(axis="y", alpha=0.3)
        ax_bot.grid(axis="y", alpha=0.3)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(mah_order, fontsize=9.5)
        if c_idx == 0:
            ax_top.set_ylabel("Araç Sayısı (Medyan, 10 Tohum)", fontsize=10)
            ax_bot.set_ylabel("AB Nüfus % (0-araçlı binalar dahil)", fontsize=10)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    axes[1, 0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Mahalle × Senaryo (Tek Tanım Tablosu): A/B/C Araç Dağılımı ve AB Nüfus % (10 Tohum Min–Maks)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.text(0.5, 0.012, "maks/P90/medyan yangın modeli koşusunu gösterir, sonuç sırasını değil.", ha="center", fontsize=9.5, style="italic")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(FIG_DIR / "fig3_sumo_mahalle_senaryo_abc.png", dpi=200)
    plt.close(fig)

    # fig4 yeniden çizim: gösterge grafiğin dışında, (a) gecikme çubuğundan çıkarılmış
    df_p50 = pd.DataFrame(sr_p50_rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=200)
    lbls1 = list(fig4_box.keys())
    bp = ax1.boxplot([fig4_box[k] for k in lbls1], tick_labels=lbls1, patch_artist=True, showfliers=True, flierprops={"marker": ".", "markersize": 4, "alpha": 0.45})
    for patch, col in zip(bp["boxes"], ["#e6550d", "#fd8d3c", "#3182bd", "#6baed6"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    ax1.axhline(0, color="#555555", ls="--", lw=0.9)
    ax1.set_ylabel("Toplam Gecikme: Kalabalık − Taban Serbest Akış (dk)", fontsize=9.5)
    ax1.set_title("Zafer ve Kaynaklar: Aynı Rotalı vs Rotası Değişen\n(Yakaköy ve Yıldızlar karşılaştırılamaz — çıkarıldı)", fontsize=10.2, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=8)
    ax1.grid(axis="y", alpha=0.3)

    x_lbls = [f"{r.mahalle}\n({r.temsilci_tip}, {r.run_id})" for r in df_p50.itertuples(index=False)]
    x4 = np.arange(len(x_lbls))
    b_p = df_p50["uzama_p50"].values
    c_p = df_p50["c_p50"].values
    h1 = ax2.bar(x4, b_p, 0.5, color="#ff7f00", label="(b) Yangın yol uzaması")
    h2 = ax2.bar(x4, c_p, 0.5, bottom=b_p, color="#e41a1c", label="(c) Kuyruk ve kalabalık kaynaklı yeniden yönlenme")
    ax2.set_xticks(x4)
    ax2.set_xticklabels(x_lbls, fontsize=8.5)
    ax2.set_ylabel("Medyan (P50) Gecikme Bileşeni (dk)", fontsize=9.5)
    ax2.set_title("Zafer ve Kaynaklar: Gecikme Bileşenleri (P50)\n(Aynı rotalı araçlar, (a) taban hariç, t0=45 dk)", fontsize=10.2, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    fig.legend(handles=[h1, h2], loc="lower center", ncol=2, frameon=True, fontsize=9.2)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(FIG_DIR / "fig4_sumo_gecikme_kutu_ve_3parca.png", dpi=200)
    plt.close(fig)

    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t_start:.2f} sn")


if __name__ == "__main__":
    main()
