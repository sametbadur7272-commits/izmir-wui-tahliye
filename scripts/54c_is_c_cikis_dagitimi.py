"""GÖREV 54 — İŞ C (Çıkış dağıtımı duyarlılığı):
4 mahalle × 3 temsilci (maks/P90/medyan) × t0=45 dk × 10 tohum (42..51) × K0, K1, K2:
- K0: en yakın çıkış (referans)
- K1: serbest akış süresine göre en yakın 3 FARKLI çıkış düğümüne eşit olasılıkla
- K2: en yakın çıkış süresinin 1.5 katı içindeki tüm çıkışlar arasında 1/t ağırlıklı
Çıktılar:
- outputs/tables/sumo_cikis_dagitimi_duyarlilik.csv
- outputs/figures/fig5_sumo_cikis_dagitimi_duyarlilik.png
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

import matplotlib.pyplot as plt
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


def worker_k_run(task: dict) -> dict:
    mah = task["mahalle"]
    rep_tip = task["temsilci_tip"]
    rid = task["run_id"]
    kural = task["kural"]
    seed = int(task["seed"])
    t0_s = 2700.0
    net_xml = Path(task["net_xml"])
    rou_xml = SUMO_DIR / f"c54_{rid}_{kural}_s{seed}.rou.xml"
    veh_xml = SUMO_DIR / f"c54_{rid}_{kural}_s{seed}_v.xml"

    mah_rows = task["mah_rows"]
    pops = np.array([r[1] for r in mah_rows], dtype=float)
    tot_pop = float(np.sum(pops))
    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, 2.5, rng)

    sn_options = task["sn_options"]  # sn -> list of (sink_node, tt_s, eids_list) sorted by tt_s
    sn_is_A = task["sn_is_A"]
    eid_to_close_s = task["eid_to_close_s"]
    eid_to_uv = task["eid_to_uv"]

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    n_A_init, pop_A_init, n_C_zero = 0, 0.0, 0
    veh_pop, veh_fe = {}, {}
    watch_eids_set = set()
    vid = 0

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
            else:  # K2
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
            veh_fe[vn] = chosen_eids[0]
            watch_eids_set.update(chosen_eids)
            veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(chosen_eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    cs = sorted([(tc, eid) for eid, tc in eid_to_close_s.items()], key=lambda x: x[0])
    cp, cl = 0, set()
    caught, arr_t = set(), {}
    max_edge_halt = 0
    watch_eids = sorted(watch_eids_set)

    if vid > 0:
        wp = 27000 + (os.getpid() % 20000)
        for p_try in (wp, wp + 1, wp + 2):
            try:
                traci.start([
                    str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
                    "--begin", "2700", "--step-length", "5.0",
                    "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
                    "--vehroute-output", str(veh_xml), "--seed", str(seed),
                    "--ignore-route-errors", "true", "--time-to-teleport", "-1",
                    "--no-warnings", "true", "--no-step-log", "true",
                ], port=p_try)
                break
            except Exception:
                continue
        while cp < len(cs) and cs[cp][0] <= t0_s:
            traci.edge.setDisallowed(cs[cp][1], ["passenger"])
            cl.add(cs[cp][1])
            cp += 1
        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                tc = traci.simulation.getTime()
                if tc > t0_s + 14400.0:
                    caught.update(traci.vehicle.getIDList())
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
                for av in traci.simulation.getArrivedIDList():
                    arr_t[av] = tn / 60.0
                if watch_eids:
                    m_step = max(traci.edge.getLastStepHaltingNumber(e) for e in watch_eids)
                    if m_step > max_edge_halt:
                        max_edge_halt = m_step
                act = traci.vehicle.getIDList()
                if not act and traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

    kal_routes = parse_final_routes(veh_xml)
    rou_xml.unlink(missing_ok=True)
    veh_xml.unlink(missing_ok=True)

    n_dropped = max(0, vid - len(arr_t) - len(caught))
    A_tot = n_A_init + n_dropped
    B_tot = len(caught)
    pop_B = sum(veh_pop[v] for v in caught)
    ab_nufus_pct = 100.0 * (pop_A_init + n_dropped * 2.5 + pop_B) / tot_pop if tot_pop else 0.0

    # Çıkış düğümü payları
    sink_counts: dict[int, int] = {}
    for vn in arr_t:
        rt = kal_routes.get(vn, [])
        if rt:
            sn_out = eid_to_uv[rt[-1]][1]
            sink_counts[sn_out] = sink_counts.get(sn_out, 0) + 1
    tot_out = sum(sink_counts.values())
    top_cnts = sorted(sink_counts.values(), reverse=True)
    top1_pct = 100.0 * top_cnts[0] / tot_out if tot_out else 0.0
    top2_pct = 100.0 * sum(top_cnts[:2]) / tot_out if tot_out else 0.0
    tamam_dk = max(arr_t.values()) if arr_t else 45.0

    arr_recs = [(vn, veh_fe[vn], kal_routes[vn], t_c - 45.0) for vn, t_c in arr_t.items() if vn in kal_routes]

    return {
        "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "kural": kural, "seed": seed,
        "A_toplam": A_tot, "B": B_tot, "AB_nufus_pct": ab_nufus_pct,
        "en_yogun_dugum_payi_pct": top1_pct, "ilk_iki_dugum_payi_pct": top2_pct,
        "maks_kenar_kuyrugu_arac": max_edge_halt, "tamamlanma_dk": tamam_dk,
        "arr_recs": arr_recs,
    }


def worker_base_batch(args: tuple) -> dict[tuple[str, str], tuple[float, list[str]]]:
    net_xml_str, chunk, b_idx = args
    rou = SUMO_DIR / f"c54b_{b_idx}.rou.xml"
    trp = SUMO_DIR / f"c54b_{b_idx}_t.xml"
    veh = SUMO_DIR / f"c54b_{b_idx}_v.xml"
    r0 = ET.Element("routes")
    ET.SubElement(r0, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    imap = {}
    for k, (fe, le) in enumerate(chunk):
        imap[f"p_{k}"] = (fe, le)
        ET.SubElement(r0, "trip", id=f"p_{k}", type="car", depart=str(k * 1200), departLane="best", **{"from": fe, "to": le})
    ET.ElementTree(r0).write(rou, encoding="utf-8", xml_declaration=True)
    subprocess.run([
        str(SUMO_EXE), "-n", net_xml_str, "-r", str(rou),
        "--step-length", "5.0", "--tripinfo-output", str(trp), "--vehroute-output", str(veh),
        "--ignore-route-errors", "true", "--no-warnings", "true", "--no-step-log", "true",
    ], capture_output=True, check=True)
    rts = parse_final_routes(veh)
    out = {}
    for el in ET.parse(trp).getroot().findall("tripinfo"):
        pid = el.attrib["id"]
        if pid in rts:
            out[imap[pid]] = (float(el.attrib["duration"]) / 60.0, rts[pid])
    rou.unlink(missing_ok=True)
    trp.unlink(missing_ok=True)
    veh.unlink(missing_ok=True)
    return out


def main() -> None:
    t_start = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")

    area_cache = {}
    for area in ["bornova_yakakoy", "buca"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        _, base_paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
        hdf, _ = m26.build_area_household_routes(area)
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eids, eid_to_uv = {}, {}
        for el in edg_tree.getroot().findall("edge"):
            u, v = int(el.attrib["from"]), int(el.attrib["to"])
            uv_to_eids.setdefault((u, v), []).append(el.attrib["id"])
            eid_to_uv[el.attrib["id"]] = (u, v)
        uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "base_paths": base_paths,
            "hdf": hdf, "uv_to_eid": uv_to_eid, "uv_to_eids": uv_to_eids, "eid_to_uv": eid_to_uv,
            "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    reps_12 = [
        ("Yakaköy", "maks", "F086"), ("Yakaköy", "P90", "F034"), ("Yakaköy", "medyan", "F009"),
        ("Zafer", "maks", "F132"), ("Zafer", "P90", "F129"), ("Zafer", "medyan", "F113"),
        ("Kaynaklar", "maks", "F360"), ("Kaynaklar", "P90", "F326"), ("Kaynaklar", "medyan", "F330"),
        ("Yıldızlar", "maks", "F232"), ("Yıldızlar", "P90", "F231"), ("Yıldızlar", "medyan", "F201"),
    ]

    csr_cache = {}
    tasks = []
    for mah, rep_tip, rid in reps_12:
        rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
        rdict["forest_waf"] = 1.00
        area = str(rdict["area"])
        ac = area_cache[area]
        ck = (area, rdict["period"], rdict["wind_source"], rdict["fuel_set"], rdict["moisture_level"])
        if ck not in csr_cache:
            csr_cache[ck], _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rcfg := rdict)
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
        D_open = ac["D"].copy()
        for u, v in cl_t0:
            if D_open.has_edge(u, v):
                D_open.remove_edge(u, v)
        Dr = D_open.reverse(copy=False)
        _, paths_t0 = nx.multi_source_dijkstra(Dr, ac["sinks"], weight="travel_time_s")
        e2c = {}
        for (u, v), vt in vmap_k.items():
            for a, b in [(u, v), (v, u)]:
                for eid in ac["uv_to_eids"].get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]
        uniq_sns = sorted({sn for sn, _ in mah_rows})
        sn_options, sn_is_A = {}, {}
        for sn in uniq_sns:
            pb0 = ac["base_paths"].get(sn)
            p0 = paths_t0.get(sn)
            ec = ac["uv_to_eid"].get((p0[-1], p0[-2])) if (p0 and len(p0) > 1) else (ac["uv_to_eid"].get((pb0[-1], pb0[-2])) if (pb0 and len(pb0) > 1) else None)
            is_A = (p0 is None) or (ec is not None and e2c.get(ec, 1e18) <= 2700.0)
            sn_is_A[sn] = is_A
            if not is_A:
                dists_sn, paths_sn = nx.single_source_dijkstra(D_open, sn, weight="travel_time_s")
                reach_sinks = sorted([(dists_sn[s], s) for s in ac["sinks"] if s in dists_sn], key=lambda x: x[0])
                opts = []
                for tt_s, s_node in reach_sinks:
                    ps = paths_sn[s_node]
                    eids = [ac["uv_to_eid"][(a, b)] for a, b in zip(ps[:-1], ps[1:]) if (a, b) in ac["uv_to_eid"]]
                    opts.append((s_node, tt_s, eids))
                sn_options[sn] = opts

        for kural in ["K0", "K1", "K2"]:
            for seed in range(42, 52):
                tasks.append({
                    "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "kural": kural, "seed": seed,
                    "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "sn_options": sn_options,
                    "sn_is_A": sn_is_A, "eid_to_close_s": e2c, "eid_to_uv": ac["eid_to_uv"],
                })

    print(f"İŞ C başlıyor: {len(tasks)} koşu (6 paralel işçi)...", flush=True)
    res_list = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for i, res in enumerate(ex.map(worker_k_run, tasks), start=1):
            res_list.append(res)
            if i % 30 == 0:
                print(f"  [İŞ C] ilerleme: {i}/{len(tasks)} ({time.perf_counter() - t_start:.1f} sn)", flush=True)

    # Zafer & Kaynaklar için aynı rotalı vs rotası değişen taban serbest akış süreleri
    zk_pairs = sorted({(fe, rk[-1]) for r in res_list if r["mahalle"] in ("Zafer", "Kaynaklar") for _, fe, rk, _ in r["arr_recs"] if rk})
    b_tasks = [(str(SUMO_DIR / "buca.net.xml"), zk_pairs[bi : bi + 8], bi) for bi in range(0, len(zk_pairs), 8)]
    print(f"Zafer & Kaynaklar taban çiftleri: {len(zk_pairs)} ({len(b_tasks)} grup)...", flush=True)
    base_map = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for d in ex.map(worker_base_batch, b_tasks):
            base_map.update(d)

    for r in res_list:
        if r["mahalle"] in ("Zafer", "Kaynaklar"):
            same_d, chg_d = [], []
            for _, fe, rk, dur_k in r["arr_recs"]:
                if not rk:
                    continue
                le = rk[-1]
                if (fe, le) not in base_map:
                    continue
                t_tab, rt_serb = base_map[(fe, le)]
                del_tot = dur_k - t_tab
                if rk == rt_serb:
                    same_d.append(del_tot)
                else:
                    chg_d.append(del_tot)
            r["ayni_rota_p50"] = float(np.median(same_d)) if same_d else np.nan
            r["ayni_rota_p90"] = float(np.percentile(same_d, 90)) if same_d else np.nan
            r["rotasi_degisen_p50"] = float(np.median(chg_d)) if chg_d else np.nan
            r["rotasi_degisen_p90"] = float(np.percentile(chg_d, 90)) if chg_d else np.nan
        else:
            r["ayni_rota_p50"] = np.nan
            r["ayni_rota_p90"] = np.nan
            r["rotasi_degisen_p50"] = np.nan
            r["rotasi_degisen_p90"] = np.nan
        del r["arr_recs"]

    df_all = pd.DataFrame(res_list)
    metrics = ["A_toplam", "B", "AB_nufus_pct", "en_yogun_dugum_payi_pct", "ilk_iki_dugum_payi_pct",
               "maks_kenar_kuyrugu_arac", "tamamlanma_dk", "ayni_rota_p50", "ayni_rota_p90",
               "rotasi_degisen_p50", "rotasi_degisen_p90"]
    agg_rows = []
    for (mah, rep_tip, rid, kural), g in df_all.groupby(["mahalle", "temsilci_tip", "run_id", "kural"], sort=False):
        row = {"mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "kural": kural}
        for m in metrics:
            s = g[m].dropna()
            row[f"{m}_med"] = round(float(s.median()), 2) if len(s) else np.nan
            row[f"{m}_min"] = round(float(s.min()), 2) if len(s) else np.nan
            row[f"{m}_maks"] = round(float(s.max()), 2) if len(s) else np.nan
        agg_rows.append(row)

    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(TAB_DIR / "sumo_cikis_dagitimi_duyarlilik.csv", index=False)

    # K0 tutarlılık kontrolü (sumo_tek_tanim_tablosu.csv ile)
    df_can = pd.read_csv(TAB_DIR / "sumo_tek_tanim_tablosu.csv")
    k0_sub = df_agg[df_agg["kural"] == "K0"].merge(df_can, on=["mahalle", "temsilci_tip", "run_id"], suffixes=("_k0", "_can"))
    max_diff_ab = float((k0_sub["AB_nufus_pct_med"] - k0_sub["AB_nufus_pct"].round(2)).abs().max())
    print(f"\nK0 vs sumo_tek_tanim_tablosu maks AB_nufus_pct farkı: {max_diff_ab:.2f}")

    # Şekil 5: K0'a göre farklar (mahalle × kural, 1. satır huni payı & maks kuyruk, 2. satır AB nüfus %)
    mah_order = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
    df_maks = df_agg[df_agg["temsilci_tip"] == "maks"].copy()
    k0_ref = df_maks[df_maks["kural"] == "K0"].set_index("mahalle")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=200, sharex=True)
    x = np.arange(len(mah_order))
    w = 0.32
    for ax, col_m, title, ylab in [
        (axes[0, 0], "en_yogun_dugum_payi_pct_med", "En Yoğun Çıkış Düğümü Payı Farkı (K − K0)", "Δ Huni Payı (% puan)"),
        (axes[0, 1], "maks_kenar_kuyrugu_arac_med", "Maksimum Kenar Kuyruğu Farkı (K − K0)", "Δ Maks Kuyruk (araç)"),
        (axes[1, 0], "AB_nufus_pct_med", "AB Nüfus % Farkı (K − K0)", "Δ AB Nüfus (% puan)"),
    ]:
        for idx_k, (kr, col_k) in enumerate([("K1", "#1f77b4"), ("K2", "#ff7f0e")]):
            diffs = [float(df_maks[(df_maks["mahalle"] == m) & (df_maks["kural"] == kr)][col_m].iloc[0] - k0_ref.loc[m, col_m]) for m in mah_order]
            ax.bar(x + (idx_k - 0.5) * w, diffs, w, color=col_k, label=f"{kr} − K0")
        ax.axhline(0, color="#333333", lw=0.9, ls="--")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylab, fontsize=9.5)
        ax.set_xticks(x)
        ax.set_xticklabels(mah_order, fontsize=9.5)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

    axes[1, 1].axis("off")
    axes[1, 1].text(0.05, 0.6, "Kurallar (maks temsilci, t0=45 dk, 10 tohum medyanı):\n• K0: En yakın çıkış (referans)\n• K1: En yakın 3 farklı çıkışa eşit olasılıkla\n• K2: 1.5 × t_min içindeki çıkışlara 1/t ağırlıklı\n\nNot: Yakaköy ve Yıldızlar'da 3 parçalı gecikme\nayrıştırması karşılaştırılamadığı için yapılmamıştır.", fontsize=9.5, va="center")
    fig.suptitle("Çıkış Dağıtımı Duyarlılığı: K1 ve K2'nin K0 Referansına Göre Farkları", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "fig5_sumo_cikis_dagitimi_duyarlilik.png", dpi=200)
    plt.close(fig)

    print(f"İŞ C TAMAMLANDI: {time.perf_counter() - t_start:.2f} sn")


if __name__ == "__main__":
    main()
