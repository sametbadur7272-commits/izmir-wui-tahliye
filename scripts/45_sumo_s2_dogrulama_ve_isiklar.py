"""4.10-Kontrol Adım 1 (Maddeler 1 & 3):
1) Kaynaklar yolu kapanışı doğrulaması:
   - Açık vs kapalı koşuda 21 kenarı kullanan araç sayısı, ek yol uzunluğu (m) ve süresi (dk)
   - Çıkış kümesi karşılaştırması: E3_SINKS vs all_sinks (erişilemeyen araç / hane sayısı)
3) Trafik ışığı:
   - cache/*.json içindeki 71 Buca highway=traffic_signals düğümünü OSM düğüm id ile buca.nod.xml'e ekle
   - netconvert ile data/processed/sumo/buca_lights.net.xml üret
   - Ağdaki ışık sayısını ve Kaynaklar S2 21 kenar üzerindeki ışıkları say
   - Kaynaklar S2 testini (a) eşzamanlı ve (b) U(0,45), ppv=2.5, 10 tohum ışıklı ağda koş ve ışıksızla karşılaştır
Çıktılar:
- outputs/tables/sumo_s2_dogrulama_v.csv
- outputs/tables/sumo_kaynaklar_s2_isikli_v.csv
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import sumolib
import traci

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
SUMO_DIR = PROC_DIR / "sumo"
TAB_DIR = ROOT / "outputs" / "tables"
SUMO_EXE = Path(sys.executable).parent / "sumo.exe"
NETCONVERT_EXE = Path(sys.executable).parent / "netconvert.exe"

_spec21 = importlib.util.spec_from_file_location("v2", ROOT / "scripts" / "21_mtt_izgara_ve_atesleme_v2.py")
v2 = importlib.util.module_from_spec(_spec21)
assert _spec21.loader is not None
_spec21.loader.exec_module(v2)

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


def run_s2_validation() -> None:
    print("=== 1) KAYNAKLAR S2 KAPANMA DOĞRULAMASI & E3_SINKS vs all_sinks ===")
    G, all_sinks = m27._prepare_graph_and_sinks("buca")
    D = m27._build_simple_digraph(G)
    # Kenar uzunluğu haritası
    uv_len: dict[tuple[int, int], float] = {}
    for u, v, data in G.edges(data=True):
        ui, vi = int(u), int(v)
        ln = float(data.get("length", 0.0))
        if (ui, vi) not in uv_len or ln < uv_len[(ui, vi)]:
            uv_len[(ui, vi)] = ln

    D_rev = D.reverse(copy=False)
    s2_df = pd.read_csv(TAB_DIR / "kaynaklar_cikis_yolu_kenarlar.csv")
    edg_tree = ET.parse(SUMO_DIR / "buca.edg.xml")
    uv_to_eid: dict[tuple[int, int], str] = {}
    for el in edg_tree.getroot().findall("edge"):
        uv_to_eid.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), el.attrib["id"])

    s2_eids: set[str] = set()
    D_rev_s2 = D_rev.copy()
    for r in s2_df.itertuples(index=False):
        u, v = int(r.u), int(r.v)
        if D_rev_s2.has_edge(v, u):
            D_rev_s2.remove_edge(v, u)
        if D_rev_s2.has_edge(u, v):
            D_rev_s2.remove_edge(u, v)
        for a, b in [(u, v), (v, u)]:
            eid = uv_to_eid.get((a, b))
            if eid:
                s2_eids.add(eid)

    hdf, _ = m26.build_area_household_routes("buca")
    kk_df = hdf[hdf["mahalle"] == "Kaynaklar"].copy().reset_index(drop=True)
    pops = kk_df["pop_area_bina"].values
    net_xml = SUMO_DIR / "buca.net.xml"

    rows = []
    for sink_name, sinks in [("all_sinks", all_sinks), ("E3_SINKS", v2.E3_SINKS)]:
        _, paths_open = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
        _, paths_closed = nx.multi_source_dijkstra(D_rev_s2, sinks, weight="travel_time_s")

        # Yol uzunluğu ve serbest akış süresi farkı (konut bazlı)
        len_diffs = []
        time_diffs = []
        for sr in kk_df.itertuples(index=False):
            sn = int(sr.snap_node)
            po = paths_open.get(sn)
            pc = paths_closed.get(sn)
            if po and pc:
                lo = sum(uv_len.get((a, b), 0.0) for a, b in zip(reversed(po[1:]), reversed(po[:-1])))
                lc = sum(uv_len.get((a, b), 0.0) for a, b in zip(reversed(pc[1:]), reversed(pc[:-1])))
                to = sum(float(D[a][b]["travel_time_s"]) / 60.0 for a, b in zip(reversed(po[1:]), reversed(po[:-1])))
                tc = sum(float(D[a][b]["travel_time_s"]) / 60.0 for a, b in zip(reversed(pc[1:]), reversed(pc[:-1])))
                len_diffs.append(lc - lo)
                time_diffs.append(tc - to)

        for s2_durum, paths in [("acik", paths_open), ("kapali", paths_closed)]:
            for seed in range(42, 52):
                rng = np.random.default_rng(seed)
                alloc = allocate_vehicles(pops, 2.5, rng)
                rou_xml = SUMO_DIR / f"val_{sink_name}_{s2_durum}_s{seed}.rou.xml"
                r_root = ET.Element("routes")
                ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

                n_unreach_hane = 0
                n_unreach_arac = 0
                n_s2_plan = 0
                vid = 0
                for sr, n_veh in zip(kk_df.itertuples(index=False), alloc):
                    sn = int(sr.snap_node)
                    p = paths.get(sn)
                    if p is None:
                        n_unreach_hane += 1
                        n_unreach_arac += int(n_veh)
                        continue
                    if n_veh <= 0 or len(p) <= 1:
                        continue
                    eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in uv_to_eid]
                    if not eids:
                        continue
                    uses_s2 = any(e in s2_eids for e in eids)
                    for _ in range(int(n_veh)):
                        vid += 1
                        if uses_s2:
                            n_s2_plan += 1
                        veh = ET.SubElement(r_root, "vehicle", id=f"v_{vid}", type="car", depart="0.0", departLane="best")
                        ET.SubElement(veh, "route", edges=" ".join(eids))

                ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
                traci.start([
                    str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
                    "--begin", "0", "--step-length", "5.0",
                    "--device.rerouting.probability", "1.0", "--device.rerouting.period", "30",
                    "--seed", str(seed), "--time-to-teleport", "-1",
                    "--no-warnings", "true", "--no-step-log", "true",
                ])
                if s2_durum == "kapali":
                    for eid in s2_eids:
                        traci.edge.setDisallowed(eid, ["passenger"])

                s2_seen_vehs: set[str] = set()
                durs = []
                try:
                    while traci.simulation.getMinExpectedNumber() > 0:
                        if traci.simulation.getTime() > 18000.0:
                            break
                        traci.simulationStep()
                        t_now = traci.simulation.getTime()
                        for eid in s2_eids:
                            s2_seen_vehs.update(traci.edge.getLastStepVehicleIDs(eid))
                        for _ in traci.simulation.getArrivedIDList():
                            durs.append(t_now / 60.0)
                finally:
                    traci.close()
                rou_xml.unlink(missing_ok=True)

                rows.append({
                    "sink_kumesi": sink_name,
                    "s2_durum": s2_durum,
                    "seed": seed,
                    "erisim_yok_hane": n_unreach_hane,
                    "erisim_yok_arac": n_unreach_arac,
                    "plan_s2_arac": n_s2_plan,
                    "fiili_s2_arac": len(s2_seen_vehs),
                    "p50_dk": float(np.median(durs)) if durs else np.nan,
                    "p90_dk": float(np.percentile(durs, 90)) if durs else np.nan,
                    "ek_uzunluk_med_m": float(np.median(len_diffs)) if s2_durum == "kapali" and len_diffs else 0.0,
                    "ek_uzunluk_maks_m": float(np.max(len_diffs)) if s2_durum == "kapali" and len_diffs else 0.0,
                    "ek_sure_med_dk": float(np.median(time_diffs)) if s2_durum == "kapali" and time_diffs else 0.0,
                    "ek_sure_maks_dk": float(np.max(time_diffs)) if s2_durum == "kapali" and time_diffs else 0.0,
                })

    df_val = pd.DataFrame(rows)
    df_val.to_csv(TAB_DIR / "sumo_s2_dogrulama_v.csv", index=False)
    print(df_val.groupby(["sink_kumesi", "s2_durum"]).median().round(2).to_string())


def build_buca_lights_and_test() -> None:
    print("\n=== 3) BUCA 71 TRAFİK IŞIĞI GERİ EKLEME & KAYNAKLAR S2 TESTİ ===")
    sig_ids: set[int] = set()
    for jf in (ROOT / "cache").glob("*.json"):
        d = json.loads(jf.read_text(encoding="utf-8", errors="ignore"))
        if not isinstance(d, dict):
            continue
        for el in d.get("elements", []):
            if el.get("type") == "node" and el.get("tags", {}).get("highway") == "traffic_signals":
                sig_ids.add(int(el["id"]))

    nod_tree = ET.parse(SUMO_DIR / "buca.nod.xml")
    nod_root = nod_tree.getroot()
    matched = 0
    for el in nod_root.findall("node"):
        if int(el.attrib["id"]) in sig_ids:
            el.set("type", "traffic_signals")
            matched += 1
    lights_nod = SUMO_DIR / "buca_lights.nod.xml"
    lights_net = SUMO_DIR / "buca_lights.net.xml"
    ET.ElementTree(nod_root).write(lights_nod, encoding="utf-8", xml_declaration=True)

    import subprocess
    subprocess.run(
        [
            str(NETCONVERT_EXE),
            "--node-files", str(lights_nod),
            "--edge-files", str(SUMO_DIR / "buca.edg.xml"),
            "--output-file", str(lights_net),
            "--geometry.remove", "false",
            "--no-internal-links", "false",
        ],
        capture_output=True, text=True, check=True,
    )

    net = sumolib.net.readNet(str(lights_net))
    tls_nodes = {n.getID() for n in net.getNodes() if n.getType() == "traffic_light"}
    s2_df = pd.read_csv(TAB_DIR / "kaynaklar_cikis_yolu_kenarlar.csv")
    s2_node_ids = {str(int(u)) for u in s2_df["u"]} | {str(int(v)) for v in s2_df["v"]}
    s2_tls = sorted(tls_nodes & s2_node_ids)
    print(f"  cache sig_ids={len(sig_ids)}, buca.nod.xml eslesen={matched}, net.xml traffic_light={len(tls_nodes)}, S2 uzerindeki isiklar={len(s2_tls)} {s2_tls}")

    # Kaynaklar S2 testi (a) eşzamanlı ve (b) U(0,45), ppv=2.5, 10 tohum, ışıklı ağda
    G, all_sinks = m27._prepare_graph_and_sinks("buca")
    D = m27._build_simple_digraph(G)
    D_rev = D.reverse(copy=False)
    edg_tree = ET.parse(SUMO_DIR / "buca.edg.xml")
    uv_to_eid = {}
    for el in edg_tree.getroot().findall("edge"):
        uv_to_eid.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), el.attrib["id"])

    s2_eids: set[str] = set()
    D_rev_s2 = D_rev.copy()
    for r in s2_df.itertuples(index=False):
        u, v = int(r.u), int(r.v)
        if D_rev_s2.has_edge(v, u):
            D_rev_s2.remove_edge(v, u)
        if D_rev_s2.has_edge(u, v):
            D_rev_s2.remove_edge(u, v)
        for a, b in [(u, v), (v, u)]:
            eid = uv_to_eid.get((a, b))
            if eid:
                s2_eids.add(eid)

    _, paths_open = nx.multi_source_dijkstra(D_rev, all_sinks, weight="travel_time_s")
    _, paths_closed = nx.multi_source_dijkstra(D_rev_s2, all_sinks, weight="travel_time_s")
    hdf, _ = m26.build_area_household_routes("buca")
    kk_df = hdf[hdf["mahalle"] == "Kaynaklar"].copy().reset_index(drop=True)
    pops = kk_df["pop_area_bina"].values

    rows = []
    for s2_durum, paths in [("acik", paths_open), ("kapali", paths_closed)]:
        for mode_id in ["a_eszamanli", "b_uniform_0_45"]:
            for seed in range(42, 52):
                rng = np.random.default_rng(seed)
                alloc = allocate_vehicles(pops, 2.5, rng)
                n_tot = int(np.sum(alloc))
                departs = np.zeros(n_tot) if mode_id == "a_eszamanli" else rng.uniform(0.0, 45.0 * 60.0, size=n_tot)

                rou_xml = SUMO_DIR / f"lgt_{s2_durum}_{mode_id}_s{seed}.rou.xml"
                r_root = ET.Element("routes")
                ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

                veh_items = []
                d_idx = 0
                n_zero = 0
                for sr, n_veh in zip(kk_df.itertuples(index=False), alloc):
                    if n_veh <= 0:
                        continue
                    sn = int(sr.snap_node)
                    p = paths.get(sn)
                    if not p or len(p) <= 1:
                        n_zero += int(n_veh)
                        d_idx += int(n_veh)
                        continue
                    eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in uv_to_eid]
                    if not eids:
                        n_zero += int(n_veh)
                        d_idx += int(n_veh)
                        continue
                    for _ in range(int(n_veh)):
                        veh_items.append((float(departs[d_idx]), eids))
                        d_idx += 1

                veh_items.sort(key=lambda x: x[0])
                dep_map = {}
                for i, (dep_s, eids) in enumerate(veh_items, start=1):
                    vname = f"l_{i}"
                    dep_map[vname] = dep_s
                    veh = ET.SubElement(r_root, "vehicle", id=vname, type="car", depart=f"{dep_s:.1f}", departLane="best")
                    ET.SubElement(veh, "route", edges=" ".join(eids))
                ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

                traci.start([
                    str(SUMO_EXE), "-n", str(lights_net), "-r", str(rou_xml),
                    "--begin", "0", "--step-length", "5.0",
                    "--device.rerouting.probability", "1.0", "--device.rerouting.period", "30",
                    "--seed", str(seed), "--time-to-teleport", "-1",
                    "--no-warnings", "true", "--no-step-log", "true",
                ])
                if s2_durum == "kapali":
                    for eid in s2_eids:
                        traci.edge.setDisallowed(eid, ["passenger"])

                watch_eids = sorted({eid for _, eids in veh_items for eid in eids})
                max_halt = 0
                durs_dk = [0.0] * n_zero
                arr_s = []
                try:
                    while traci.simulation.getMinExpectedNumber() > 0:
                        if traci.simulation.getTime() > 18000.0:
                            break
                        traci.simulationStep()
                        t_now = traci.simulation.getTime()
                        for av in traci.simulation.getArrivedIDList():
                            arr_s.append(t_now)
                            durs_dk.append((t_now - dep_map[av]) / 60.0)
                        nh = sum(traci.edge.getLastStepHaltingNumber(e) for e in watch_eids)
                        if nh > max_halt:
                            max_halt = nh
                finally:
                    traci.close()
                rou_xml.unlink(missing_ok=True)

                tamam_dk = (max(arr_s) - min(dep_map.values())) / 60.0 if arr_s and dep_map else 0.0
                rows.append({
                    "ag": "isikli",
                    "s2_durum": s2_durum,
                    "cikis_modu": mode_id,
                    "seed": seed,
                    "bireysel_p50_dk": float(np.median(durs_dk)),
                    "bireysel_p90_dk": float(np.percentile(durs_dk, 90)),
                    "tamamlanma_dk": float(tamam_dk),
                    "maks_ag_kuyruk_arac": int(max_halt),
                })

    df_lgt = pd.DataFrame(rows)
    df_lgt.to_csv(TAB_DIR / "sumo_kaynaklar_s2_isikli_v.csv", index=False)
    print(df_lgt.groupby(["s2_durum", "cikis_modu"])[["bireysel_p50_dk", "bireysel_p90_dk", "tamamlanma_dk", "maks_ag_kuyruk_arac"]].median().round(2).to_string())


def main() -> None:
    t0 = time.perf_counter()
    run_s2_validation()
    build_buca_lights_and_test()
    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t0:.2f} sn")


if __name__ == "__main__":
    main()
