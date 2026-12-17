"""4.10-Ölçekleme Adım 1 (Maddeler 1-4):
1) Muhasebe A (başlangıç kapalı / yol yok), B (yolda yakalandı + sıkıştı), C (çıktı) + 4.8 ile karşılaştırma
2) Gecikme: C araçları için SUMO(kalabalık) - SUMO(boş yol tek araç) P50/P90/maks
3) 10 tohumda hem araç dağılımı hem SUMO --seed değişir
4) Ham OSM / cache içinde highway=traffic_signals kontrolü
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import traci
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
PROC_DIR = ROOT / "data" / "processed"
SUMO_DIR = PROC_DIR / "sumo"
TAB_DIR = ROOT / "outputs" / "tables"
SUMO_EXE = Path(sys.executable).parent / "sumo.exe"

_spec26 = importlib.util.spec_from_file_location("m26", ROOT / "scripts" / "26_waset_wrset_hane.py")
m26 = importlib.util.module_from_spec(_spec26)
assert _spec26.loader is not None
_spec26.loader.exec_module(m26)

_spec27 = importlib.util.spec_from_file_location("m27", ROOT / "scripts" / "27_dinamik_yeniden_yonlendirme.py")
m27 = importlib.util.module_from_spec(_spec27)
assert _spec27.loader is not None
_spec27.loader.exec_module(m27)

_spec41 = importlib.util.spec_from_file_location("m41", ROOT / "scripts" / "41_sumo_pilot_yildizlar.py")
m41 = importlib.util.module_from_spec(_spec41)
assert _spec41.loader is not None
_spec41.loader.exec_module(m41)


def check_raw_osm_traffic_signals() -> None:
    print("=== 4) HAM OSM / OSMNX ÖNBELLEĞİNDE highway=traffic_signals ===")
    for area in ["bornova_yakakoy", "buca"]:
        g_raw = gpd.read_file(PROC_DIR / f"roads_{area}.gpkg", layer="nodes")
        n_gpkg = int(g_raw["highway"].astype(str).str.contains("traffic_signals", case=False, na=False).sum()) if "highway" in g_raw.columns else 0
        print(f"  {area} roads_{area}.gpkg nodes: {len(g_raw)} düğüm, traffic_signals={n_gpkg}")
    # cache/ JSON dosyalarında traffic_signals taraması
    cache_dir = ROOT / "cache"
    n_cache_sig = 0
    if cache_dir.exists():
        for jf in cache_dir.glob("*.json"):
            txt = jf.read_text(encoding="utf-8", errors="ignore")
            if "traffic_signals" in txt:
                n_cache_sig += txt.count("traffic_signals")
    print(f"  cache/*.json içinde 'traffic_signals' geçme sayısı: {n_cache_sig}")


def get_empty_road_sumo_times_by_snap(
    yl_df: pd.DataFrame,
    paths: dict,
    uv_to_eid: dict[tuple[int, int], str],
    net_xml: Path,
) -> dict[int, float]:
    """Her benzersiz Yıldızlar snap_node'u için boş yolda tek araç SUMO süresini (dk) ölçer."""
    rou_xml = SUMO_DIR / "yl_empty_snap.rou.xml"
    trip_xml = SUMO_DIR / "yl_empty_snap_tripinfo.xml"
    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    sns = sorted(set(yl_df["snap_node"].astype(int)))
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
        vname = f"emp_{vid}"
        vid_to_sn[vname] = sn
        veh = ET.SubElement(r_root, "vehicle", id=vname, type="car", depart=str((vid - 1) * 1000), departSpeed="max")
        ET.SubElement(veh, "route", edges=" ".join(eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    import subprocess
    subprocess.run(
        [str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml), "--tripinfo-output", str(trip_xml), "--no-warnings", "true", "--no-step-log", "true"],
        capture_output=True, text=True, check=True,
    )
    tree = ET.parse(trip_xml)
    out = {sn: 0.0 for sn in sn_zero}
    for el in tree.getroot().findall("tripinfo"):
        out[vid_to_sn[el.attrib["id"]]] = float(el.attrib["duration"]) / 60.0
    return out


def run_pilot_accounting_and_delay() -> None:
    vmap, _ = m41.get_yl_s5e_worst_vmap(waf=1.00, k=1.5)
    t0_list = [30.0, 45.0, 60.0]

    G, all_sinks = m27._prepare_graph_and_sinks("buca")
    D = m27._build_simple_digraph(G)
    D_rev = D.reverse(copy=False)
    dists, paths = nx.multi_source_dijkstra(D_rev, all_sinks, weight="travel_time_s")
    hdf, _ = m26.build_area_household_routes("buca")
    yl_df = hdf[hdf["mahalle"] == "Yıldızlar"].copy().reset_index(drop=True)

    edg_tree = ET.parse(SUMO_DIR / "buca.edg.xml")
    uv_to_eid: dict[tuple[int, int], str] = {}
    for el in edg_tree.getroot().findall("edge"):
        uv_to_eid.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), el.attrib["id"])

    eid_to_close_s: dict[str, float] = {}
    for (u, v), vt in vmap.items():
        for a, b in [(u, v), (v, u)]:
            eid = uv_to_eid.get((a, b))
            if eid:
                eid_to_close_s[eid] = min(eid_to_close_s.get(eid, 1e18), vt * 60.0)

    vmap_bi = dict(vmap)
    for (u, v), vt in list(vmap.items()):
        if D.has_edge(v, u):
            vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)

    net_xml = SUMO_DIR / "buca.net.xml"
    emp_sn_times = get_empty_road_sumo_times_by_snap(yl_df, paths, uv_to_eid, net_xml)

    rows = []
    tot_pop_yl = float(yl_df["pop_area_bina"].sum())
    ppv = 2.5

    for t0 in t0_list:
        t0_s = t0 * 60.0
        # t0 anında açık graf (4.8 ile birebir karşılaştırma için)
        closed_t0 = {uv for uv, vt in vmap_bi.items() if vt <= t0 and D.has_edge(uv[0], uv[1])}
        Dr_t0 = D_rev.copy()
        for u, v in closed_t0:
            if Dr_t0.has_edge(v, u):
                Dr_t0.remove_edge(v, u)
        dists_t0, paths_t0 = nx.multi_source_dijkstra(Dr_t0, all_sinks, weight="travel_time_s")

        # Hane bazında 4.8 durumu
        h_48_fail = 0
        h_48_fail_pop = 0.0
        for sr in yl_df.itertuples(index=False):
            sn = int(sr.snap_node)
            if sn not in dists_t0:
                h_48_fail += 1
                h_48_fail_pop += float(sr.pop_area_bina)
            else:
                p = paths_t0[sn]
                tc = t0
                cut = False
                for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                    tc += float(D[a][b]["travel_time_s"]) / 60.0
                    vt = vmap_bi.get((a, b))
                    if vt is not None and vt <= tc:
                        cut = True
                        break
                if cut:
                    h_48_fail += 1
                    h_48_fail_pop += float(sr.pop_area_bina)

        for seed in range(42, 52):
            rng = np.random.default_rng(seed)
            pops = yl_df["pop_area_bina"].values
            exact = pops / ppv
            base = np.floor(exact).astype(int)
            rem = exact - base
            need = int(round(float(np.sum(exact)))) - int(np.sum(base))
            alloc = base.copy()
            if need > 0 and np.sum(rem) > 0:
                chosen = rng.choice(len(pops), size=need, replace=False, p=rem / np.sum(rem))
                alloc[chosen] += 1

            rou_xml = SUMO_DIR / f"acc_s{seed}_t{int(t0)}.rou.xml"
            r_root = ET.Element("routes")
            ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

            n_A = 0
            pop_A = 0.0
            n_C_zero = 0
            delays_C = []
            veh_meta = {}  # vname -> (pop, empty_dk)
            vid = 0

            for sr, n_veh in zip(yl_df.itertuples(index=False), alloc):
                if n_veh <= 0:
                    continue
                sn = int(sr.snap_node)
                pop_v = float(sr.pop_area_bina) / float(n_veh)
                # t0 anında başlangıçta kapalı veya çıkışa yolu yoksa -> Sınıf A
                p_open = paths_t0.get(sn)
                if p_open is None:
                    n_A += int(n_veh)
                    pop_A += float(sr.pop_area_bina)
                    continue
                if len(p_open) <= 1:
                    n_C_zero += int(n_veh)
                    for _ in range(int(n_veh)):
                        delays_C.append(0.0)
                    continue
                eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p_open[1:]), reversed(p_open[:-1])) if (a, b) in uv_to_eid]
                if not eids:
                    n_C_zero += int(n_veh)
                    for _ in range(int(n_veh)):
                        delays_C.append(0.0)
                    continue
                # İlk kenar t0'da kapalı mı kontrol
                if eid_to_close_s.get(eids[0], 1e18) <= t0_s:
                    n_A += int(n_veh)
                    pop_A += float(sr.pop_area_bina)
                    continue
                for _ in range(int(n_veh)):
                    vid += 1
                    vname = f"v_{vid}"
                    veh_meta[vname] = (pop_v, emp_sn_times.get(sn, 0.0))
                    veh = ET.SubElement(r_root, "vehicle", id=vname, type="car", depart=f"{t0_s:.1f}", departLane="best")
                    ET.SubElement(veh, "route", edges=" ".join(eids))

            ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

            close_schedule = sorted([(tc, eid) for eid, tc in eid_to_close_s.items()], key=lambda x: x[0])
            c_ptr = 0
            closed_eids = set()
            caught_vehs = set()
            stuck_vehs = set()
            arrived_C = 0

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
                        _, emp_dk = veh_meta[av]
                        delays_C.append(dur_dk - emp_dk)
                    act = traci.vehicle.getIDList()
                    if act and (t_now - t0_s) > 1200.0:
                        if all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                            stuck_vehs.update(act)
                            break
                    if not act and c_ptr >= len(close_schedule):
                        break
            finally:
                traci.close()

            # Ağıra düşen araçlar (t0'da ağa girdiği halde SUMO tarafından atlanan varsa A'ya ekle)
            n_entered = len(veh_meta)
            n_dropped_extra = max(0, n_entered - arrived_C - len(caught_vehs | stuck_vehs))
            n_A_tot = n_A + n_dropped_extra
            n_B_tot = len(caught_vehs | stuck_vehs)
            n_C_tot = arrived_C + n_C_zero
            tot_v = n_A_tot + n_B_tot + n_C_tot

            pop_B = sum(veh_meta[v][0] for v in (caught_vehs | stuck_vehs))
            rows.append({
                "t0_min": int(t0), "seed": seed, "toplam_arac": tot_v,
                "A_arac": n_A_tot, "B_arac": n_B_tot, "C_arac": n_C_tot,
                "A_pct": 100.0 * n_A_tot / tot_v,
                "B_pct": 100.0 * n_B_tot / tot_v,
                "C_pct": 100.0 * n_C_tot / tot_v,
                "AB_arac_pct": 100.0 * (n_A_tot + n_B_tot) / tot_v,
                "AB_nufus_pct": 100.0 * (pop_A + pop_B) / tot_pop_yl,
                "ff48_hane": h_48_fail,
                "ff48_nufus_pct": 100.0 * h_48_fail_pop / tot_pop_yl,
                "gecikme_p50_dk": float(np.median(delays_C)) if delays_C else np.nan,
                "gecikme_p90_dk": float(np.percentile(delays_C, 90)) if delays_C else np.nan,
                "gecikme_maks_dk": float(np.max(delays_C)) if delays_C else np.nan,
            })
        print(f"  t0={int(t0)} dk (10 tohum) tamamlandı", flush=True)

    df_acc = pd.DataFrame(rows)
    df_acc.to_csv(TAB_DIR / "sumo_pilot_muhasebe_ve_gecikme_s.csv", index=False)
    print("\n=== 1 & 2) MUHASEBE (A/B/C) VE TIKANIKLIK GECİKMESİ (10 TOHUM MEDYAN) ===")
    print(df_acc.groupby("t0_min")[["A_arac", "B_arac", "C_arac", "A_pct", "B_pct", "AB_arac_pct", "AB_nufus_pct", "ff48_nufus_pct", "gecikme_p50_dk", "gecikme_p90_dk", "gecikme_maks_dk"]].median().round(2).to_string())


def main() -> None:
    t0 = time.perf_counter()
    check_raw_osm_traffic_signals()
    run_pilot_accounting_and_delay()
    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t0:.2f} sn")


if __name__ == "__main__":
    main()
