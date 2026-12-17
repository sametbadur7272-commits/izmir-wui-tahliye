"""4.10-Ölçekleme Adım 2 (Maddeler 5 & 6):
Kaynaklar yolu testi (yangın yok):
- Aşama 3 S2'deki 21 kenarlık yol (kaynaklar_cikis_yolu_kenarlar.csv) kapalıyken ve açıkken
- Kaynaklar mahallesi (ppv = 2.0, 2.5, 3.0)
- Çıkış seçenekleri:
  (a) eşzamanlı (t = 0)
  (b) U(0, 45) dk düzgün dağılım
  (c) N(40, 20) dk kesilmiş [0, 80] — literatür seçeneği (ABD bağlamı)
- 10 tohum (42..51)
Çıktılar:
- outputs/tables/sumo_kaynaklar_s2_ozet_t.csv
- outputs/tables/sumo_kaynaklar_s2_kenar_t.csv
"""

from __future__ import annotations

import importlib.util
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import traci

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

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


def sample_depart_seconds(mode: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if mode == "a_eszamanli":
        return np.zeros(n, dtype=float)
    if mode == "b_uniform_0_45":
        return rng.uniform(0.0, 45.0 * 60.0, size=n)
    if mode == "c_normal_40_20_ABD":
        # Kesilmiş normal N(40, 20) dk, [0, 80] dk aralığında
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


def main() -> None:
    t_start = time.perf_counter()
    G, all_sinks = m27._prepare_graph_and_sinks("buca")
    D = m27._build_simple_digraph(G)
    D_rev = D.reverse(copy=False)

    hdf, _ = m26.build_area_household_routes("buca")
    kk_df = hdf[hdf["mahalle"] == "Kaynaklar"].copy().reset_index(drop=True)
    pops = kk_df["pop_area_bina"].values

    edg_tree = ET.parse(SUMO_DIR / "buca.edg.xml")
    uv_to_eid: dict[tuple[int, int], str] = {}
    eid_to_name: dict[str, str] = {}
    for el in edg_tree.getroot().findall("edge"):
        uv_to_eid.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), el.attrib["id"])
        eid_to_name[el.attrib["id"]] = el.attrib.get("name", "")

    s2_df = pd.read_csv(TAB_DIR / "kaynaklar_cikis_yolu_kenarlar.csv")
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

    net_xml = SUMO_DIR / "buca.net.xml"
    modes = [
        ("a_eszamanli", "Eşzamanlı (t=0)"),
        ("b_uniform_0_45", "Düzgün U(0, 45) dk"),
        ("c_normal_40_20_ABD", "Kesilmiş Normal N(40,20) [0,80] dk — literatür seçeneği (ABD bağlamı)"),
    ]

    summary_rows = []
    edge_agg: dict[tuple[str, str, float, str], dict[str, list[float]]] = {}

    for s2_durum in ["acik", "kapali"]:
        paths = paths_open if s2_durum == "acik" else paths_closed
        for mode_id, mode_label in modes:
            for ppv in [2.0, 2.5, 3.0]:
                for seed in range(42, 52):
                    rng = np.random.default_rng(seed)
                    alloc = allocate_vehicles(pops, ppv, rng)
                    n_tot_alloc = int(np.sum(alloc))
                    departs = sample_depart_seconds(mode_id, n_tot_alloc, rng)

                    rou_xml = SUMO_DIR / f"kk_{s2_durum}_{mode_id}_p{int(ppv*10)}_s{seed}.rou.xml"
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
                            dep_s = float(departs[d_idx])
                            d_idx += 1
                            veh_items.append((dep_s, eids))

                    veh_items.sort(key=lambda x: x[0])
                    dep_map: dict[str, float] = {}
                    for i, (dep_s, eids) in enumerate(veh_items, start=1):
                        vname = f"k_{i}"
                        dep_map[vname] = dep_s
                        veh = ET.SubElement(r_root, "vehicle", id=vname, type="car", depart=f"{dep_s:.1f}", departLane="best")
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

                    # İzlenecek kenarlar: Kaynaklar rotalarında geçen tüm benzersiz kenarlar
                    watch_eids = sorted({eid for _, eids in veh_items for eid in eids})
                    edge_max_veh: dict[str, int] = {e: 0 for e in watch_eids}
                    edge_max_halt: dict[str, int] = {e: 0 for e in watch_eids}
                    max_net_halt = 0
                    durs_dk = [0.0] * n_zero
                    arr_times_s = []
                    stuck = 0

                    try:
                        while traci.simulation.getMinExpectedNumber() > 0:
                            t_cur = traci.simulation.getTime()
                            if t_cur > 18000.0:
                                stuck = len(traci.vehicle.getIDList())
                                break
                            traci.simulationStep()
                            t_now = traci.simulation.getTime()
                            for av in traci.simulation.getArrivedIDList():
                                arr_times_s.append(t_now)
                                durs_dk.append((t_now - dep_map[av]) / 60.0)
                            net_halt = 0
                            for eid in watch_eids:
                                nv = traci.edge.getLastStepVehicleNumber(eid)
                                if nv > edge_max_veh[eid]:
                                    edge_max_veh[eid] = nv
                                nh = traci.edge.getLastStepHaltingNumber(eid)
                                if nh > edge_max_halt[eid]:
                                    edge_max_halt[eid] = nh
                                net_halt += nh
                            if net_halt > max_net_halt:
                                max_net_halt = net_halt
                    finally:
                        traci.close()

                    rou_xml.unlink(missing_ok=True)
                    tamam_dk = (max(arr_times_s) - min(dep_map.values())) / 60.0 if arr_times_s and dep_map else 0.0
                    summary_rows.append({
                        "s2_durum": s2_durum,
                        "cikis_modu": mode_id,
                        "cikis_aciklama": mode_label,
                        "ppv": ppv,
                        "seed": seed,
                        "arac_sayisi": n_tot_alloc,
                        "sikisan_arac": stuck,
                        "bireysel_p50_dk": float(np.median(durs_dk)),
                        "bireysel_p90_dk": float(np.percentile(durs_dk, 90)),
                        "tamamlanma_dk": float(tamam_dk),
                        "maks_ag_kuyruk_arac": int(max_net_halt),
                        "maks_ag_kuyruk_m": float(max_net_halt * 7.0),
                    })
                    for eid in watch_eids:
                        if edge_max_veh[eid] > 0:
                            k = (s2_durum, mode_id, ppv, eid)
                            d = edge_agg.setdefault(k, {"veh": [], "halt": []})
                            d["veh"].append(float(edge_max_veh[eid]))
                            d["halt"].append(float(edge_max_halt[eid]))

                print(f"  {s2_durum} | {mode_id} | ppv={ppv} (10 tohum) bitti", flush=True)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(TAB_DIR / "sumo_kaynaklar_s2_ozet_t.csv", index=False)

    edge_rows = []
    for (s2_durum, mode_id, ppv, eid), d in edge_agg.items():
        edge_rows.append({
            "s2_durum": s2_durum,
            "cikis_modu": mode_id,
            "ppv": ppv,
            "eid": eid,
            "maks_arac_medyan": float(np.median(d["veh"])),
            "maks_kuyruk_arac_medyan": float(np.median(d["halt"])),
        })
    df_edg = pd.DataFrame(edge_rows)
    df_edg = df_edg.sort_values(["s2_durum", "cikis_modu", "ppv", "maks_arac_medyan"], ascending=[True, True, True, False])
    df_edg.to_csv(TAB_DIR / "sumo_kaynaklar_s2_kenar_t.csv", index=False)

    print("\n=== KAYNAKLAR S2 ÖZET (10 TOHUM MEDYAN) ===")
    grp = df_sum.groupby(["s2_durum", "cikis_modu", "ppv"])[["arac_sayisi", "sikisan_arac", "bireysel_p50_dk", "bireysel_p90_dk", "tamamlanma_dk", "maks_ag_kuyruk_arac", "maks_ag_kuyruk_m"]].median().round(2)
    print(grp.to_string())
    print(f"\nTOPLAM SÜRE: {time.perf_counter() - t_start:.2f} sn")


if __name__ == "__main__":
    main()
