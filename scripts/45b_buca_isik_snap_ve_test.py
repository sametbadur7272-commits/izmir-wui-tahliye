"""4.10-Kontrol Adım 1b (Madde 3 düzeltmesi):
OSM'deki highway=traffic_signals düğümleri kavşak öncesi durma çizgisinde (medyan 10.8 m) yer alıp
osmnx.simplify_graph ile kenar geometrisine gömüldüğü için doğrudan osmid eşleşmesi 0 çıkmıştır.
<= 50 m eşiğiyle en yakın buca.nod.xml kavşak düğümüne (45 benzersiz düğüm) eşleyip
netconvert ile buca_lights.net.xml üretir ve Kaynaklar S2 testini (a) & (b) koşar.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import sumolib
import traci
from shapely.geometry import Point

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


def main() -> None:
    t0 = time.perf_counter()
    sigs = []
    for jf in (ROOT / "cache").glob("*.json"):
        d = json.loads(jf.read_text(encoding="utf-8", errors="ignore"))
        if not isinstance(d, dict):
            continue
        for el in d.get("elements", []):
            if el.get("type") == "node" and el.get("tags", {}).get("highway") == "traffic_signals":
                sigs.append((int(el["id"]), float(el["lon"]), float(el["lat"])))

    gdf_sig = gpd.GeoDataFrame(
        sigs, columns=["id", "lon", "lat"],
        geometry=[Point(x[1], x[2]) for x in sigs], crs=4326,
    ).to_crs(5253).drop_duplicates("id")

    nodes_gdf = gpd.read_file(PROC_DIR / "roads_buca.gpkg", layer="nodes").to_crs(5253)
    minx, miny, maxx, maxy = nodes_gdf.total_bounds
    in_buca = gdf_sig.cx[minx:maxx, miny:maxy].copy()
    joined = gpd.sjoin_nearest(in_buca, nodes_gdf[["osmid", "geometry"]], how="left", distance_col="dist_m")
    snapped_ids = {int(x) for x in joined[joined["dist_m"] <= 50.0]["osmid"].dropna()}

    nod_tree = ET.parse(SUMO_DIR / "buca.nod.xml")
    nod_root = nod_tree.getroot()
    n_marked = 0
    for el in nod_root.findall("node"):
        if int(el.attrib["id"]) in snapped_ids:
            el.set("type", "traffic_signals")
            n_marked += 1
    lights_nod = SUMO_DIR / "buca_lights.nod.xml"
    lights_net = SUMO_DIR / "buca_lights.net.xml"
    ET.ElementTree(nod_root).write(lights_nod, encoding="utf-8", xml_declaration=True)

    subprocess.run(
        [
            str(NETCONVERT_EXE),
            "--node-files", str(lights_nod),
            "--edge-files", str(SUMO_DIR / "buca.edg.xml"),
            "--output-file", str(lights_net),
            "--geometry.remove", "false",
            "--no-internal-links", "false",
            "--tls.set", ",".join(sorted(str(x) for x in snapped_ids)),
        ],
        capture_output=True, text=True, check=True,
    )

    net = sumolib.net.readNet(str(lights_net))
    tls_nodes = {n.getID() for n in net.getNodes() if n.getType() == "traffic_light"}
    s2_df = pd.read_csv(TAB_DIR / "kaynaklar_cikis_yolu_kenarlar.csv")
    s2_node_ids = {str(int(u)) for u in s2_df["u"]} | {str(int(v)) for v in s2_df["v"]}
    s2_tls = sorted(tls_nodes & s2_node_ids)
    print(f"Buca bbox isik={len(in_buca)}, <=50m eslesen kavsak={len(snapped_ids)}, net.xml traffic_light={len(tls_nodes)}, S2 uzerinde={len(s2_tls)} {s2_tls}")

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

    hdf, _ = m26.build_area_household_routes("buca")
    kk_df = hdf[hdf["mahalle"] == "Kaynaklar"].copy().reset_index(drop=True)
    pops = kk_df["pop_area_bina"].values

    rows = []
    for sink_name, sinks in [("all_sinks", all_sinks), ("E3_SINKS", v2.E3_SINKS)]:
        _, paths_open = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
        _, paths_closed = nx.multi_source_dijkstra(D_rev_s2, sinks, weight="travel_time_s")
        for s2_durum, paths in [("acik", paths_open), ("kapali", paths_closed)]:
            for mode_id in ["a_eszamanli", "b_uniform_0_45"]:
                if sink_name == "E3_SINKS" and mode_id == "b_uniform_0_45":
                    continue
                for seed in range(42, 52):
                    rng = np.random.default_rng(seed)
                    alloc = allocate_vehicles(pops, 2.5, rng)
                    n_tot = int(np.sum(alloc))
                    departs = np.zeros(n_tot) if mode_id == "a_eszamanli" else rng.uniform(0.0, 45.0 * 60.0, size=n_tot)

                    rou_xml = SUMO_DIR / f"lg2_{sink_name}_{s2_durum}_{mode_id}_s{seed}.rou.xml"
                    r_root = ET.Element("routes")
                    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

                    veh_items = []
                    d_idx = 0
                    for sr, n_veh in zip(kk_df.itertuples(index=False), alloc):
                        if n_veh <= 0:
                            continue
                        sn = int(sr.snap_node)
                        p = paths.get(sn)
                        if not p or len(p) <= 1:
                            d_idx += int(n_veh)
                            continue
                        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in uv_to_eid]
                        if not eids:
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
                    durs_dk = []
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
                        "sink_kumesi": sink_name, "s2_durum": s2_durum, "cikis_modu": mode_id, "seed": seed,
                        "bireysel_p50_dk": float(np.median(durs_dk)) if durs_dk else np.nan,
                        "bireysel_p90_dk": float(np.percentile(durs_dk, 90)) if durs_dk else np.nan,
                        "tamamlanma_dk": float(tamam_dk),
                        "maks_ag_kuyruk_arac": int(max_halt),
                    })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(TAB_DIR / "sumo_kaynaklar_s2_isikli_v.csv", index=False)
    print("\n=== IŞIKLI AĞ KAYNAKLAR S2 SONUÇLARI (10 TOHUM MEDYAN) ===")
    print(df_out.groupby(["sink_kumesi", "s2_durum", "cikis_modu"])[["bireysel_p50_dk", "bireysel_p90_dk", "tamamlanma_dk", "maks_ag_kuyruk_arac"]].median().round(2).to_string())
    print(f"SÜRE: {time.perf_counter() - t0:.2f} sn")


if __name__ == "__main__":
    main()
