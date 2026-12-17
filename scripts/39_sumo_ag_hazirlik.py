"""4.10-1b/c/d: OSM graphml -> SUMO .net.xml dönüşümü, boş yol sağlama testi ve araç üretimi tasarımı."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import sumolib
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
PROC_DIR = ROOT / "data" / "processed"
SUMO_DIR = PROC_DIR / "sumo"
TAB_DIR = ROOT / "outputs" / "tables"

NETCONVERT_EXE = Path(sys.executable).parent / "netconvert.exe"
SUMO_EXE = Path(sys.executable).parent / "sumo.exe"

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


def build_sumo_net(area_key: str) -> tuple[Path, dict[tuple[int, int], str], nx.MultiDiGraph]:
    SUMO_DIR.mkdir(parents=True, exist_ok=True)
    G, all_sinks = m27._prepare_graph_and_sinks(area_key)
    nodes_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="nodes").to_crs("EPSG:5253")
    edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area_key}.gpkg", layer="edges").to_crs("EPSG:5253")

    nod_xml = SUMO_DIR / f"{area_key}.nod.xml"
    edg_xml = SUMO_DIR / f"{area_key}.edg.xml"
    net_xml = SUMO_DIR / f"{area_key}.net.xml"

    # Düğüm XML (EPSG:5253 metrik koordinatlar)
    n_root = ET.Element("nodes")
    node_xy: dict[int, tuple[float, float]] = {}
    for nr in nodes_gdf.itertuples(index=False):
        nid = int(nr.osmid)
        x, y = float(nr.geometry.x), float(nr.geometry.y)
        node_xy[nid] = (x, y)
        ET.SubElement(n_root, "node", id=str(nid), x=f"{x:.2f}", y=f"{y:.2f}")
    ET.ElementTree(n_root).write(nod_xml, encoding="utf-8", xml_declaration=True)

    # Kenar XML: config.yaml default_lanes ve default_speed_kmh (OSM maxspeed varsa öncelikli)
    def_lanes = CFG["roads"]["default_lanes"]
    e_root = ET.Element("edges")
    uv_to_eid: dict[tuple[int, int], str] = {}
    n_osm_maxspeed = 0
    n_total_edges = 0
    n_oneway = 0

    for idx, er in enumerate(edges_gdf.itertuples(index=False)):
        u, v = int(er.u), int(er.v)
        if u == v or u not in node_xy or v not in node_xy:
            continue
        hw = v2._clean_hw(getattr(er, "highway", "unclassified"))
        sp_raw = getattr(er, "maxspeed", None)
        sp_val = None
        if sp_raw is not None and not pd.isna(sp_raw):
            try:
                sp_val = float(str(sp_raw).split()[0])
            except ValueError:
                sp_val = None
        if sp_val is not None and sp_val > 0:
            n_osm_maxspeed += 1
        else:
            sp_val = float(v2.DEFAULT_SPEED.get(hw, 30.0))

        lanes = int(def_lanes.get(hw, 1))
        eid = f"{u}_{v}_{idx}"
        uv_to_eid.setdefault((u, v), eid)
        if not G.has_edge(v, u):
            n_oneway += 1

        coords = list(er.geometry.coords)
        shape_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        ET.SubElement(
            e_root, "edge",
            id=eid, **{"from": str(u), "to": str(v)},
            numLanes=str(lanes), speed=f"{sp_val / 3.6:.3f}",
            shape=shape_str,
        )
        n_total_edges += 1
    ET.ElementTree(e_root).write(edg_xml, encoding="utf-8", xml_declaration=True)

    proc = subprocess.run(
        [
            str(NETCONVERT_EXE),
            "--node-files", str(nod_xml),
            "--edge-files", str(edg_xml),
            "--output-file", str(net_xml),
            "--geometry.remove", "false",
            "--no-internal-links", "false",
        ],
        capture_output=True, text=True, check=True,
    )
    warns = [ln for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if "Warning" in ln]
    net = sumolib.net.readNet(str(net_xml))
    sumo_edges = net.getEdges()
    sumo_nodes = net.getNodes()
    tls_count = sum(1 for n in sumo_nodes if n.getType() == "traffic_light")

    # Bağlantısız kenar sayısı (SUMO ağı üzerinde en büyük zayıf bağlı bileşen dışı)
    ug = nx.Graph()
    for e in sumo_edges:
        ug.add_edge(e.getFromNode().getID(), e.getToNode().getID())
    comps = sorted(nx.connected_components(ug), key=len, reverse=True)
    main_comp = comps[0] if comps else set()
    disc_edges = sum(1 for e in sumo_edges if e.getFromNode().getID() not in main_comp)

    print(f"\n=== 1b) SUMO AĞI ({area_key}) ===")
    print(f"  SUMO kenar={len(sumo_edges)}, düğüm={len(sumo_nodes)} (kaynak kenar={n_total_edges})")
    print(f"  netconvert uyarı sayısı={len(warns)} (örnek: {warns[:2]})")
    print(f"  Bağlantısız (ana bileşen dışı) kenar={disc_edges}")
    print(f"  OSM maxspeed bulunan kenar={n_osm_maxspeed}/{n_total_edges} ({100.0*n_osm_maxspeed/n_total_edges:.2f}%)")
    print(f"  Trafik ışığı sayısı={tls_count} | Tek yönlü kenar={n_oneway}/{n_total_edges}")
    return net_xml, uv_to_eid, G


def run_empty_road_verification(area_key: str, net_xml: Path, uv_to_eid: dict[tuple[int, int], str]) -> pd.DataFrame:
    """1c) Her mahalleden 20 hane seçip boş yolda SUMO süresini t_seyahat_dk ile karşılaştırır."""
    G, all_sinks = m27._prepare_graph_and_sinks(area_key)
    D = m27._build_simple_digraph(G)
    D_rev = D.reverse(copy=False)
    dists, paths = nx.multi_source_dijkstra(D_rev, all_sinks, weight="travel_time_s")
    hdf, _ = m26.build_area_household_routes(area_key)

    rng = np.random.default_rng(42)
    sample_rows = []
    rou_xml = SUMO_DIR / f"{area_key}_test20.rou.xml"
    trip_xml = SUMO_DIR / f"{area_key}_test20_tripinfo.xml"
    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", maxSpeed="35.0")

    vid = 0
    for mah, g in hdf.groupby("mahalle"):
        valid_g = g[g["snap_node"].isin(dists)].copy()
        # Yolu en az 1 kenar içeren haneler (snap_node doğrudan sink üzerinde olmayanlar)
        valid_g = valid_g[valid_g["t_seyahat_dk"] > 0.01]
        chosen = valid_g.sample(n=min(20, len(valid_g)), random_state=42)
        for cr in chosen.itertuples(index=False):
            sn = int(cr.snap_node)
            p = paths[sn]
            edge_ids = []
            for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                eid = uv_to_eid.get((a, b))
                if eid:
                    edge_ids.append(eid)
            if not edge_ids:
                continue
            vid += 1
            v_name = f"v_{vid}"
            dep_s = (vid - 1) * 2000  # boş yol garantisi: her araç 2000 s arayla
            veh = ET.SubElement(r_root, "vehicle", id=v_name, type="car", depart=str(dep_s), departSpeed="max")
            ET.SubElement(veh, "route", edges=" ".join(edge_ids))
            sample_rows.append({
                "area": area_key, "mahalle": mah, "veh_id": v_name,
                "t_seyahat_dk_47": float(cr.t_seyahat_dk),
                "n_edges": len(edge_ids),
            })

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    subprocess.run(
        [
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
            "--tripinfo-output", str(trip_xml), "--no-warnings", "true", "--no-step-log", "true",
        ],
        capture_output=True, text=True, check=True,
    )

    tree = ET.parse(trip_xml)
    dur_map = {el.attrib["id"]: float(el.attrib["duration"]) / 60.0 for el in tree.getroot().findall("tripinfo")}
    s_df = pd.DataFrame(sample_rows)
    s_df["sumo_dk"] = s_df["veh_id"].map(dur_map)
    s_df["fark_dk"] = s_df["sumo_dk"] - s_df["t_seyahat_dk_47"]
    s_df["fark_pct"] = 100.0 * s_df["fark_dk"] / s_df["t_seyahat_dk_47"]
    return s_df


def part1d_vehicle_design() -> None:
    """1d) Araç üretimi tasarımı (henüz araç üretmeden): ceil(pop/ppv) vs toplam-korumalı olasılıklı yuvarlama."""
    hdf = pd.read_csv(TAB_DIR / "waset_wrset_hane_seyahat_g.csv")
    rng = np.random.default_rng(42)
    rows = []
    for ppv in CFG["evacuation"]["persons_per_vehicle"]:
        for mah, g in hdf.groupby("mahalle"):
            pops = g["pop_area_bina"].values
            n_ceil = int(np.sum(np.ceil(pops / float(ppv))))
            exact_tot = float(np.sum(pops) / float(ppv))
            # Toplamı koruyan olasılıklı / Hamilton yuvarlama
            base = np.floor(pops / float(ppv)).astype(int)
            rem = (pops / float(ppv)) - base
            need = int(round(exact_tot)) - int(np.sum(base))
            order = np.argsort(-rem)
            alloc = base.copy()
            if need > 0:
                alloc[order[:need]] += 1
            rows.append({
                "ppv": ppv, "mahalle": mah, "n_bina": len(g),
                "nufus": round(float(np.sum(pops)), 1),
                "arac_ceil": n_ceil,
                "arac_exact_div_ppv": round(exact_tot, 1),
                "arac_toplam_korumali": int(np.sum(alloc)),
            })
    df_v = pd.DataFrame(rows)
    df_v.to_csv(TAB_DIR / "sumo_arac_tasarim_q.csv", index=False)
    print("\n=== 1d) ARAÇ ÜRETİMİ TASARIMI (HENÜZ ARAÇ ÜRETİLMEDİ) ===")
    print(df_v.to_string(index=False))
    print("\n  Toplam (4 mahalle) ppv bazında:")
    print(df_v.groupby("ppv")[["n_bina", "nufus", "arac_ceil", "arac_exact_div_ppv", "arac_toplam_korumali"]].sum().to_string())


def main() -> None:
    test_dfs = []
    for area in ["bornova_yakakoy", "buca"]:
        net_xml, uv_map, _ = build_sumo_net(area)
        tdf = run_empty_road_verification(area, net_xml, uv_map)
        test_dfs.append(tdf)
    all_t = pd.concat(test_dfs, ignore_index=True)
    all_t.to_csv(TAB_DIR / "sumo_saglama_testi_q.csv", index=False)
    print("\n=== 1c) SUMO BOŞ YOL SAĞLAMA TESTİ (MAHALLE BAŞINA 20 HANE) ===")
    print(all_t.groupby("mahalle")[["t_seyahat_dk_47", "sumo_dk", "fark_dk", "fark_pct"]].agg(["count", "median", "min", "max"]).round(3).to_string())
    gt10 = all_t[all_t["fark_pct"].abs() > 10.0]
    print(f"  |fark| > %10 olan hane sayısı: {len(gt10)} / {len(all_t)}")
    part1d_vehicle_design()


if __name__ == "__main__":
    main()
