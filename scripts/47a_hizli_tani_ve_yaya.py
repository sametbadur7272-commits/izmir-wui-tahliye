"""4.10-Kapanış Adım 1 (Hızlı tanı + Maddeler 3-detay, 5, 6):
- Madde 3 detay: Zafer F132 (t0=45) en yüksek gecikmeli aracı ve kenarı tek tek incele
- Madde 5: Buca bbox'ta <=50 m eşlenemeyen 11 trafik ışığını listele
- Madde 6: A sınıfı için yaya çıkışı basit sınırı (0.5, 1.0, 1.4 m/sn — varsayım)
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import traci
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import Point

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


def part5_unmatched_lights() -> None:
    print("=== 5) EŞLENEMEYEN 11 TRAFİK IŞIĞI (> 50 m) ===")
    sigs = []
    for jf in (ROOT / "cache").glob("*.json"):
        d = json.loads(jf.read_text(encoding="utf-8", errors="ignore"))
        if not isinstance(d, dict):
            continue
        for el in d.get("elements", []):
            if el.get("type") == "node" and el.get("tags", {}).get("highway") == "traffic_signals":
                sigs.append((int(el["id"]), float(el["lon"]), float(el["lat"])))

    gdf_sig = gpd.GeoDataFrame(
        sigs, columns=["osm_id", "lon", "lat"],
        geometry=[Point(x[1], x[2]) for x in sigs], crs=4326,
    ).to_crs(5253).drop_duplicates("osm_id")

    nodes_gdf = gpd.read_file(PROC_DIR / "roads_buca.gpkg", layer="nodes").to_crs(5253)
    minx, miny, maxx, maxy = nodes_gdf.total_bounds
    in_buca = gdf_sig.cx[minx:maxx, miny:maxy].copy()
    joined = gpd.sjoin_nearest(in_buca, nodes_gdf[["osmid", "geometry"]], how="left", distance_col="dist_m")
    unm = joined[joined["dist_m"] > 50.0].sort_values("dist_m").copy()
    unm["x_5253"] = unm.geometry.x.round(1)
    unm["y_5253"] = unm.geometry.y.round(1)
    unm["en_yakin_kavsak_osmid"] = unm["osmid"].astype(int)
    unm["mesafe_m"] = unm["dist_m"].round(1)
    out = unm[["osm_id", "lon", "lat", "x_5253", "y_5253", "en_yakin_kavsak_osmid", "mesafe_m"]]
    out.to_csv(TAB_DIR / "buca_eslenemeyen_11_isik_x.csv", index=False)
    print(out.to_string(index=False))


def part3_zafer_f132_trace() -> None:
    print("\n=== 3-DETAY) ZAFER F132 (t0=45) EN YÜKSEK GECİKMELİ ARAÇ İNCELEMESİ ===")
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")
    row = mat_f[mat_f["run_id"] == "F132"].iloc[0]
    rcfg = row.to_dict()
    rcfg["forest_waf"] = 1.00

    ctx = m22.prepare_area_context("buca")
    csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)
    rows, cols = ctx["shape"]
    ir = ign_f.loc[row["point_id"]]
    ign_node = int(ir["row"]) * cols + int(ir["col"])
    t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[ign_node], min_only=True).reshape((rows, cols)) / 1.5
    vmap_k: dict[tuple[int, int], float] = {}
    for u, v, _, _, _, _, in_grid, bufs in ctx["egress_pix"][row["fuel_set"]]:
        if not in_grid:
            continue
        v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
        if math.isfinite(v30):
            ui, vi = int(u), int(v)
            vmap_k[(ui, vi)] = min(vmap_k.get((ui, vi), 1e18), v30)

    G, sinks = m27._prepare_graph_and_sinks("buca")
    D = m27._build_simple_digraph(G)
    D_rev = D.reverse(copy=False)
    vmap_bi = dict(vmap_k)
    for (u, v), vt in list(vmap_k.items()):
        if D.has_edge(v, u):
            vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)

    closed = {uv for uv, vt in vmap_bi.items() if vt <= 45.0 and D.has_edge(uv[0], uv[1])}
    Dr = D_rev.copy()
    for u, v in closed:
        if Dr.has_edge(v, u):
            Dr.remove_edge(v, u)
    _, paths_t0 = nx.multi_source_dijkstra(Dr, sinks, weight="travel_time_s")
    _, base_paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")

    edg_tree = ET.parse(SUMO_DIR / "buca.edg.xml")
    uv_to_eid = {}
    for el in edg_tree.getroot().findall("edge"):
        uv_to_eid.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), el.attrib["id"])

    e2c = {}
    for (u, v), vt in vmap_k.items():
        for a, b in [(u, v), (v, u)]:
            eid = uv_to_eid.get((a, b))
            if eid:
                e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

    hdf, _ = m26.build_area_household_routes("buca")
    zf = hdf[hdf["mahalle"] == "Zafer"].copy().reset_index(drop=True)
    pops = zf["pop_area_bina"].values

    # Boş yol (rerouting açık)
    import subprocess
    emp_rou = SUMO_DIR / "zf_emp_rr.rou.xml"
    emp_trip = SUMO_DIR / "zf_emp_rr_trip.xml"
    r0 = ET.Element("routes")
    ET.SubElement(r0, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    vid_sn = {}
    k_v = 0
    for sn in sorted(set(zf["snap_node"].astype(int))):
        p = base_paths.get(sn)
        if not p or len(p) <= 1:
            continue
        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in uv_to_eid]
        if not eids:
            continue
        k_v += 1
        vn = f"e_{k_v}"
        vid_sn[vn] = sn
        veh = ET.SubElement(r0, "vehicle", id=vn, type="car", depart=str((k_v - 1) * 1000), departLane="best")
        ET.SubElement(veh, "route", edges=" ".join(eids))
    ET.ElementTree(r0).write(emp_rou, encoding="utf-8", xml_declaration=True)
    subprocess.run([
        str(SUMO_EXE), "-n", str(SUMO_DIR / "buca.net.xml"), "-r", str(emp_rou),
        "--step-length", "5.0", "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
        "--tripinfo-output", str(emp_trip), "--no-warnings", "true", "--no-step-log", "true",
    ], capture_output=True, check=True)
    emp_sn = {vid_sn[el.attrib["id"]]: float(el.attrib["duration"]) / 60.0 for el in ET.parse(emp_trip).getroot().findall("tripinfo")}
    emp_rou.unlink(missing_ok=True)
    emp_trip.unlink(missing_ok=True)

    # 10 tohumda maks gecikmeli aracı bul
    worst_list = []
    for seed in range(42, 52):
        rng = np.random.default_rng(seed)
        exact = pops / 2.5
        base = np.floor(exact).astype(int)
        rem = exact - base
        need = int(round(float(np.sum(exact)))) - int(np.sum(base))
        alloc = base.copy()
        chosen = rng.choice(len(pops), size=need, replace=False, p=rem / np.sum(rem))
        alloc[chosen] += 1

        rou = SUMO_DIR / f"zf_dbg_s{seed}.rou.xml"
        rr = ET.Element("routes")
        ET.SubElement(rr, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
        vmeta = {}
        vid = 0
        for sr, nv in zip(zf.itertuples(index=False), alloc):
            if nv <= 0:
                continue
            sn = int(sr.snap_node)
            p = paths_t0.get(sn)
            if p is None or len(p) <= 1:
                continue
            eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in uv_to_eid]
            if not eids or e2c.get(eids[0], 1e18) <= 2700.0:
                continue
            for _ in range(int(nv)):
                vid += 1
                vn = f"v_{vid}"
                vmeta[vn] = (sn, eids[0], eids[-1], emp_sn.get(sn, 0.0))
                veh = ET.SubElement(rr, "vehicle", id=vn, type="car", depart="2700.0", departLane="best")
                ET.SubElement(veh, "route", edges=" ".join(eids))
        ET.ElementTree(rr).write(rou, encoding="utf-8", xml_declaration=True)

        traci.start([
            str(SUMO_EXE), "-n", str(SUMO_DIR / "buca.net.xml"), "-r", str(rou),
            "--begin", "2700", "--step-length", "5.0",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--seed", str(seed), "--ignore-route-errors", "true",
            "--time-to-teleport", "-1", "--no-warnings", "true", "--no-step-log", "true",
        ])
        cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
        cp = 0
        cl = set()
        while cp < len(cs) and cs[cp][0] <= 2700.0:
            traci.edge.setDisallowed(cs[cp][1], ["passenger"])
            cl.add(cs[cp][1])
            cp += 1
        max_del = -1.0
        max_info = None
        last_edge: dict[str, str] = {}
        wait_max: dict[str, float] = {}
        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                tc = traci.simulation.getTime()
                if tc > 2700.0 + 14400.0:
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
                for v in traci.vehicle.getIDList():
                    re = traci.vehicle.getRoadID(v)
                    if re and not re.startswith(":"):
                        last_edge[v] = re
                    wt = traci.vehicle.getAccumulatedWaitingTime(v)
                    if wt > wait_max.get(v, 0.0):
                        wait_max[v] = wt
                for av in traci.simulation.getArrivedIDList():
                    sn, e0, elast, edk = vmeta[av]
                    dur = (tn - 2700.0) / 60.0
                    dl = dur - edk
                    if dl > max_del:
                        max_del = dl
                        max_info = (seed, av, sn, e0, last_edge.get(av, "?"), round(dur, 2), round(edk, 2), round(dl, 2), round(wait_max.get(av, 0.0) / 60.0, 2))
        finally:
            traci.close()
        rou.unlink(missing_ok=True)
        if max_info:
            worst_list.append(max_info)

    wdf = pd.DataFrame(worst_list, columns=["seed", "veh_id", "snap_node", "ilk_kenar", "son_kenar", "sumo_dk", "bos_yol_dk", "gecikme_dk", "birikimli_bekleme_dk"])
    print(wdf.sort_values("gecikme_dk", ascending=False).to_string(index=False))


def part6_pedestrian_bound() -> None:
    print("\n=== 6) A SINIFI İÇİN YAYA ÇIKIŞI BASİT SINIRI (VARSAYIM HIZLAR: 0.5, 1.0, 1.4 m/sn) ===")
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")
    reps = [
        ("Yakaköy", "F086", 45.0),
        ("Zafer", "F132", 45.0),
        ("Kaynaklar", "F360", 45.0),
        ("Yıldızlar", "F232", 45.0),
        ("Yıldızlar_pilot", "F200", 30.0),
        ("Yıldızlar_pilot", "F200", 45.0),
        ("Yıldızlar_pilot", "F200", 60.0),
    ]

    area_cache = {}
    for area in ["buca", "bornova_yakakoy"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        # Kenar uzunluğu (m) ekle
        for u, v, data in G.edges(data=True):
            ui, vi = int(u), int(v)
            ln = float(data.get("length", 0.0))
            if "length_m" not in D[ui][vi] or ln < D[ui][vi]["length_m"]:
                D[ui][vi]["length_m"] = ln
        # Yaya çift yönlü yürüyebilir (tek yön kısıtı yok)
        G_ped = nx.Graph()
        for u, v, d in D.edges(data=True):
            lm = float(d.get("length_m", 0.0))
            if not G_ped.has_edge(u, v) or lm < G_ped[u][v]["length_m"]:
                G_ped.add_edge(u, v, length_m=lm)
        D_rev = D.reverse(copy=False)
        hdf, _ = m26.build_area_household_routes(area)
        area_cache[area] = {"ctx": ctx, "D": D, "D_rev": D_rev, "G_ped": G_ped, "sinks": sinks, "hdf": hdf}

    rows = []
    for label, rid, t0 in reps:
        r = mat_f[mat_f["run_id"] == rid].iloc[0]
        area = str(r["area"])
        mah = str(r["mahalle"])
        ac = area_cache[area]
        rcfg = r.to_dict()
        rcfg["forest_waf"] = 1.00
        csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rcfg)
        rs, cs = ac["ctx"]["shape"]
        ir = ign_f.loc[r["point_id"]]
        ign_node = int(ir["row"]) * cs + int(ir["col"])
        t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[ign_node], min_only=True).reshape((rs, cs)) / 1.5
        vmap_k: dict[tuple[int, int], float] = {}
        for u, v, _, _, _, _, in_grid, bufs in ac["ctx"]["egress_pix"][r["fuel_set"]]:
            if not in_grid:
                continue
            v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
            if math.isfinite(v30):
                ui, vi = int(u), int(v)
                vmap_k[(ui, vi)] = min(vmap_k.get((ui, vi), 1e18), v30)

        vmap_bi = dict(vmap_k)
        for (u, v), vt in list(vmap_k.items()):
            vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)

        # Araç için t0 anında Sınıf A haneleri
        closed_t0 = {uv for uv, vt in vmap_bi.items() if vt <= t0 and ac["D"].has_edge(uv[0], uv[1])}
        Dr = ac["D_rev"].copy()
        for u, v in closed_t0:
            if Dr.has_edge(v, u):
                Dr.remove_edge(v, u)
        _, paths_t0 = nx.multi_source_dijkstra(Dr, ac["sinks"], weight="travel_time_s")

        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy()
        A_households = []
        for sr in mah_df.itertuples(index=False):
            sn = int(sr.snap_node)
            p = paths_t0.get(sn)
            is_A = (p is None)
            if not is_A and len(p) > 1:
                u0, v0 = p[-1], p[-2]
                if vmap_bi.get((u0, v0), 1e18) <= t0:
                    is_A = True
            if is_A:
                A_households.append((sn, float(sr.pop_area_bina)))

        # En yakın çıkışa en kısa yürüme mesafesi (yaya grafında t0 anında kapalı kenarlar hariç; yoksa tam grafta bak)
        Gp_open = ac["G_ped"].copy()
        for (u, v), vt in vmap_bi.items():
            if vt <= t0 and Gp_open.has_edge(u, v):
                Gp_open.remove_edge(u, v)
        _, ped_paths_open = nx.multi_source_dijkstra(Gp_open, ac["sinks"], weight="length_m")

        for spd in [0.5, 1.0, 1.4]:
            n_A_hane = len(A_households)
            pop_A = sum(x[1] for x in A_households)
            n_ok = 0
            pop_ok = 0.0
            walk_times = []
            for sn, pop_b in A_households:
                pp = ped_paths_open.get(sn)
                if pp is None:
                    continue
                tc = t0
                cut = False
                for a, b in zip(reversed(pp[1:]), reversed(pp[:-1])):
                    tc += (float(Gp_open[a][b]["length_m"]) / spd) / 60.0
                    if vmap_bi.get((a, b), 1e18) <= tc:
                        cut = True
                        break
                if not cut:
                    n_ok += 1
                    pop_ok += pop_b
                    walk_times.append(tc - t0)
            rows.append({
                "senaryo": label, "run_id": rid, "t0_dk": int(t0), "yaya_hiz_msn_varsayim": spd,
                "A_hane": n_A_hane, "A_nufus": round(pop_A, 1),
                "yuruyerek_cikan_hane": n_ok, "yuruyerek_cikan_nufus": round(pop_ok, 1),
                "yolda_kesilen_hane": n_A_hane - n_ok, "yolda_kesilen_nufus": round(pop_A - pop_ok, 1),
                "yuruyus_sure_p50_dk": round(float(np.median(walk_times)), 2) if walk_times else np.nan,
            })

    df_ped = pd.DataFrame(rows)
    df_ped.to_csv(TAB_DIR / "sumo_a_sinifi_yaya_siniri_x.csv", index=False)
    print(df_ped.to_string(index=False))


def main() -> None:
    part5_unmatched_lights()
    part3_zafer_f132_trace()
    part6_pedestrian_bound()


if __name__ == "__main__":
    main()
