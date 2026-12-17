"""4.10-Pilot (Madde 6): Yıldızlar YL_S5E_100m_1 (S5E_f, waf=1.00, k=1.5, en ağır koşul)
t0 = 30, 45, 60 dk, eşzamanlı çıkış, ppv=2.5, 10 tohum (42..51), TraCI ile dinamik kapanış.
"""

from __future__ import annotations

import importlib.util
import math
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
import yaml
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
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


def get_yl_s5e_worst_vmap(waf: float = 1.00, k: float = 1.5) -> tuple[dict[tuple[int, int], float], dict[str, dict]]:
    """YL_S5E_100m_1 en ağır koşul (Gunduz/LTBJ_P95/yuksek/kuru) varış haritasını üretir."""
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")
    rcfg = mat_f[
        (mat_f["point_id"] == "YL_S5E_100m_1")
        & (mat_f["period"] == "Gunduz")
        & (mat_f["wind_source"] == "LTBJ_P95")
        & (mat_f["fuel_set"] == "yuksek")
        & (mat_f["moisture_level"] == "kuru")
    ].iloc[0].to_dict()
    rcfg["forest_waf"] = waf

    ctx = m22.prepare_area_context("buca")
    csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)
    rows, cols = ctx["shape"]
    ir = ign_f.loc["YL_S5E_100m_1"]
    ign_node = int(ir["row"]) * cols + int(ir["col"])
    t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[ign_node], min_only=True).reshape((rows, cols)) / float(k)

    vmap: dict[tuple[int, int], float] = {}
    for u, v, _, _, _, _, in_grid, bufs in ctx["egress_pix"]["yuksek"]:
        if not in_grid:
            continue
        v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
        if math.isfinite(v30):
            ui, vi = int(u), int(v)
            vmap[(ui, vi)] = min(vmap.get((ui, vi), 1e18), v30)
    return vmap, ctx


def freeflow_48_reference(vmap: dict[tuple[int, int], float], t0_list: list[float]) -> dict[float, dict]:
    """Aynı koşul ve t0 için 4.8 serbest akış dinamik yeniden yönlendirme sonucu."""
    G, all_sinks = m27._prepare_graph_and_sinks("buca")
    D = m27._build_simple_digraph(G)
    D_rev = D.reverse(copy=False)
    vmap_bi = dict(vmap)
    for (u, v), vt in list(vmap.items()):
        if D.has_edge(v, u):
            vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)

    hdf, _ = m26.build_area_household_routes("buca")
    yl = hdf[hdf["mahalle"] == "Yıldızlar"].copy()
    tot_pop = float(yl["pop_area_bina"].sum())

    out = {}
    for t0 in t0_list:
        closed = {uv for uv, vt in vmap_bi.items() if vt <= t0 and D.has_edge(uv[0], uv[1])}
        Dr = D_rev.copy()
        for u, v in closed:
            if Dr.has_edge(v, u):
                Dr.remove_edge(v, u)
        dists, paths = nx.multi_source_dijkstra(Dr, all_sinks, weight="travel_time_s")

        n_fail = 0
        pop_fail = 0.0
        comp_times = []
        for sr in yl.itertuples(index=False):
            sn = int(sr.snap_node)
            if sn not in dists:
                n_fail += 1
                pop_fail += float(sr.pop_area_bina)
            else:
                p = paths[sn]
                t_cum = t0
                cut = False
                for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
                    t_cum += float(D[a][b]["travel_time_s"]) / 60.0
                    vt = vmap_bi.get((a, b))
                    if vt is not None and vt <= t_cum:
                        cut = True
                        break
                if cut:
                    n_fail += 1
                    pop_fail += float(sr.pop_area_bina)
                else:
                    comp_times.append(float(dists[sn]) / 60.0)
        out[t0] = {
            "ff_kalan_hane": n_fail,
            "ff_cikamayan_nufus_pct": round(100.0 * pop_fail / tot_pop, 2),
            "ff_p50_seyahat_dk": round(float(np.median(comp_times)), 2) if comp_times else np.nan,
            "ff_p90_seyahat_dk": round(float(np.percentile(comp_times, 90)), 2) if comp_times else np.nan,
        }
    return out


def run_sumo_single(
    seed: int,
    t0_min: float,
    yl_df: pd.DataFrame,
    dists: dict,
    paths: dict,
    uv_to_eid: dict[tuple[int, int], str],
    eid_to_close_s: dict[str, float],
    net_xml: Path,
    edge_meta: dict[str, tuple[str, str]],
) -> tuple[dict, dict[str, tuple[int, float]]]:
    rng = np.random.default_rng(seed)
    pops = yl_df["pop_area_bina"].values
    ppv = 2.5
    exact = pops / ppv
    base = np.floor(exact).astype(int)
    rem = exact - base
    need = int(round(float(np.sum(exact)))) - int(np.sum(base))
    alloc = base.copy()
    if need > 0 and np.sum(rem) > 0:
        chosen = rng.choice(len(pops), size=need, replace=False, p=rem / np.sum(rem))
        alloc[chosen] += 1

    t0_s = t0_min * 60.0
    rou_xml = SUMO_DIR / f"pilot_s{seed}_t{int(t0_min)}.rou.xml"
    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    veh_pop: dict[str, float] = {}
    n_sink_zero = 0
    vid = 0
    for idx_b, (sr, n_veh) in enumerate(zip(yl_df.itertuples(index=False), alloc)):
        if n_veh <= 0:
            continue
        sn = int(sr.snap_node)
        p = paths.get(sn)
        if not p or len(p) <= 1:
            n_sink_zero += int(n_veh)
            continue
        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in uv_to_eid]
        if not eids:
            n_sink_zero += int(n_veh)
            continue
        pop_per_veh = float(sr.pop_area_bina) / float(n_veh)
        for _ in range(int(n_veh)):
            vid += 1
            vname = f"v_{vid}"
            veh_pop[vname] = pop_per_veh
            veh = ET.SubElement(r_root, "vehicle", id=vname, type="car", depart=f"{t0_s:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

    # Kapanışları zaman sırasına göre sırala
    close_schedule = sorted([(tc, eid) for eid, tc in eid_to_close_s.items()], key=lambda x: x[0])
    close_ptr = 0
    closed_eids: set[str] = set()
    caught_vehs: set[str] = set()
    arrived_times: list[float] = [0.0] * n_sink_zero

    sumo_cmd = [
        str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
        "--begin", str(int(t0_s)),
        "--step-length", "5.0",
        "--device.rerouting.probability", "1.0",
        "--device.rerouting.period", "15",
        "--ignore-route-errors", "true",
        "--time-to-teleport", "-1",
        "--no-warnings", "true", "--no-step-log", "true",
    ]
    traci.start(sumo_cmd)

    # Başlangıçtan önce (t <= t0_s) kapanmış kenarları hemen kapat
    while close_ptr < len(close_schedule) and close_schedule[close_ptr][0] <= t0_s:
        _, eid = close_schedule[close_ptr]
        traci.edge.setDisallowed(eid, ["passenger"])
        closed_eids.add(eid)
        close_ptr += 1

    q_vehs_series = []
    q_m_series = []
    edge_stats: dict[str, list] = {}  # eid -> [max_veh, halt_veh_s]
    max_sim_s = t0_s + 3600.0 * 4  # en fazla 4 saat simülasyon
    stuck_vehs: set[str] = set()

    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            t_cur = traci.simulation.getTime()
            if t_cur > max_sim_s:
                for rv in traci.vehicle.getIDList():
                    stuck_vehs.add(rv)
                break

            while close_ptr < len(close_schedule) and close_schedule[close_ptr][0] <= t_cur:
                _, eid = close_schedule[close_ptr]
                if eid not in closed_eids:
                    for cv in traci.edge.getLastStepVehicleIDs(eid):
                        if cv not in caught_vehs:
                            caught_vehs.add(cv)
                            traci.vehicle.remove(cv)
                    traci.edge.setDisallowed(eid, ["passenger"])
                    closed_eids.add(eid)
                close_ptr += 1

            traci.simulationStep()
            t_now = traci.simulation.getTime()
            for av in traci.simulation.getArrivedIDList():
                arrived_times.append((t_now - t0_s) / 60.0)

            active_ids = traci.vehicle.getIDList()
            if not active_ids and close_ptr >= len(close_schedule):
                break
            # Kuyruk ve kenar yükü
            tot_halt = 0
            if active_ids:
                # Yalnız araç bulunan kenarları tara
                seen_e = set()
                for v_id in active_ids:
                    eid_v = traci.vehicle.getRoadID(v_id)
                    if eid_v.startswith(":") or eid_v == "":
                        continue
                    if eid_v not in seen_e:
                        seen_e.add(eid_v)
                        nv = traci.edge.getLastStepVehicleNumber(eid_v)
                        nh = traci.edge.getLastStepHaltingNumber(eid_v)
                        tot_halt += nh
                        st_e = edge_stats.setdefault(eid_v, [0, 0.0])
                        if nv > st_e[0]:
                            st_e[0] = nv
                        st_e[1] += nh * 5.0
                # Eğer tüm kalan araçlar > 600 s hareketsiz sıkıştıysa (alternatifsiz düğüm), cikamadi say
                if tot_halt == len(active_ids) and tot_halt > 0:
                    # Her aracın çıkışa rotası var mı kontrol et
                    any_movable = False
                    for v_id in active_ids[:10]:
                        if traci.vehicle.getSpeed(v_id) > 0.2:
                            any_movable = True
                            break
                    if not any_movable and (t_now - t0_s) > 1200.0:
                        for rv in active_ids:
                            stuck_vehs.add(rv)
                        break

            q_vehs_series.append(tot_halt)
            q_m_series.append(tot_halt * 7.0)  # 4.5 m araç + 2.5 m minGap = 7.0 m
    finally:
        traci.close()

    fail_all = caught_vehs | stuck_vehs
    pop_fail = sum(veh_pop.get(v, 0.0) for v in fail_all)
    tot_pop_yl = float(yl_df["pop_area_bina"].sum())

    summary = {
        "seed": seed, "t0_min": int(t0_min),
        "toplam_arac": vid + n_sink_zero,
        "cikan_arac": len(arrived_times),
        "yolda_yakalanan_arac": len(caught_vehs),
        "sikisan_arac": len(stuck_vehs),
        "cikamayan_nufus_pct": 100.0 * pop_fail / tot_pop_yl,
        "p50_seyahat_dk": float(np.median(arrived_times)) if arrived_times else np.nan,
        "p90_seyahat_dk": float(np.percentile(arrived_times, 90)) if arrived_times else np.nan,
        "maks_kuyruk_arac": int(max(q_vehs_series)) if q_vehs_series else 0,
        "ort_kuyruk_arac": float(np.mean(q_vehs_series)) if q_vehs_series else 0.0,
        "maks_kuyruk_m": float(max(q_m_series)) if q_m_series else 0.0,
        "ort_kuyruk_m": float(np.mean(q_m_series)) if q_m_series else 0.0,
    }
    return summary, {k: (v[0], v[1]) for k, v in edge_stats.items()}


def main() -> None:
    t_start = time.perf_counter()
    vmap, _ = get_yl_s5e_worst_vmap(waf=1.00, k=1.5)
    t0_list = [30.0, 45.0, 60.0]
    ff_ref = freeflow_48_reference(vmap, t0_list)

    G, all_sinks = m27._prepare_graph_and_sinks("buca")
    D = m27._build_simple_digraph(G)
    D_rev = D.reverse(copy=False)
    dists, paths = nx.multi_source_dijkstra(D_rev, all_sinks, weight="travel_time_s")
    hdf, _ = m26.build_area_household_routes("buca")
    yl_df = hdf[hdf["mahalle"] == "Yıldızlar"].copy().reset_index(drop=True)

    edg_tree = ET.parse(SUMO_DIR / "buca.edg.xml")
    uv_to_eid: dict[tuple[int, int], str] = {}
    eid_meta: dict[str, tuple[str, str]] = {}
    for el in edg_tree.getroot().findall("edge"):
        eid = el.attrib["id"]
        u, v = int(el.attrib["from"]), int(el.attrib["to"])
        uv_to_eid.setdefault((u, v), eid)
        eid_meta[eid] = (str(u), str(v))

    eid_to_close_s: dict[str, float] = {}
    for (u, v), vt in vmap.items():
        for a, b in [(u, v), (v, u)]:
            eid = uv_to_eid.get((a, b))
            if eid:
                eid_to_close_s[eid] = min(eid_to_close_s.get(eid, 1e18), vt * 60.0)

    net_xml = SUMO_DIR / "buca.net.xml"
    seeds = list(range(42, 52))  # 10 tohum

    all_runs = []
    agg_edge_stats: dict[str, list] = {}
    for t0 in t0_list:
        for s in seeds:
            sm, est = run_sumo_single(s, t0, yl_df, dists, paths, uv_to_eid, eid_to_close_s, net_xml, eid_meta)
            all_runs.append(sm)
            for eid, (mxv, hts) in est.items():
                cur = agg_edge_stats.setdefault(eid, [0, 0.0, 0])
                cur[0] = max(cur[0], mxv)
                cur[1] += hts
                cur[2] += 1
        print(f"  t0={int(t0)} dk (10 tohum) tamamlandı ({time.perf_counter()-t_start:.1f}s)", flush=True)

    rdf = pd.DataFrame(all_runs)
    rdf.to_csv(TAB_DIR / "sumo_pilot_tohumlar_r.csv", index=False)

    summ_rows = []
    for t0 in t0_list:
        sub = rdf[rdf["t0_min"] == int(t0)]
        ff = ff_ref[t0]
        summ_rows.append({
            "t0_min": int(t0),
            "sumo_p50_dk_med": round(float(sub["p50_seyahat_dk"].median()), 2),
            "sumo_p90_dk_med": round(float(sub["p90_seyahat_dk"].median()), 2),
            "ff_48_p50_dk": ff["ff_p50_seyahat_dk"],
            "ff_48_p90_dk": ff["ff_p90_seyahat_dk"],
            "maks_kuyruk_arac_med": round(float(sub["maks_kuyruk_arac"].median()), 1),
            "maks_kuyruk_m_med": round(float(sub["maks_kuyruk_m"].median()), 1),
            "ort_kuyruk_arac_med": round(float(sub["ort_kuyruk_arac"].median()), 1),
            "ort_kuyruk_m_med": round(float(sub["ort_kuyruk_m"].median()), 1),
            "yakalanan_arac_med": round(float(sub["yolda_yakalanan_arac"].median()), 1),
            "sikisan_arac_med": round(float(sub["sikisan_arac"].median()), 1),
            "sumo_cikamayan_nufus_pct_med": round(float(sub["cikamayan_nufus_pct"].median()), 2),
            "ff_48_cikamayan_nufus_pct": ff["ff_cikamayan_nufus_pct"],
        })
    sdf = pd.DataFrame(summ_rows)
    sdf.to_csv(TAB_DIR / "sumo_pilot_ozet_r.csv", index=False)

    edges_gdf = gpd.read_file(PROC_DIR / "roads_buca.gpkg", layer="edges")
    uv_name = {(int(r.u), int(r.v)): (str(r.highway), str(r.name)) for r in edges_gdf.itertuples(index=False)}
    top10_rows = []
    for eid, (mxv, sum_hts, cnt) in sorted(agg_edge_stats.items(), key=lambda x: x[1][1], reverse=True)[:10]:
        u_s, v_s = eid_meta[eid]
        hw, nm = uv_name.get((int(u_s), int(v_s)), ("", ""))
        top10_rows.append({
            "edge_id": eid, "u": u_s, "v": v_s, "highway": hw, "name": nm,
            "maks_arac": mxv, "ort_kuyruk_arac_sn": round(sum_hts / cnt, 1),
        })
    t10_df = pd.DataFrame(top10_rows)
    t10_df.to_csv(TAB_DIR / "sumo_pilot_top10_kenar_r.csv", index=False)

    print("\n=== 6) SUMO PİLOT vs 4.8 SERBEST AKIŞ (YL_S5E_100m_1, waf=1.00, k=1.5, 10 TOHUM MEDYAN) ===")
    print(sdf.to_string(index=False))
    print("\n=== EN YÜKLÜ 10 KENAR (SUMO PİLOT) ===")
    print(t10_df.to_string(index=False))
    print(f"\nPİLOT TOPLAM SÜRE: {time.perf_counter() - t_start:.2f} sn")


if __name__ == "__main__":
    main()
