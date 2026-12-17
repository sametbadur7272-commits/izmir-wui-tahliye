"""4.10-Düzeltme Adım 1 (Maddeler 1 & 2):
1) SUMO kapanışı iki yönlü mü + paralel kenar var mı + Kaynaklar F360 (t0=45) kapatılan kenar sayısı vs 4.8 (vmap_bi)
2) Kaynaklar F360'ta 4.8'in 'yolda kesildi' dediği 3 hanenin kenar bazlı 4.8 vs SUMO zaman çizelgesi
+ egress_pix tampon anahtarlarını kontrol
"""

from __future__ import annotations

import importlib.util
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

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


def main() -> None:
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")
    rdict = mat_f[mat_f["run_id"] == "F360"].iloc[0].to_dict()
    rdict["forest_waf"] = 1.00

    ctx = m22.prepare_area_context("buca")
    print("egress_pix buffer keys:", sorted(ctx["egress_pix"]["yuksek"][0][7].keys()))

    csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rdict)
    rs, cs = ctx["shape"]
    ir = ign_f.loc[rdict["point_id"]]
    ign_node = int(ir["row"]) * cs + int(ir["col"])
    t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[ign_node], min_only=True).reshape((rs, cs)) / 1.5

    vmap_k = {}
    for u, v, _, _, _, _, in_grid, bufs in ctx["egress_pix"][rdict["fuel_set"]]:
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

    edg_tree = ET.parse(SUMO_DIR / "buca.edg.xml")
    uv_to_eids: dict[tuple[int, int], list[str]] = {}
    for el in edg_tree.getroot().findall("edge"):
        uv_to_eids.setdefault((int(el.attrib["from"]), int(el.attrib["to"])), []).append(el.attrib["id"])
    n_parallel = sum(1 for v in uv_to_eids.values() if len(v) > 1)
    uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}

    e2c_single = {}
    e2c_all = {}
    for (u, v), vt in vmap_k.items():
        for a, b in [(u, v), (v, u)]:
            if (a, b) in uv_to_eid:
                e2c_single[uv_to_eid[(a, b)]] = min(e2c_single.get(uv_to_eid[(a, b)], 1e18), vt * 60.0)
            for eid in uv_to_eids.get((a, b), []):
                e2c_all[eid] = min(e2c_all.get(eid, 1e18), vt * 60.0)

    n48_t0 = sum(1 for uv, vt in vmap_bi.items() if vt <= 45.0 and D.has_edge(uv[0], uv[1]))
    n48_all = sum(1 for uv, vt in vmap_bi.items() if D.has_edge(uv[0], uv[1]))
    nsumo_t0 = sum(1 for tc in e2c_single.values() if tc <= 45.0 * 60.0)
    nsumo_all = len(e2c_single)
    nsumo_par_t0 = sum(1 for tc in e2c_all.values() if tc <= 45.0 * 60.0)
    print(f"=== 1) İKİ YÖNLÜ KAPANMA & PARALEL KENAR KONTROLÜ (Kaynaklar F360, t0=45) ===")
    print(f"buca.edg.xml paralel (u,v) çifti sayısı: {n_parallel}")
    print(f"4.8 (vmap_bi, yönlü kenar): t<=45 dk kapalı={n48_t0}, toplam 720 dk={n48_all}")
    print(f"SUMO (uv_to_eid, tek eid/uv): t<=45 dk kapalı={nsumo_t0}, toplam 720 dk={nsumo_all}")
    print(f"SUMO (tüm paralel eid'ler): t<=45 dk kapalı={nsumo_par_t0}, toplam 720 dk={len(e2c_all)}")

    # 2) Kaynaklar F360'ta 4.8'in 'yolda kesildi' dediği 3 hane seç ve SUMO ile karşılaştır
    closed45 = {uv for uv, vt in vmap_bi.items() if vt <= 45.0 and D.has_edge(uv[0], uv[1])}
    Dr = D_rev.copy()
    for u, v in closed45:
        if Dr.has_edge(v, u):
            Dr.remove_edge(v, u)
    dists, paths = nx.multi_source_dijkstra(Dr, sinks, weight="travel_time_s")

    hdf, _ = m26.build_area_household_routes("buca")
    kk_df = hdf[hdf["mahalle"] == "Kaynaklar"].copy().reset_index(drop=True)

    cut_samples = []
    for idx, sr in enumerate(kk_df.itertuples(index=False)):
        sn = int(sr.snap_node)
        if sn not in dists:
            continue
        p = paths[sn]
        tc = 45.0
        for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
            tc += float(D[a][b]["travel_time_s"]) / 60.0
            vt = vmap_bi.get((a, b))
            if vt is not None and vt <= tc:
                cut_samples.append((idx, sn, p, (a, b), tc, vt))
                break

    print(f"\n=== 2) KAYNAKLAR F360 4.8 'YOLDA KESİLDİ' HANELERİ (toplam {len(cut_samples)} hane) ===")
    # Benzersiz snap_node'lardan 3 örnek al
    seen_sn = set()
    picks = []
    for item in cut_samples:
        if item[1] not in seen_sn:
            seen_sn.add(item[1])
            picks.append(item)
        if len(picks) == 3:
            break

    # SUMO seed=42 koşusu içinde bu 3 hanenin aracını adım adım izle
    rng = np.random.default_rng(42)
    pops = kk_df["pop_area_bina"].values
    exact = pops / 2.5
    base = np.floor(exact).astype(int)
    rem = exact - base
    need = int(round(float(np.sum(exact)))) - int(np.sum(base))
    alloc = base.copy()
    chosen = rng.choice(len(pops), size=need, replace=False, p=rem / np.sum(rem))
    alloc[chosen] += 1

    rou_xml = SUMO_DIR / "dbg_f360_s42.rou.xml"
    rr = ET.Element("routes")
    ET.SubElement(rr, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    watch_vehs = {}  # vname -> pick_idx
    pick_sns = {x[1]: x for x in picks}
    vid = 0
    for sr, nv in zip(kk_df.itertuples(index=False), alloc):
        sn = int(sr.snap_node)
        if nv <= 0 or sn not in dists or len(paths[sn]) <= 1:
            continue
        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(paths[sn][1:]), reversed(paths[sn][:-1])) if (a, b) in uv_to_eid]
        if not eids or e2c_single.get(eids[0], 1e18) <= 2700.0:
            continue
        for j in range(int(nv)):
            vid += 1
            vn = f"v_{vid}"
            if sn in pick_sns and sn not in watch_vehs.values():
                watch_vehs[vn] = sn
            veh = ET.SubElement(rr, "vehicle", id=vn, type="car", depart="2700.0", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(eids))
    ET.ElementTree(rr).write(rou_xml, encoding="utf-8", xml_declaration=True)

    traci.start([
        str(SUMO_EXE), "-n", str(SUMO_DIR / "buca.net.xml"), "-r", str(rou_xml),
        "--begin", "2700", "--step-length", "5.0",
        "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
        "--seed", "42", "--ignore-route-errors", "true",
        "--time-to-teleport", "-1", "--no-warnings", "true", "--no-step-log", "true",
    ])
    cs = sorted([(tc, eid) for eid, tc in e2c_single.items()], key=lambda x: x[0])
    cp = 0
    cl = set()
    while cp < len(cs) and cs[cp][0] <= 2700.0:
        traci.edge.setDisallowed(cs[cp][1], ["passenger"])
        cl.add(cs[cp][1])
        cp += 1

    trace: dict[str, list[tuple[float, str]]] = {vn: [] for vn in watch_vehs}
    arr_t: dict[str, float] = {}
    caught_t: dict[str, tuple[float, str]] = {}
    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            tc = traci.simulation.getTime()
            if tc > 2700.0 + 7200.0:
                break
            while cp < len(cs) and cs[cp][0] <= tc:
                eid = cs[cp][1]
                if eid not in cl:
                    for cv in traci.edge.getLastStepVehicleIDs(eid):
                        if cv in watch_vehs:
                            caught_t[cv] = (tc / 60.0, eid)
                        traci.vehicle.remove(cv)
                    traci.edge.setDisallowed(eid, ["passenger"])
                    cl.add(eid)
                cp += 1
            traci.simulationStep()
            tn = traci.simulation.getTime()
            for vn in watch_vehs:
                if vn in traci.vehicle.getIDList():
                    rd = traci.vehicle.getRoadID(vn)
                    if rd and not rd.startswith(":"):
                        if not trace[vn] or trace[vn][-1][1] != rd:
                            trace[vn].append((tn / 60.0, rd))
            for av in traci.simulation.getArrivedIDList():
                if av in watch_vehs:
                    arr_t[av] = tn / 60.0
    finally:
        traci.close()
    rou_xml.unlink(missing_ok=True)

    for vn, sn in watch_vehs.items():
        _, _, p, cut_uv, tc48, vt48 = pick_sns[sn]
        cut_eid = uv_to_eid[cut_uv]
        print(f"\n--- Hane snap_node={sn} (SUMO {vn}) ---")
        tc = 45.0
        for a, b in zip(reversed(p[1:]), reversed(p[:-1])):
            tc += float(D[a][b]["travel_time_s"]) / 60.0
            vt = vmap_bi.get((a, b))
            eid = uv_to_eid.get((a, b), "?")
            mark = " <-- 4.8 KESILDI" if (a, b) == cut_uv else ""
            vt_str = f"{vt:.2f}" if vt is not None else "inf"
            print(f"  4.8 kenar {eid} ({a}->{b}): kümülatif={tc:.2f} dk, kapanış={vt_str} dk{mark}")
        print(f"  SUMO durum: {'YAKALANDI ' + str(caught_t[vn]) if vn in caught_t else 'ÇIKTI t=' + f'{arr_t.get(vn, -1):.2f} dk'}")
        hit = [f"{t:.2f} dk" for t, rd in trace[vn] if rd == cut_eid]
        print(f"  SUMO'da 4.8'in kestiği kenara ({cut_eid}) giriş: {hit if hit else 'HİÇ GİRMEDİ (alternatif rota)'}")
        print(f"  SUMO izlenen kenar sırası (ilk 8): {[(round(t,2), r) for t, r in trace[vn][:8]]}")


if __name__ == "__main__":
    main()
