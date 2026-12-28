"""GOREV 58 (2. kisim) - L2:
F086 (Yakakoy), F132 (Zafer), F360 (Kaynaklar), F232 (Yildizlar);
k=1.5, seed=48, t0 in {15, 45} -> 8 kosu, step-length=1.0, FCD her 2 sn.
Ortak kurallar: --collision.action warn, uyarilar acik, statistic/collision/tripinfo.
Cikti: outputs/sim_paketi.zip (<=25 MB)
"""

from __future__ import annotations

import importlib.util
import math
import shutil
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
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
PKG_DIR = ROOT / "outputs" / "sim_paketi_tmp"
ZIP_PATH = ROOT / "outputs" / "sim_paketi.zip"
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
    t0_w = time.perf_counter()
    if PKG_DIR.exists():
        shutil.rmtree(PKG_DIR)
    PKG_DIR.mkdir(parents=True, exist_ok=True)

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
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "base_paths": base_paths,
            "hdf": hdf, "uv_to_eid": {k: v[0] for k, v in uv_to_eids.items()},
            "uv_to_eids": uv_to_eids, "eid_to_uv": eid_to_uv,
            "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    reps = [("Yakaköy", "F086"), ("Zafer", "F132"), ("Kaynaklar", "F360"), ("Yıldızlar", "F232")]
    summary_rows = []
    port = 40100

    for mah, rid in reps:
        rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
        area = str(rdict["area"])
        ac = area_cache[area]
        rdict["forest_waf"] = 1.00
        csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rdict)
        rs, cs = ac["ctx"]["shape"]
        ir = ign_f.loc[rdict["point_id"]]
        t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[int(ir["row"]) * cs + int(ir["col"])], min_only=True).reshape((rs, cs)) / 1.5

        vmap_k = {}
        for u, v, _, _, _, _, ig, bufs in ac["ctx"]["egress_pix"][rdict["fuel_set"]]:
            if not ig:
                continue
            v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
            if math.isfinite(v30):
                vmap_k[(int(u), int(v))] = min(vmap_k.get((int(u), int(v)), 1e18), v30)
        vbi = dict(vmap_k)
        for (u, v), vt in list(vmap_k.items()):
            if ac["D"].has_edge(v, u):
                vbi[(v, u)] = min(vbi.get((v, u), 1e18), vt)
        e2c = {}
        for (u, v), vt in vmap_k.items():
            for a, b in [(u, v), (v, u)]:
                for eid in ac["uv_to_eids"].get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

        # Save closed edges CSV once per representative
        cl_df = pd.DataFrame([{"eid": e, "kapanis_dk": round(t / 60.0, 3)} for e, t in sorted(e2c.items(), key=lambda x: x[1])])
        cl_df.to_csv(PKG_DIR / f"kapanan_kenarlar_{rid}.csv", index=False)

        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]

        for t0_min in [15.0, 45.0]:
            t0_s = t0_min * 60.0
            seed = 48
            tag = f"{rid}_t{int(t0_min)}_s{seed}_s1"
            rou_xml = PKG_DIR / f"{tag}.rou.xml"
            stat_xml = PKG_DIR / f"{tag}_stat.xml"
            coll_xml = PKG_DIR / f"{tag}_coll.xml"
            trip_xml = PKG_DIR / f"{tag}_trip.xml"
            fcd_csv = PKG_DIR / f"fcd_{tag}.csv"

            cl_t0 = {uv for uv, vt in vbi.items() if vt <= t0_min and ac["D"].has_edge(uv[0], uv[1])}
            Dr = ac["D_rev"].copy()
            for u, v in cl_t0:
                if Dr.has_edge(v, u):
                    Dr.remove_edge(v, u)
            _, paths_t0 = nx.multi_source_dijkstra(Dr, ac["sinks"], weight="travel_time_s")

            pops = np.array([r[1] for r in mah_rows], dtype=float)
            rng = np.random.default_rng(seed)
            alloc = allocate_vehicles(pops, 2.5, rng)

            r_root = ET.Element("routes")
            ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
            n_A_init, n_C_zero, vid = 0, 0, 0
            for (sn, _), nv in zip(mah_rows, alloc):
                pb0 = ac["base_paths"].get(sn)
                p0 = paths_t0.get(sn)
                ec = ac["uv_to_eid"].get((p0[-1], p0[-2])) if (p0 and len(p0) > 1) else (ac["uv_to_eid"].get((pb0[-1], pb0[-2])) if (pb0 and len(pb0) > 1) else None)
                is_A = (p0 is None) or (ec is not None and e2c.get(ec, 1e18) <= t0_s)
                if nv <= 0:
                    continue
                if is_A:
                    n_A_init += int(nv)
                    continue
                if len(p0) <= 1:
                    n_C_zero += int(nv)
                    continue
                eids = [ac["uv_to_eid"][(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in ac["uv_to_eid"]]
                if not eids:
                    n_C_zero += int(nv)
                    continue
                for _ in range(int(nv)):
                    vid += 1
                    veh = ET.SubElement(r_root, "vehicle", id=f"v_{vid}", type="car", depart=f"{t0_s:.1f}", departLane="best")
                    ET.SubElement(veh, "route", edges=" ".join(eids))
            ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

            cs_sched = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
            cp, cl_set = 0, set()
            caught, stuck = set(), set()
            arrived = 0

            traci.start([
                str(SUMO_EXE), "-n", str(ac["net_xml"]), "-r", str(rou_xml),
                "--begin", str(int(t0_s)), "--step-length", "1.0",
                "--collision.action", "warn",
                "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
                "--seed", str(seed), "--ignore-route-errors", "true", "--time-to-teleport", "-1",
                "--statistic-output", str(stat_xml),
                "--collision-output", str(coll_xml),
                "--tripinfo-output", str(trip_xml),
                "--no-step-log", "true",
            ], port=port)
            port += 1

            while cp < len(cs_sched) and cs_sched[cp][0] <= t0_s:
                traci.edge.setDisallowed(cs_sched[cp][1], ["passenger"])
                cl_set.add(cs_sched[cp][1])
                cp += 1

            with open(fcd_csv, "w", encoding="utf-8") as ff:
                ff.write("t_dk,id,x,y,hiz_ms,kenar\n")
                try:
                    while traci.simulation.getMinExpectedNumber() > 0:
                        tc = traci.simulation.getTime()
                        if tc > t0_s + 14400.0:
                            stuck.update(traci.vehicle.getIDList())
                            break
                        while cp < len(cs_sched) and cs_sched[cp][0] <= tc:
                            eid = cs_sched[cp][1]
                            if eid not in cl_set:
                                for cv in traci.edge.getLastStepVehicleIDs(eid):
                                    if cv not in caught:
                                        caught.add(cv)
                                        traci.vehicle.remove(cv)
                                traci.edge.setDisallowed(eid, ["passenger"])
                                cl_set.add(eid)
                            cp += 1
                        traci.simulationStep()
                        tn = traci.simulation.getTime()
                        arrived += len(traci.simulation.getArrivedIDList())
                        act = traci.vehicle.getIDList()
                        if int(round(tn)) % 2 == 0 and act:
                            t_dk = tn / 60.0
                            for v_id in act:
                                x, y = traci.vehicle.getPosition(v_id)
                                spd = traci.vehicle.getSpeed(v_id)
                                r_id = traci.vehicle.getRoadID(v_id)
                                ff.write(f"{t_dk:.2f},{v_id},{x:.1f},{y:.1f},{spd:.1f},{r_id}\n")
                        if act and (tn - t0_s) > 3600.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                            stuck.update(act)
                            break
                        elif not act and traci.simulation.getMinExpectedNumber() == 0:
                            break
                finally:
                    traci.close()

            # Check stat & collision
            n_tele = n_coll = 0
            if stat_xml.exists():
                st = ET.parse(stat_xml).getroot()
                tl = st.find("teleports")
                if tl is not None:
                    n_tele = int(tl.attrib.get("total", "0"))
                sf = st.find("safety")
                if sf is not None:
                    n_coll = int(sf.attrib.get("collisions", "0"))

            # Tripinfo metrics (P50/P90 timeLoss, waitingTime, departDelay; P95 exit time)
            tloss, wtime, ddelay, arrs = [], [], [], []
            if trip_xml.exists():
                for ti in ET.parse(trip_xml).getroot().findall("tripinfo"):
                    tloss.append(float(ti.attrib.get("timeLoss", "0")) / 60.0)
                    wtime.append(float(ti.attrib.get("waitingTime", "0")) / 60.0)
                    ddelay.append(float(ti.attrib.get("departDelay", "0")) / 60.0)
                    arrs.append((float(ti.attrib.get("arrival", "0")) - t0_s) / 60.0)

            b_set = caught | stuck
            n_dropped = max(0, vid - arrived - len(b_set))
            gecerli = (n_coll == 0 and n_tele == 0)

            # Cleanup temp XMLs inside package dir (keep CSVs)
            for p_rm in [rou_xml, stat_xml, coll_xml, trip_xml]:
                p_rm.unlink(missing_ok=True)

            summary_rows.append({
                "mahalle": mah, "run_id": rid, "t0_dk": int(t0_min), "seed": seed,
                "durum": "gecerli" if gecerli else "gecersiz",
                "carpisma": n_coll, "isinlanma": n_tele,
                "A_init": n_A_init, "dusen": n_dropped, "B": len(b_set),
                "cikan": arrived, "C_zero": n_C_zero,
                "toplam": n_A_init + n_dropped + len(b_set) + arrived + n_C_zero,
                "timeLoss_p50_dk": round(float(np.median(tloss)), 2) if tloss else np.nan,
                "timeLoss_p90_dk": round(float(np.percentile(tloss, 90)), 2) if tloss else np.nan,
                "waitingTime_p50_dk": round(float(np.median(wtime)), 2) if wtime else np.nan,
                "waitingTime_p90_dk": round(float(np.percentile(wtime, 90)), 2) if wtime else np.nan,
                "departDelay_p50_dk": round(float(np.median(ddelay)), 2) if ddelay else np.nan,
                "departDelay_p90_dk": round(float(np.percentile(ddelay, 90)), 2) if ddelay else np.nan,
                "t95_cikis_dk": round(float(np.percentile(arrs, 95)), 2) if arrs else np.nan,
            })
            print(f"  DONE {tag}: coll={n_coll}, tele={n_tele}, A={n_A_init}, drop={n_dropped}, B={len(b_set)}, cikan={arrived}, t95={np.percentile(arrs,95) if arrs else 0:.2f} dk", flush=True)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(PKG_DIR / "sinif_sayilari_ve_ozet_s1.csv", index=False)
    df_sum.to_csv(TAB_DIR / "g58_l2_ozet_s1.csv", index=False)

    okubeni = """# GÖREV 58 L2 — Simülasyon Paketi (`step-length = 1.0`, `_s1`)

- 4 temsilci: `F086` (Yakaköy), `F132` (Zafer), `F360` (Kaynaklar), `F232` (Yıldızlar)
- Parametreler: `k = 1.5`, `waf = 1.00`, `tohum = 48`, `t0 = 15` ve `45 dk`, `step-length = 1.0 s`, `--collision.action warn`, `--device.rerouting.period 15`.
- `fcd_*_s1.csv`: 2 saniyede bir araç konumları (`t_dk`, `id`, `x`, `y` [EPSG:5253], `hiz_ms`, `kenar`).
- `kapanan_kenarlar_*.csv`: Kapanan kenar kimlikleri ve kapanış dakikaları (`kapanis_dk`).
- `sinif_sayilari_ve_ozet_s1.csv`: Araç sınıf sayıları (`dusen` ayrı sınıf olarak korunmuştur), `tripinfo` gecikme yüzdelikleri (`timeLoss`, `waitingTime`, `departDelay`) ve `%95` çıkış süresi (`t95_cikis_dk`).
"""
    (PKG_DIR / "OKUBENI.md").write_text(okubeni, encoding="utf-8")

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(PKG_DIR.iterdir()):
            zf.write(fp, arcname=fp.name)
    shutil.rmtree(PKG_DIR)
    print(f"\n=== L2 HAZIR: {ZIP_PATH} ({ZIP_PATH.stat().st_size/(1024*1024):.2f} MB, sure={time.perf_counter()-t0_w:.1f}s) ===")


if __name__ == "__main__":
    main()
