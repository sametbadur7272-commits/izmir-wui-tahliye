"""GOREV 55 (4. kisim) - F5:
Tahliye sonuclarinin k duyarliligi (t0 = 45 dk, K0 en yakin cikis, waf = 1.00, ppv = 2.5, 10 tohum 42..51):
- k in {1.5, 3.0, 4.5} icin 4.8 modelinde 384 kosu skorlanir -> mahalle basina maks/P90/medyan temsilci secilir.
- Her k icin 12 temsilci x 10 tohum = 120 SUMO kosusu (toplam 360 kosu, 6 isci).
- Cikti: outputs/tables/sumo_k_duyarlilik_tek_tanim.csv (ve tohumlar + ozet sekil)
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import math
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

_spec44 = importlib.util.spec_from_file_location("m44", ROOT / "scripts" / "44_sumo_olcekleme_s5e.py")
m44 = importlib.util.module_from_spec(_spec44)
assert _spec44.loader is not None
_spec44.loader.exec_module(m44)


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


def worker_f5(task: dict) -> dict:
    k_val = float(task["k"])
    mah = task["mahalle"]
    rep_tip = task["temsilci_tip"]
    rid = task["run_id"]
    t0_min = float(task["t0_min"])
    t0_s = t0_min * 60.0
    seed = int(task["seed"])
    port = int(task["port"])
    net_xml = Path(task["net_xml"])
    tag = f"f5_k{int(round(k_val*10))}_{rid}_s{seed}"
    rou_xml = SUMO_DIR / f"{tag}.rou.xml"
    trip_xml = SUMO_DIR / f"{tag}_trip.xml"

    mah_rows = task["mah_rows"]
    pops = np.array([r[1] for r in mah_rows], dtype=float)
    tot_pop = float(np.sum(pops))
    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, 2.5, rng)

    paths_t0 = task["paths_t0"]
    base_paths = task["base_paths"]
    uv_to_eid = task["uv_to_eid"]
    eid_to_uv = task["eid_to_uv"]
    eid_to_close_s = task["eid_to_close_s"]

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

    n_A_init = 0
    pop_A_init = 0.0
    n_C_zero = 0
    veh_pop = {}
    vid = 0

    for (sn, pop_b), nv in zip(mah_rows, alloc):
        pb0 = base_paths.get(sn)
        p0 = paths_t0.get(sn)
        ec = None
        if p0 is not None and len(p0) > 1:
            ec = uv_to_eid.get((p0[-1], p0[-2]))
        elif pb0 is not None and len(pb0) > 1:
            ec = uv_to_eid.get((pb0[-1], pb0[-2]))
        is_A = (p0 is None) or (ec is not None and eid_to_close_s.get(ec, 1e18) <= t0_s)

        if nv <= 0:
            if is_A:
                pop_A_init += pop_b
            continue
        if is_A:
            n_A_init += int(nv)
            pop_A_init += pop_b
            continue
        if len(p0) <= 1:
            n_C_zero += int(nv)
            continue
        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in uv_to_eid]
        if not eids:
            n_C_zero += int(nv)
            continue
        pv = pop_b / float(nv)
        for _ in range(int(nv)):
            vid += 1
            vn = f"v_{vid}"
            veh_pop[vn] = pv
            veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    cs = sorted([(tc, eid) for eid, tc in eid_to_close_s.items()], key=lambda x: x[0])
    cp = 0
    cl = set()
    caught = set()
    stuck = set()
    arrived = 0

    if vid > 0:
        traci.start([
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
            "--tripinfo-output", str(trip_xml),
            "--begin", str(int(t0_s)), "--step-length", "5.0",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--seed", str(seed), "--ignore-route-errors", "true",
            "--time-to-teleport", "-1", "--no-warnings", "true", "--no-step-log", "true",
        ], port=port)
        while cp < len(cs) and cs[cp][0] <= t0_s:
            traci.edge.setDisallowed(cs[cp][1], ["passenger"])
            cl.add(cs[cp][1])
            cp += 1
        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                tc = traci.simulation.getTime()
                if tc > t0_s + 14400.0:
                    stuck.update(traci.vehicle.getIDList())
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
                arrived += len(traci.simulation.getArrivedIDList())
                act = traci.vehicle.getIDList()
                if act and (tn - t0_s) > 3600.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                    stuck.update(act)
                    break
                if not act and traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

    # Tripinfo'dan tamamlanma suresi ve en yogun cikis dugumu payi
    max_arr_min = 0.0
    sink_counts: dict[int, int] = {}
    if trip_xml.exists():
        try:
            ttree = ET.parse(trip_xml)
            for ti in ttree.getroot().findall("tripinfo"):
                arr_s = float(ti.attrib.get("arrival", "-1"))
                if arr_s >= 0:
                    max_arr_min = max(max_arr_min, (arr_s - t0_s) / 60.0)
                    alane = ti.attrib.get("arrivalLane", "")
                    eid = alane.rsplit("_", 1)[0] if "_" in alane else ""
                    if eid in eid_to_uv:
                        sn_exit = eid_to_uv[eid][1]
                        sink_counts[sn_exit] = sink_counts.get(sn_exit, 0) + 1
        except Exception:
            pass

    rou_xml.unlink(missing_ok=True)
    trip_xml.unlink(missing_ok=True)

    b_set = caught | stuck
    n_dropped = max(0, vid - arrived - len(b_set))
    A_tot = n_A_init + n_dropped
    B_tot = len(b_set)
    C_sinif = arrived + n_C_zero
    tot_arac = A_tot + B_tot + C_sinif
    pop_B = sum(veh_pop[v] for v in b_set)
    pop_drop = n_dropped * 2.5

    tot_sink_arr = sum(sink_counts.values())
    top_sink_pct = (100.0 * max(sink_counts.values()) / tot_sink_arr) if tot_sink_arr > 0 else 0.0

    return {
        "k": k_val,
        "mahalle": mah,
        "temsilci_tip": rep_tip,
        "run_id": rid,
        "t0_min": int(t0_min),
        "seed": seed,
        "A_init": n_A_init,
        "n_dropped": n_dropped,
        "A_toplam": A_tot,
        "B": B_tot,
        "C_sinif": C_sinif,
        "cikan_arac": arrived,
        "toplam_arac": tot_arac,
        "AB_arac_pct": 100.0 * (A_tot + B_tot) / tot_arac if tot_arac else 0.0,
        "AB_nufus_pct": 100.0 * (pop_A_init + pop_drop + pop_B) / tot_pop if tot_pop else 0.0,
        "tamamlanma_dk": max_arr_min,
        "en_yogun_cikis_payi_pct": top_sink_pct,
    }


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
        uv_to_eids = {}
        eid_to_uv = {}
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

    # 384 kosu icin k=1 varis haritalarini bir kez hesapla (waf=1.00)
    print("F5 Adim 1: 384 MTT kosusu (waf=1.00, k=1 taban) hesaplaniyor...", flush=True)
    csr_cache = {}
    base_vmap_by_rid: dict[str, dict[tuple[int, int], float]] = {}
    for row in mat_f.itertuples(index=False):
        area = str(row.area)
        ac = area_cache[area]
        ck = (area, row.mahalle, row.period, row.wind_source, row.fuel_set, row.moisture_level)
        if ck not in csr_cache:
            rcfg = row._asdict()
            rcfg["forest_waf"] = 1.00
            csr_cache[ck], _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rcfg)
        rs, cs = ac["ctx"]["shape"]
        ir = ign_f.loc[row.point_id]
        t_k1 = dijkstra(csgraph=csr_cache[ck], directed=True, indices=[int(ir["row"]) * cs + int(ir["col"])], min_only=True).reshape((rs, cs))
        vmap_1: dict[tuple[int, int], float] = {}
        for u, v, _, _, _, _, ig, bufs in ac["ctx"]["egress_pix"][row.fuel_set]:
            if not ig:
                continue
            v30, _ = m22._min_arrival_horizon(t_k1, bufs[30.0], 720.0 * 4.5)
            if math.isfinite(v30):
                ui, vi = int(u), int(v)
                vmap_1[(ui, vi)] = min(vmap_1.get((ui, vi), 1e18), v30)
        base_vmap_by_rid[str(row.run_id)] = vmap_1
    print(f"  384 taban tamamlandi ({time.perf_counter()-t_start:.1f}s).", flush=True)

    tasks = []
    rep_rows = []
    ks = [1.5, 3.0, 4.5]
    for k_val in ks:
        print(f"F5 Adim 2 (k={k_val}): 4.8 skorlama ve temsilci secimi...", flush=True)
        for mah in ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]:
            sub = mat_f[mat_f["mahalle"] == mah].copy()
            area = str(sub["area"].iloc[0])
            ac = area_cache[area]
            mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
            mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]

            scored = []
            vmap_k_by_rid = {}
            for row in sub.itertuples(index=False):
                rid = str(row.run_id)
                vmap_k = {uv: vt / k_val for uv, vt in base_vmap_by_rid[rid].items() if (vt / k_val) <= 720.0}
                p45, _ = m44.eval_48_run(ac["D"], ac["D_rev"], ac["sinks"], mah_df, vmap_k, 45.0)
                vmap_k_by_rid[rid] = vmap_k
                scored.append((p45, rid, str(row.point_id)))

            vals = np.array([s[0] for s in scored])
            idx_max = int(np.argmax(vals))
            idx_p90 = int(np.argmin(np.abs(vals - float(np.percentile(vals, 90)))))
            idx_med = int(np.argmin(np.abs(vals - float(np.median(vals)))))
            picks = [("maks", scored[idx_max]), ("P90", scored[idx_p90]), ("medyan", scored[idx_med])]

            for rep_tip, (p45_val, rid, pid) in picks:
                rep_rows.append({"k": k_val, "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid, "point_id": pid, "ff48_t45_pct": round(p45_val, 2)})
                vmap_k = vmap_k_by_rid[rid]
                vmap_bi = dict(vmap_k)
                for (u, v), vt in list(vmap_k.items()):
                    if ac["D"].has_edge(v, u):
                        vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)
                cl_t0 = {uv for uv, vt in vmap_bi.items() if vt <= 45.0 and ac["D"].has_edge(uv[0], uv[1])}
                Dr = ac["D_rev"].copy()
                for u, v in cl_t0:
                    if Dr.has_edge(v, u):
                        Dr.remove_edge(v, u)
                _, paths_t0 = nx.multi_source_dijkstra(Dr, ac["sinks"], weight="travel_time_s")

                e2c = {}
                for (u, v), vt in vmap_k.items():
                    for a, b in [(u, v), (v, u)]:
                        for eid in ac["uv_to_eids"].get((a, b), []):
                            e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

                for seed in range(42, 52):
                    tasks.append({
                        "k": k_val, "mahalle": mah, "temsilci_tip": rep_tip, "run_id": rid,
                        "t0_min": 45.0, "seed": seed, "port": 34000 + (len(tasks) % 1000),
                        "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "paths_t0": paths_t0,
                        "base_paths": ac["base_paths"], "uv_to_eid": ac["uv_to_eid"],
                        "eid_to_uv": ac["eid_to_uv"], "eid_to_close_s": e2c,
                    })

    pd.DataFrame(rep_rows).to_csv(TAB_DIR / "sumo_k_duyarlilik_temsilciler.csv", index=False)
    print("Temsilciler secildi:\n", pd.DataFrame(rep_rows).to_string(index=False), flush=True)

    print(f"F5 Adim 3: {len(tasks)} SUMO kosusu (6 isci)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        res_all = list(ex.map(worker_f5, tasks))

    df_seeds = pd.DataFrame(res_all)
    df_seeds.to_csv(TAB_DIR / "sumo_k_duyarlilik_tohumlar.csv", index=False)
    df_med = df_seeds.groupby(["k", "mahalle", "temsilci_tip", "run_id"], sort=False).median().reset_index()
    df_med.to_csv(TAB_DIR / "sumo_k_duyarlilik_tek_tanim.csv", index=False)

    # Tutarlilik kontrolu: k=1.5 vs sumo_tek_tanim_tablosu.csv
    old = pd.read_csv(TAB_DIR / "sumo_tek_tanim_tablosu.csv")
    new15 = df_med[df_med["k"] == 1.5].reset_index(drop=True)
    chk_cols = ["A_init", "n_dropped", "A_toplam", "B", "C_sinif", "cikan_arac", "toplam_arac", "AB_nufus_pct"]
    max_diff = float(np.max(np.abs(new15[chk_cols].to_numpy() - old[chk_cols].to_numpy())))
    print(f"\n=== F5 K=1.5 TUTARLILIK KONTROLU: maks fark = {max_diff:.6f} ===")
    print(df_med[["k", "mahalle", "temsilci_tip", "run_id", "A_toplam", "B", "cikan_arac", "toplam_arac", "AB_nufus_pct", "tamamlanma_dk", "en_yogun_cikis_payi_pct"]].round(2).to_string(index=False))

    # Sekil: mahalle x k AB nufus %
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=200)
    mahs = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
    x = np.arange(len(mahs))
    width = 0.25
    colors = ["#2b83ba", "#fdae61", "#d7191c"]
    for idx_k, kv in enumerate(ks):
        sub_k = df_med[df_med["k"] == kv]
        meds = [sub_k[(sub_k["mahalle"] == m) & (sub_k["temsilci_tip"] == "medyan")]["AB_nufus_pct"].iloc[0] for m in mahs]
        p90s = [sub_k[(sub_k["mahalle"] == m) & (sub_k["temsilci_tip"] == "P90")]["AB_nufus_pct"].iloc[0] for m in mahs]
        maxs = [sub_k[(sub_k["mahalle"] == m) & (sub_k["temsilci_tip"] == "maks")]["AB_nufus_pct"].iloc[0] for m in mahs]
        pos = x + (idx_k - 1) * width
        bars = ax.bar(pos, maxs, width=width * 0.9, color=colors[idx_k], alpha=0.85, label=f"k = {kv} (maks temsilci)")
        ax.scatter(pos, p90s, color="black", marker="D", s=30, zorder=5, label="P90 temsilci" if idx_k == 0 else None)
        ax.scatter(pos, meds, color="white", edgecolor="black", marker="o", s=32, zorder=6, label="Medyan temsilci" if idx_k == 0 else None)
        for xi, mv in zip(pos, maxs):
            ax.text(xi, mv + 1.2, f"{mv:.1f}%", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x, mahs, fontsize=10)
    ax.set_ylabel("Çıkamayan / Mahsur Nüfus (AB %)", fontsize=10)
    ax.set_title("F5: Tahliye Sonuçlarının Yangın Hızı Çarpanına (k) Duyarlılığı (t0=45 dk, K0, 10 tohum medyanı)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sumo_k_duyarlilik_ab_nufus.png", dpi=200)
    plt.close(fig)
    print(f"F5 tamamlandi ({time.perf_counter()-t_start:.1f}s).")


if __name__ == "__main__":
    main()
