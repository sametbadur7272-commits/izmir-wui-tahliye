"""GOREV 56 (2. kisim) - H4, H5, H6:
- H4: Her mahallede 5 tehdit eden tutusma (karar_h1_3km_nokta_sonuclari.csv, tabakali) x 3 t0 (H1 esik etrafi)
      x k=3.0, LTBJ_P95, K0, 10 tohum (42..51) = 600 SUMO kosusu (6 paralel isci).
      Cikti: outputs/tables/karar_h4_sumo_fark_tohumlar.csv, outputs/tables/karar_h4_sumo_fark_ozet.csv
- H5: H4 kosularindan kenar bazli maks kuyruk (arac), kuyrukta gecen arac-dk, ilk 10'da yer alma sayisi.
      Mahalle basina en sik gorulen ilk 10 kenar -> outputs/tables/karar_darbogaz_kenarlar.csv
      + outputs/figures/karar_darbogaz_harita.png + sumo_darbogaz_top15_kenar.csv ortusme orani.
- H6: outputs/tables/karar_ozet_mahalle.csv (H1 esikleri, %90 GA, t0 - 10 / t0 - 15, Siam ve ark. notu, SUMO farki).
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import math
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import geopandas as gpd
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

K_VAL = 3.0
MAHS = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]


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


def worker_h4(task: dict) -> dict:
    mah = task["mahalle"]
    ign_id = task["ign_id"]
    t0_min = float(task["t0_min"])
    t0_s = t0_min * 60.0
    seed = int(task["seed"])
    port = int(task["port"])
    net_xml = Path(task["net_xml"])
    tag = f"h4_{mah[:2]}_{ign_id}_t{int(t0_min)}_s{seed}"
    rou_xml = SUMO_DIR / f"{tag}.rou.xml"

    mah_rows = task["mah_rows"]
    pops = np.array([r[1] for r in mah_rows], dtype=float)
    tot_pop = float(np.sum(pops))
    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, 2.5, rng)

    paths_t0 = task["paths_t0"]
    base_paths = task["base_paths"]
    uv_to_eid = task["uv_to_eid"]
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

    # H5 kenar kuyruk takibi (sadece aktif arac olan kenarlar)
    edge_max_q: dict[str, int] = {}
    edge_q_vmin: dict[str, float] = {}

    if vid > 0:
        traci.start([
            str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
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
                if act:
                    # Kuyrukta (hiz < 0.2 m/s) bekleyen araclari kenar bazinda say
                    q_now: dict[str, int] = {}
                    for v_id in act:
                        if traci.vehicle.getSpeed(v_id) < 0.2:
                            r_id = traci.vehicle.getRoadID(v_id)
                            if r_id and not r_id.startswith(":"):
                                q_now[r_id] = q_now.get(r_id, 0) + 1
                    for r_id, qc in q_now.items():
                        if qc > edge_max_q.get(r_id, 0):
                            edge_max_q[r_id] = qc
                        edge_q_vmin[r_id] = edge_q_vmin.get(r_id, 0.0) + qc * (5.0 / 60.0)
                    if (tn - t0_s) > 3600.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                        stuck.update(act)
                        break
                elif traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

    rou_xml.unlink(missing_ok=True)
    b_set = caught | stuck
    n_dropped = max(0, vid - arrived - len(b_set))
    A_tot = n_A_init + n_dropped
    B_tot = len(b_set)
    C_sinif = arrived + n_C_zero
    tot_arac = A_tot + B_tot + C_sinif
    pop_B = sum(veh_pop[v] for v in b_set)
    pop_drop = n_dropped * 2.5
    ab_nufus_pct = 100.0 * (pop_A_init + pop_drop + pop_B) / tot_pop if tot_pop else 0.0
    b_nufus_pct = 100.0 * pop_B / tot_pop if tot_pop else 0.0

    # En kotu 10 kenar (kuyruk arac-dk siralamasi)
    top10 = sorted(edge_q_vmin.items(), key=lambda x: x[1], reverse=True)[:10]
    top10_pack = [(eid, int(edge_max_q.get(eid, 0)), float(qvm)) for eid, qvm in top10]

    return {
        "mahalle": mah, "ign_id": ign_id, "t0_tag": task["t0_tag"], "t0_min": int(t0_min), "seed": seed,
        "A_init": n_A_init, "n_dropped": n_dropped, "A_toplam": A_tot, "B": B_tot,
        "C_sinif": C_sinif, "cikan_arac": arrived, "toplam_arac": tot_arac,
        "AB_nufus_pct": ab_nufus_pct, "B_nufus_pct": b_nufus_pct,
        "ff48_ab_nufus_pct": float(task["ff48_ab_nufus_pct"]),
        "fark_sumo_eksi_48_pp": ab_nufus_pct - float(task["ff48_ab_nufus_pct"]),
        "top10_edges": top10_pack,
    }


def main() -> None:
    t_start = time.perf_counter()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] H4/H5/H6 hazirlaniyor...", flush=True)
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    h1_df = pd.read_csv(TAB_DIR / "karar_h1_kosullu_esik.csv")
    pts_thr = pd.read_csv(TAB_DIR / "karar_h1_3km_nokta_sonuclari.csv")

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
        uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "base_paths": base_paths,
            "hdf": hdf, "uv_to_eid": uv_to_eid, "uv_to_eids": uv_to_eids, "eid_to_uv": eid_to_uv,
            "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    # H1 esikleri etrafinda 3 t0 (k=3.0, LTBJ_P95)
    t0_map = {
        "Yakaköy": [("esik_alti", 20.0), ("esik", 25.0), ("esik_ustu", 30.0)],
        "Zafer": [("esik_alti_80", 80.0), ("esik_alti_85", 85.0), ("esik_90", 90.0)],
        "Kaynaklar": [("esik_alti", 15.0), ("esik", 20.0), ("esik_ustu", 25.0)],
        "Yıldızlar": [("esik_alti_15", 15.0), ("esik_ustu_20", 20.0), ("esik_ustu_25", 25.0)],
    }

    tasks = []
    for mah in MAHS:
        sub_t = pts_thr[pts_thr["mahalle"] == mah].sort_values("ab_t90_pct").reset_index(drop=True)
        # 5 tabakali nokta sec (yuzdelik 0.1, 0.3, 0.5, 0.7, 0.9)
        q_idx = sorted(set(int(round(q * (len(sub_t) - 1))) for q in [0.1, 0.3, 0.5, 0.7, 0.9]))
        picked = sub_t.iloc[q_idx]

        area = str(mat_f[mat_f["mahalle"] == mah]["area"].iloc[0])
        ac = area_cache[area]
        ctx = ac["ctx"]
        rs, cs = ctx["shape"]
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]
        egress_dusuk = [x for x in ctx["egress_pix"]["dusuk"] if x[6]]

        rcfg = mat_f[
            (mat_f["mahalle"] == mah) & (mat_f["period"] == "Gunduz")
            & (mat_f["wind_source"] == "LTBJ_P95") & (mat_f["fuel_set"] == "dusuk")
            & (mat_f["moisture_level"] == "tipik")
        ].iloc[0].to_dict()
        rcfg["forest_waf"] = 1.00
        csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)

        for pr in picked.itertuples(index=False):
            ign = int(pr.row) * cs + int(pr.col)
            tk3 = dijkstra(csgraph=csr_g, directed=True, indices=[ign], min_only=True).reshape((rs, cs)) / K_VAL
            vm = {}
            for u, v, _, _, _, _, _, bufs in egress_dusuk:
                rr_e, cc_e = bufs[30.0]
                if len(rr_e) == 0:
                    continue
                vmin = float(np.min(tk3[rr_e, cc_e]))
                if math.isfinite(vmin) and vmin <= 720.0:
                    ui, vi = int(u), int(v)
                    vm[(ui, vi)] = min(vm.get((ui, vi), 1e18), vmin)

            vbi = dict(vm)
            for (u, v), vt in list(vm.items()):
                if ac["D"].has_edge(v, u):
                    vbi[(v, u)] = min(vbi.get((v, u), 1e18), vt)
            e2c = {}
            for (u, v), vt in vm.items():
                for a, b in [(u, v), (v, u)]:
                    for eid in ac["uv_to_eids"].get((a, b), []):
                        e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

            for t0_tag, t0_v in t0_map[mah]:
                p48_v, _ = m44.eval_48_run(ac["D"], ac["D_rev"], ac["sinks"], mah_df, vm, t0_v)
                cl_t0 = {uv for uv, vt in vbi.items() if vt <= t0_v and ac["D"].has_edge(uv[0], uv[1])}
                Dr = ac["D_rev"].copy()
                for u, v in cl_t0:
                    if Dr.has_edge(v, u):
                        Dr.remove_edge(v, u)
                _, paths_t0 = nx.multi_source_dijkstra(Dr, ac["sinks"], weight="travel_time_s")

                for seed in range(42, 52):
                    tasks.append({
                        "mahalle": mah, "ign_id": str(pr.ign_id), "t0_tag": t0_tag, "t0_min": t0_v,
                        "seed": seed, "port": 36000 + (len(tasks) % 1000),
                        "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows, "paths_t0": paths_t0,
                        "base_paths": ac["base_paths"], "uv_to_eid": ac["uv_to_eid"],
                        "eid_to_close_s": e2c, "ff48_ab_nufus_pct": p48_v,
                    })

    print(f"[{datetime.now().strftime('%H:%M:%S')}] H4: {len(tasks)} SUMO kosusu (6 isci)...", flush=True)
    res_all = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(worker_h4, tasks):
            res_all.append(res)

    # H4 tablolari
    seed_rows = [{k: v for k, v in r.items() if k != "top10_edges"} for r in res_all]
    df_seeds = pd.DataFrame(seed_rows)
    df_seeds.to_csv(TAB_DIR / "karar_h4_sumo_fark_tohumlar.csv", index=False)

    oz_rows = []
    for mah in MAHS:
        sub = df_seeds[df_seeds["mahalle"] == mah]
        d = sub["fark_sumo_eksi_48_pp"]
        imax = sub["fark_sumo_eksi_48_pp"].idxmax()
        rmax = sub.loc[imax]
        oz_rows.append({
            "mahalle": mah, "n_kosu": len(sub),
            "fark_medyan_pp": float(d.median()),
            "fark_p90_pp": float(np.percentile(d, 90)),
            "fark_maks_pp": float(d.max()),
            "maks_fark_ign": str(rmax["ign_id"]),
            "maks_fark_t0": int(rmax["t0_min"]),
            "maks_fark_B_nufus_pct": float(rmax["B_nufus_pct"]),
            "maks_fark_AB_nufus_pct": float(rmax["AB_nufus_pct"]),
        })
    df_h4_oz = pd.DataFrame(oz_rows)
    df_h4_oz.to_csv(TAB_DIR / "karar_h4_sumo_fark_ozet.csv", index=False)
    print("\n=== H4 SUMO - 4.8 FARK OZETI ===")
    print(df_h4_oz.round(2).to_string(index=False))

    # H5 darbogaz kenarlar
    no_fire_top15 = set(pd.read_csv(TAB_DIR / "sumo_darbogaz_top15_kenar.csv")["eid"].astype(str))
    bn_rows = []
    for mah in MAHS:
        sub_r = [r for r in res_all if r["mahalle"] == mah]
        edge_freq: dict[str, int] = {}
        edge_maxq: dict[str, list[int]] = {}
        edge_qvm: dict[str, list[float]] = {}
        for r in sub_r:
            for eid, mq, qvm in r["top10_edges"]:
                edge_freq[eid] = edge_freq.get(eid, 0) + 1
                edge_maxq.setdefault(eid, []).append(mq)
                edge_qvm.setdefault(eid, []).append(qvm)
        top_e = sorted(edge_freq.items(), key=lambda x: (x[1], float(np.median(edge_qvm[x[0]]))), reverse=True)[:10]
        for rank, (eid, cnt) in enumerate(top_e, start=1):
            bn_rows.append({
                "mahalle": mah, "sira": rank, "eid": eid,
                "ilk10_kosu_sayisi": cnt, "toplam_kosu": len(sub_r),
                "maks_kuyruk_arac_medyan": float(np.median(edge_maxq[eid])),
                "maks_kuyruk_arac_maks": int(np.max(edge_maxq[eid])),
                "kuyruk_arac_dk_medyan": float(np.median(edge_qvm[eid])),
                "kaynaklar_nofire_top15_icinde": eid in no_fire_top15,
            })
    df_bn = pd.DataFrame(bn_rows)
    df_bn.to_csv(TAB_DIR / "karar_darbogaz_kenarlar.csv", index=False)

    print("\n=== H5 DARBOGAZ ORTUSME (sumo_darbogaz_top15_kenar.csv ile) ===")
    for mah in MAHS:
        sub_b = df_bn[df_bn["mahalle"] == mah]
        ov = int(sub_b["kaynaklar_nofire_top15_icinde"].sum())
        print(f"  {mah}: {ov}/{len(sub_b)} ({100*ov/len(sub_b):.0f}%)")

    # H5 haritasi (4 mahalle panel)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=200)
    for ax, mah in zip(axes.ravel(), MAHS):
        area = "bornova_yakakoy" if mah == "Yakaköy" else "buca"
        edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area}.gpkg", layer="edges").to_crs(5253)
        ac = area_cache[area]
        edges_gdf.plot(ax=ax, color="#bdbdbd", lw=0.5, alpha=0.7)
        sub_b = df_bn[df_bn["mahalle"] == mah]
        hit_geoms = []
        for _, br in sub_b.iterrows():
            eid = str(br["eid"])
            if eid in ac["eid_to_uv"]:
                u, v = ac["eid_to_uv"][eid]
                eg = edges_gdf[((edges_gdf["u"] == u) & (edges_gdf["v"] == v)) | ((edges_gdf["u"] == v) & (edges_gdf["v"] == u))]
                if len(eg):
                    eg.plot(ax=ax, color="#d7191c", lw=2.6, zorder=4)
                    hit_geoms.append(eg.geometry.union_all())
        if hit_geoms:
            u_g = gpd.GeoSeries(hit_geoms).union_all()
            minx, miny, maxx, maxy = u_g.bounds
            pad = 1200.0
            ax.set_xlim(minx - pad, maxx + pad)
            ax.set_ylim(miny - pad, maxy + pad)
        ax.set_title(f"{mah} — En Sık İlk 10 Darboğaz Kenar (H4, k=3.0)", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Doğu (m, EPSG:5253)", fontsize=8)
        ax.set_ylabel("Kuzey (m, EPSG:5253)", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "karar_darbogaz_harita.png", dpi=200)
    plt.close(fig)

    # H6 karar ozet tablosu
    h4_map = df_h4_oz.set_index("mahalle")["fark_medyan_pp"].to_dict()
    h4_p90_map = df_h4_oz.set_index("mahalle")["fark_p90_pp"].to_dict()
    h6_rows = []
    for _, r in h1_df.iterrows():
        t_num = r["esik_ab_5pct_num"]
        ci_str = f"[{r['ci90_lo']:.0f}–{r['ci90_hi']:.0f}]" if pd.notna(r["ci90_lo"]) else "—"
        if pd.notna(t_num) and t_num > 0:
            ug_10 = f"{int(t_num - 10)}" if (t_num - 10) >= 0 else "<0"
            ug_15 = f"{int(t_num - 15)}" if (t_num - 15) >= 0 else "<0"
        else:
            ug_10 = ug_15 = "<15"
        h6_rows.append({
            "mahalle": r["mahalle"], "k": r["k"], "ruzgar": r["ruzgar"],
            "n_tehdit": r["n_tehdit"],
            "kosullu_esik_t0_5pct": r["esik_ab_5pct"],
            "ci90_ga_dk": ci_str,
            "uyari_gecikmesi_ust_sinir_h10_dk": ug_10,
            "uyari_gecikmesi_ust_sinir_h15_dk": ug_15,
            "hazirlik_kaynagi": "Siam ve ark. (ort. 8.3 dk, %83 <= 15 dk)",
            "algilama_gecikmesi_kaynagi": "kaynak yok",
            "t45_kosullu_p90_ab_pct": round(float(r["t45_kosullu_p90"]), 2) if pd.notna(r["t45_kosullu_p90"]) else np.nan,
            "sumo_eksi_48_medyan_pp_k3_ltbj": round(float(h4_map.get(r["mahalle"], np.nan)), 2) if (r["k"] == 3.0 and r["ruzgar"] == "LTBJ_P95") else np.nan,
            "sumo_eksi_48_p90_pp_k3_ltbj": round(float(h4_p90_map.get(r["mahalle"], np.nan)), 2) if (r["k"] == 3.0 and r["ruzgar"] == "LTBJ_P95") else np.nan,
        })
    pd.DataFrame(h6_rows).to_csv(TAB_DIR / "karar_ozet_mahalle.csv", index=False)
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] H4/H5/H6 TAMAMLANDI ({time.perf_counter()-t_start:.1f}s)!")


if __name__ == "__main__":
    main()
