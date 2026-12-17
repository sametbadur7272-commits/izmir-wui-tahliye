"""GÖREV 54 — İŞ A (Temizlik):
A1. Zafer F132 (t0=45, seed=48): 53 (fig1) vs 51 (animasyon) B=2/arrived=582 vs B=3/arrived=581 farkını bul ve doğrula
A2. C(sınıf) - çıkan farkı (n_C_zero): 4 maks temsilcide (seed=48) araç/hane bazlı liste ve hipotez testi
A3. A_init + düşen + B + çıkan + n_C_zero = toplam araç mutabakatı ve fig1 yeniden çizimi
"""

from __future__ import annotations

import importlib.util
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import traci
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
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


def run_sumo_trace(net_xml: Path, rou_xml: Path, e2c: dict[str, float], port: int, early_break_3600: bool) -> tuple[dict, dict, int]:
    t0_s = 2700.0
    cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
    cp, cl = 0, set()
    caught: dict[str, tuple[float, str]] = {}
    arrived: dict[str, float] = {}
    early_stuck: dict[str, tuple[float, str]] = {}

    traci.start([
        str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
        "--begin", "2700", "--step-length", "5.0",
        "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
        "--seed", "48", "--ignore-route-errors", "true", "--time-to-teleport", "-1",
        "--no-warnings", "true", "--no-step-log", "true",
    ], port=port)
    while cp < len(cs) and cs[cp][0] <= t0_s:
        traci.edge.setDisallowed(cs[cp][1], ["passenger"])
        cl.add(cs[cp][1])
        cp += 1
    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            tc = traci.simulation.getTime()
            if tc > t0_s + 14400.0:
                for v in traci.vehicle.getIDList():
                    early_stuck[v] = (tc / 60.0, traci.vehicle.getRoadID(v))
                break
            while cp < len(cs) and cs[cp][0] <= tc:
                eid = cs[cp][1]
                if eid not in cl:
                    for cv in traci.edge.getLastStepVehicleIDs(eid):
                        if cv not in caught:
                            caught[cv] = (tc / 60.0, eid)
                            traci.vehicle.remove(cv)
                    traci.edge.setDisallowed(eid, ["passenger"])
                    cl.add(eid)
                cp += 1
            traci.simulationStep()
            tn = traci.simulation.getTime()
            for av in traci.simulation.getArrivedIDList():
                arrived[av] = tn / 60.0
            act = traci.vehicle.getIDList()
            if early_break_3600 and act and (tn - t0_s) > 3600.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                for v in act:
                    early_stuck[v] = (tn / 60.0, traci.vehicle.getRoadID(v))
                break
            if not act and traci.simulation.getMinExpectedNumber() == 0:
                break
    finally:
        traci.close()
    return caught, arrived, early_stuck


def main() -> None:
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
        edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area}.gpkg", layer="edges").to_crs(5253)
        nodes_gdf = gpd.read_file(PROC_DIR / f"roads_{area}.gpkg", layer="nodes").to_crs(5253)
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eids, eid_to_uv = {}, {}
        for el in edg_tree.getroot().findall("edge"):
            u, v = int(el.attrib["from"]), int(el.attrib["to"])
            uv_to_eids.setdefault((u, v), []).append(el.attrib["id"])
            eid_to_uv[el.attrib["id"]] = (u, v)
        uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "base_paths": base_paths,
            "hdf": hdf, "edges_gdf": edges_gdf, "nodes_gdf": nodes_gdf,
            "uv_to_eid": uv_to_eid, "uv_to_eids": uv_to_eids, "eid_to_uv": eid_to_uv,
            "net_xml": SUMO_DIR / f"{area}.net.xml",
        }

    maks_4 = [("Yakaköy", "F086"), ("Zafer", "F132"), ("Kaynaklar", "F360"), ("Yıldızlar", "F232")]
    c0_rows = []
    a3_rows = []
    fig1_data = {}

    for idx, (mah, rid) in enumerate(maks_4):
        rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
        rdict["forest_waf"] = 1.00
        area = str(rdict["area"])
        ac = area_cache[area]
        csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rdict)
        rs, cs_s = ac["ctx"]["shape"]
        ir = ign_f.loc[rdict["point_id"]]
        t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[int(ir["row"]) * cs_s + int(ir["col"])], min_only=True).reshape((rs, cs_s)) / 1.5
        vmap_k = {}
        for u, v, _, _, _, _, ig, bufs in ac["ctx"]["egress_pix"][rdict["fuel_set"]]:
            if not ig:
                continue
            v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
            if math.isfinite(v30):
                vmap_k[(int(u), int(v))] = min(vmap_k.get((int(u), int(v)), 1e18), v30)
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

        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        alloc = allocate_vehicles(mah_df["pop_area_bina"].values, 2.5, np.random.default_rng(48))
        node_xy = {int(r.osmid): (float(r.geometry.x), float(r.geometry.y)) for r in ac["nodes_gdf"].itertuples(index=False)}

        rou_xml = SUMO_DIR / f"a54_{rid}.rou.xml"
        r_root = ET.Element("routes")
        ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

        n_A_init, n_C_zero, vid = 0, 0, 0
        pts_A, veh_xy, used_sinks = [], {}, set()
        t0_s = 2700.0
        for h_idx, (sr, nv) in enumerate(zip(mah_df.itertuples(index=False), alloc)):
            if nv <= 0:
                continue
            sn = int(sr.snap_node)
            xy = node_xy.get(sn)
            pb0 = ac["base_paths"].get(sn)
            p0 = paths_t0.get(sn)
            ec = ac["uv_to_eid"].get((p0[-1], p0[-2])) if (p0 and len(p0) > 1) else (ac["uv_to_eid"].get((pb0[-1], pb0[-2])) if (pb0 and len(pb0) > 1) else None)
            if (p0 is None) or (ec is not None and e2c.get(ec, 1e18) <= t0_s):
                n_A_init += int(nv)
                if xy:
                    pts_A.extend([xy] * int(nv))
                continue
            if len(p0) <= 1:
                n_C_zero += int(nv)
                c0_rows.append({
                    "mahalle": mah, "run_id": rid, "hane_idx": h_idx, "arac_sayisi": int(nv),
                    "snap_node": sn, "snap_sink_icinde": sn in ac["sinks"], "yol_uzunlugu": len(p0),
                    "neden": "t0_aninda_zaten_cikis_dugumunde (snap_node in sinks, len(p0)==1)",
                })
                continue
            eids = [ac["uv_to_eid"][(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in ac["uv_to_eid"]]
            if not eids:
                n_C_zero += int(nv)
                c0_rows.append({
                    "mahalle": mah, "run_id": rid, "hane_idx": h_idx, "arac_sayisi": int(nv),
                    "snap_node": sn, "snap_sink_icinde": sn in ac["sinks"], "yol_uzunlugu": len(p0),
                    "neden": "kenar_eslesmedi",
                })
                continue
            used_sinks.add(eids[-1])
            for _ in range(int(nv)):
                vid += 1
                vn = f"v_{vid}"
                veh_xy[vn] = xy
                veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
                ET.SubElement(veh, "route", edges=" ".join(eids))
        ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

        # A1: Zafer F132 için hem erken kesmeli (51) hem tam (53) koşuyu yan yana yazdır
        if rid == "F132":
            c_51, a_51, s_51 = run_sumo_trace(ac["net_xml"], rou_xml, e2c, 35001, early_break_3600=True)
            c_53, a_53, s_53 = run_sumo_trace(ac["net_xml"], rou_xml, e2c, 35002, early_break_3600=False)
            print("=== A1) ZAFER F132 (seed=48) 51 (erken kesme >3600s) vs 53 (tam bitiş) ===")
            print(f"  51 stili: A_init={n_A_init}, dusen={vid-len(a_51)-len(c_51)-len(s_51)}, caught={c_51}, early_stuck={s_51}, B_toplam={len(c_51)+len(s_51)}, arrived={len(a_51)}, n_C_zero={n_C_zero}")
            print(f"  53 stili: A_init={n_A_init}, dusen={vid-len(a_53)-len(c_53)-len(s_53)}, caught={c_53}, early_stuck={s_53}, B_toplam={len(c_53)+len(s_53)}, arrived={len(a_53)}, n_C_zero={n_C_zero}")
            caught, arrived = c_53, a_53
        else:
            caught, arrived, _ = run_sumo_trace(ac["net_xml"], rou_xml, e2c, 35010 + idx, early_break_3600=False)

        rou_xml.unlink(missing_ok=True)
        n_drop = max(0, vid - len(arrived) - len(caught))
        tot_alloc = int(alloc.sum())
        tot_sum = n_A_init + n_drop + len(caught) + len(arrived) + n_C_zero
        a3_rows.append({
            "mahalle": mah, "run_id": rid, "A_init": n_A_init, "dusen": n_drop,
            "B": len(caught), "cikan": len(arrived), "t0_cikista_C0": n_C_zero,
            "toplam_hesap": tot_sum, "mahalle_toplam": tot_alloc, "esit_mi": tot_sum == tot_alloc,
        })
        fig1_data[rid] = {
            "mah": mah, "ac": ac, "t_arr": t_arr, "closed45": cl_t0,
            "pts_A": pts_A,
            "pts_B": [veh_xy[v] for v in caught if v in veh_xy and veh_xy[v]],
            "pts_C": [veh_xy[v] for v in arrived if v in veh_xy and veh_xy[v]],
            "used_sinks": sorted(used_sinks), "mah_df": mah_df, "node_xy": node_xy,
            "counts": (n_A_init, n_drop, len(caught), len(arrived), n_C_zero, tot_alloc),
        }

    df_c0 = pd.DataFrame(c0_rows)
    df_c0.to_csv(TAB_DIR / "sumo_c0_zaten_cikista_a2.csv", index=False)
    df_a3 = pd.DataFrame(a3_rows)
    df_a3.to_csv(TAB_DIR / "sumo_a3_mutabakat.csv", index=False)
    print("\n=== A2) C(sınıf) - çıkan (t0'da zaten çıkış düğümünde olanlar, seed=48) ===")
    print(df_c0.groupby(["mahalle", "run_id", "neden"])[["hane_idx", "arac_sayisi"]].agg({"hane_idx": "count", "arac_sayisi": "sum"}).to_string())
    print("\n=== A3) TOPLAM ARAÇ MUTABAKATI (seed=48) ===")
    print(df_a3.to_string(index=False))

    # fig1 yeniden çizim (tutarlı A_init / düşen / B / çıkan / C0 / toplam)
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), dpi=200)
    for ax, (_, rid) in zip(axes.flat, maks_4):
        d = fig1_data[rid]
        ac = d["ac"]
        t_arr = d["t_arr"]
        rs_t, cs_t = t_arr.shape
        tr = ac["ctx"]["transform"]
        x0, y0 = tr.c, tr.f
        x1, y1 = tr.c + cs_t * tr.a, tr.f + rs_t * tr.e
        extent = [min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)]
        mah_xys = np.array([d["node_xy"][int(sn)] for sn in d["mah_df"]["snap_node"] if int(sn) in d["node_xy"]])
        xmin, xmax = float(mah_xys[:, 0].min()) - 900.0, float(mah_xys[:, 0].max()) + 900.0
        ymin, ymax = float(mah_xys[:, 1].min()) - 900.0, float(mah_xys[:, 1].max()) + 900.0

        ax.imshow(np.where(t_arr <= 45.0, 1.0, np.nan), extent=extent, origin="upper", cmap="Oranges", vmin=0.2, vmax=1.2, alpha=0.55, zorder=1)
        eg_sub = ac["edges_gdf"].cx[xmin:xmax, ymin:ymax]
        eg_sub.plot(ax=ax, color="#8c8c8c", lw=0.8, alpha=0.75, zorder=2)
        if d["closed45"]:
            cl_e = eg_sub[eg_sub.apply(lambda r: (int(r["u"]), int(r["v"])) in d["closed45"] or (int(r["v"]), int(r["u"])) in d["closed45"], axis=1)]
            if not cl_e.empty:
                cl_e.plot(ax=ax, color="#d62728", lw=2.0, zorder=3)
        sink_uvs = {ac["eid_to_uv"][e] for e in d["used_sinks"] if e in ac["eid_to_uv"]}
        if sink_uvs:
            sk_e = ac["edges_gdf"][ac["edges_gdf"].apply(lambda r: (int(r["u"]), int(r["v"])) in sink_uvs, axis=1)]
            if not sk_e.empty:
                sk_e.plot(ax=ax, color="#1f77b4", lw=2.6, zorder=4)
                for g in sk_e.geometry:
                    cx, cy = g.centroid.x, g.centroid.y
                    if xmin <= cx <= xmax and ymin <= cy <= ymax:
                        ax.scatter([cx], [cy], marker="*", s=110, color="#1f77b4", edgecolor="white", lw=0.5, zorder=7)
        for pts, col, z in [(d["pts_C"], "#2ca02c", 5), (d["pts_B"], "#9467bd", 6), (d["pts_A"], "#111111", 6)]:
            if pts:
                arr = np.array(pts)
                ax.scatter(arr[:, 0], arr[:, 1], s=14, color=col, alpha=0.85, edgecolor="white", lw=0.25, zorder=z)
        ai, nd, b_c, c_out, c0_c, tot_c = d["counts"]
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{d['mah']} ({rid}) — {ai} / {nd} / {b_c} / {c_out} / C0={c0_c} / {tot_c}\n(A_init / düşen / B / çıkan / t0_çıkışta / toplam)", fontsize=9.3, fontweight="bold")
    legend_elems = [
        Line2D([0], [0], color="#8c8c8c", lw=1.2, label="Yol ağı"),
        Line2D([0], [0], color="#d62728", lw=2.2, label="t0=45 dk kapalı kenarlar"),
        Patch(facecolor="#ff8c2b", alpha=0.55, label="Yangın alanı (varış ≤ 45 dk)"),
        Line2D([0], [0], marker="*", color="#1f77b4", lw=2.0, markersize=10, label="Çıkış (sink) kenarları"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#111111", markersize=7, label="Sınıf A_init başlangıç"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#9467bd", markersize=7, label="Sınıf B (yolda)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ca02c", markersize=7, label="Sınıf C (çıkan)"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=4, frameon=True, fontsize=9.2)
    fig.suptitle("4 Mahalle Maksimum Temsilcisi (Tutarlı Sayım, t0=45 dk, tohum=48)", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(FIG_DIR / "fig1_sumo_4temsilci_harita.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
