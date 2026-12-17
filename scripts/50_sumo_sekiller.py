"""4.10 Şekilleri (PNG, 200 dpi, Türkçe etiketler, outputs/figures/):
1) fig1_sumo_4temsilci_harita.png: 4 maks temsilci (F086, F132, F360, F232), t0=45 dk, seed=48
2) fig2_sumo_darbogaz_top15_harita.png + outputs/tables/sumo_darbogaz_top15_kenar.csv
3) fig3_sumo_mahalle_senaryo_abc.png: A/B/C (araç) ve AB nüfus %, 10 tohum min-maks aralığıyla (t0=30,45,60)
4) fig4_sumo_gecikme_kutu_ve_3parca.png: Toplam gecikme kutu grafiği (4 maks temsilci, sink eşleşmeli)
   + 3 parçalı ayrıştırma (yalnızca Zafer ve Kaynaklar)
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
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
FIG_DIR.mkdir(parents=True, exist_ok=True)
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


def run_4_maks_for_fig1_and_fig4():
    """4 maks temsilci (F086, F132, F360, F232), t0=45 dk, seed=48 için araç sınıfı konumları ve toplam gecikme dağılımı."""
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")
    reps = [("Yakaköy", "F086"), ("Zafer", "F132"), ("Kaynaklar", "F360"), ("Yıldızlar", "F232")]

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
        uv_to_eids = {}
        eid_to_uv = {}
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

    fig1_data = {}
    fig4_box = {}
    seed = 48
    t0_s = 45.0 * 60.0

    for idx, (mah, rid) in enumerate(reps):
        rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
        rdict["forest_waf"] = 1.00
        area = str(rdict["area"])
        ac = area_cache[area]
        csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ac["ctx"], rdict)
        rs, cs = ac["ctx"]["shape"]
        ir = ign_f.loc[rdict["point_id"]]
        t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[int(ir["row"]) * cs + int(ir["col"])], min_only=True).reshape((rs, cs)) / 1.5

        vmap_k = {}
        for u, v, _, _, _, _, in_grid, bufs in ac["ctx"]["egress_pix"][rdict["fuel_set"]]:
            if not in_grid:
                continue
            v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
            if math.isfinite(v30):
                vmap_k[(int(u), int(v))] = min(vmap_k.get((int(u), int(v)), 1e18), v30)
        vmap_bi = dict(vmap_k)
        for (u, v), vt in list(vmap_k.items()):
            if ac["D"].has_edge(v, u):
                vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)
        closed45 = {uv for uv, vt in vmap_bi.items() if vt <= 45.0 and ac["D"].has_edge(uv[0], uv[1])}
        Dr = ac["D_rev"].copy()
        for u, v in closed45:
            if Dr.has_edge(v, u):
                Dr.remove_edge(v, u)
        _, paths_t0 = nx.multi_source_dijkstra(Dr, ac["sinks"], weight="travel_time_s")
        e2c = {}
        for (u, v), vt in vmap_k.items():
            for a, b in [(u, v), (v, u)]:
                for eid in ac["uv_to_eids"].get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        pops = mah_df["pop_area_bina"].values
        alloc = allocate_vehicles(pops, 2.5, np.random.default_rng(seed))

        node_xy = {int(r.osmid): (float(r.geometry.x), float(r.geometry.y)) for r in ac["nodes_gdf"].itertuples(index=False)}
        rou_xml = SUMO_DIR / f"fig_{rid}.rou.xml"
        veh_xml = SUMO_DIR / f"fig_{rid}_veh.xml"
        r_root = ET.Element("routes")
        ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")

        pts_A = []
        veh_xy = {}
        veh_meta = {}
        vid = 0
        for sr, nv in zip(mah_df.itertuples(index=False), alloc):
            if nv <= 0:
                continue
            sn = int(sr.snap_node)
            xy = node_xy.get(sn)
            pb0 = ac["base_paths"].get(sn)
            p0 = paths_t0.get(sn)
            ec = None
            if p0 is not None and len(p0) > 1:
                ec = ac["uv_to_eid"].get((p0[-1], p0[-2]))
            elif pb0 is not None and len(pb0) > 1:
                ec = ac["uv_to_eid"].get((pb0[-1], pb0[-2]))
            if (p0 is None) or (ec is not None and e2c.get(ec, 1e18) <= t0_s):
                if xy:
                    pts_A.extend([xy] * int(nv))
                continue
            if len(p0) <= 1:
                continue
            eids = [ac["uv_to_eid"][(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in ac["uv_to_eid"]]
            if not eids:
                continue
            for _ in range(int(nv)):
                vid += 1
                vn = f"v_{vid}"
                veh_xy[vn] = xy
                veh_meta[vn] = (eids[0], eids[-1])
                veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
                ET.SubElement(veh, "route", edges=" ".join(eids))

        ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
        cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
        cp = 0
        cl = set()
        caught = set()
        arr_durs = {}

        traci.start([
            str(SUMO_EXE), "-n", str(ac["net_xml"]), "-r", str(rou_xml),
            "--begin", str(int(t0_s)), "--step-length", "5.0",
            "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
            "--vehroute-output", str(veh_xml), "--seed", str(seed),
            "--ignore-route-errors", "true", "--time-to-teleport", "-1",
            "--no-warnings", "true", "--no-step-log", "true",
        ], port=32000 + idx)
        while cp < len(cs) and cs[cp][0] <= t0_s:
            traci.edge.setDisallowed(cs[cp][1], ["passenger"])
            cl.add(cs[cp][1])
            cp += 1
        try:
            while traci.simulation.getMinExpectedNumber() > 0:
                tc = traci.simulation.getTime()
                if tc > t0_s + 14400.0:
                    caught.update(traci.vehicle.getIDList())
                    break
                while cp < len(cs) and cs[cp][0] <= tc:
                    eid = cs[cp][1]
                    if eid not in cl:
                        for cv in traci.edge.getLastStepVehicleIDs(eid):
                            caught.add(cv)
                            traci.vehicle.remove(cv)
                        traci.edge.setDisallowed(eid, ["passenger"])
                        cl.add(eid)
                    cp += 1
                traci.simulationStep()
                tn = traci.simulation.getTime()
                for av in traci.simulation.getArrivedIDList():
                    arr_durs[av] = (tn - t0_s) / 60.0
                act = traci.vehicle.getIDList()
                if act and (tn - t0_s) > 3600.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                    caught.update(act)
                    break
                if not act and traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

        sink_map = {}
        if veh_xml.exists():
            for el in ET.parse(veh_xml).getroot().findall("vehicle"):
                rt = el.find("route")
                if rt is not None:
                    ed = rt.attrib.get("edges", "").split()
                    if ed:
                        sink_map[el.attrib["id"]] = ed[-1]
        rou_xml.unlink(missing_ok=True)
        veh_xml.unlink(missing_ok=True)

        pts_B = [veh_xy[v] for v in caught if v in veh_xy and veh_xy[v]]
        pts_C = [veh_xy[v] for v in arr_durs if v in veh_xy and veh_xy[v]]
        used_sinks = sorted({sink_map.get(v, veh_meta[v][1]) for v in arr_durs})

        # Taban serbest akış süreleri (sink eşleşmeli)
        pairs = sorted({(veh_meta[v][0], sink_map.get(v, veh_meta[v][1])) for v in arr_durs})
        base_t = {}
        for bi in range(0, len(pairs), 10):
            ch = pairs[bi : bi + 10]
            erou = SUMO_DIR / f"figb_{rid}_{bi}.rou.xml"
            etrp = SUMO_DIR / f"figb_{rid}_{bi}_trp.xml"
            r0 = ET.Element("routes")
            ET.SubElement(r0, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
            imap = {}
            for k, (fe, le) in enumerate(ch):
                imap[f"p_{k}"] = (fe, le)
                ET.SubElement(r0, "trip", id=f"p_{k}", type="car", depart=str(k * 1200), departLane="best", **{"from": fe, "to": le})
            ET.ElementTree(r0).write(erou, encoding="utf-8", xml_declaration=True)
            subprocess.run([
                str(SUMO_EXE), "-n", str(ac["net_xml"]), "-r", str(erou),
                "--step-length", "5.0", "--tripinfo-output", str(etrp),
                "--ignore-route-errors", "true", "--no-warnings", "true", "--no-step-log", "true",
            ], capture_output=True, check=True)
            for el in ET.parse(etrp).getroot().findall("tripinfo"):
                base_t[imap[el.attrib["id"]]] = float(el.attrib["duration"]) / 60.0
            erou.unlink(missing_ok=True)
            etrp.unlink(missing_ok=True)

        tot_delays = []
        for v, dur_k in arr_durs.items():
            fe = veh_meta[v][0]
            le = sink_map.get(v, veh_meta[v][1])
            if (fe, le) in base_t:
                tot_delays.append(dur_k - base_t[(fe, le)])
        fig4_box[f"{mah}\n({rid})"] = tot_delays

        fig1_data[rid] = {
            "mah": mah, "ac": ac, "t_arr": t_arr, "closed45": closed45,
            "pts_A": pts_A, "pts_B": pts_B, "pts_C": pts_C,
            "used_sinks": used_sinks, "mah_df": mah_df,
        }
    return fig1_data, fig4_box, area_cache


def plot_fig1(fig1_data: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), dpi=200)
    order = ["F086", "F132", "F360", "F232"]
    for ax, rid in zip(axes.flat, order):
        d = fig1_data[rid]
        ac = d["ac"]
        eg = ac["edges_gdf"]
        t_arr = d["t_arr"]
        tr = ac["ctx"]["transform"]
        rs, cs = t_arr.shape
        x0, y0 = tr.c, tr.f
        x1, y1 = tr.c + cs * tr.a, tr.f + rs * tr.e
        extent = [min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)]

        # Mahalle odak penceresi
        node_xy = {int(r.osmid): (float(r.geometry.x), float(r.geometry.y)) for r in ac["nodes_gdf"].itertuples(index=False)}
        mah_xys = np.array([node_xy[int(sn)] for sn in d["mah_df"]["snap_node"] if int(sn) in node_xy])
        xs, ys = mah_xys[:, 0], mah_xys[:, 1]
        pad = 900.0
        xmin, xmax = float(xs.min()) - pad, float(xs.max()) + pad
        ymin, ymax = float(ys.min()) - pad, float(ys.max()) + pad

        # Yangın alanı (varış <= 45 dk) turuncu
        fire_mask = np.where(t_arr <= 45.0, 1.0, np.nan)
        ax.imshow(fire_mask, extent=extent, origin="upper", cmap="Oranges", vmin=0.2, vmax=1.2, alpha=0.55, zorder=1)

        # Yol ağı gri
        eg_sub = eg.cx[xmin:xmax, ymin:ymax]
        eg_sub.plot(ax=ax, color="#8c8c8c", linewidth=0.8, alpha=0.75, zorder=2)

        # t0=45'te kapalı kenarlar kırmızı
        cl_uv = d["closed45"]
        if cl_uv:
            cl_edges = eg_sub[eg_sub.apply(lambda r: (int(r["u"]), int(r["v"])) in cl_uv or (int(r["v"]), int(r["u"])) in cl_uv, axis=1)]
            if not cl_edges.empty:
                cl_edges.plot(ax=ax, color="#d62728", linewidth=2.0, zorder=3)

        # Çıkış kenarları mor/lacivert yıldız-çizgi
        sink_uvs = {ac["eid_to_uv"][e] for e in d["used_sinks"] if e in ac["eid_to_uv"]}
        if sink_uvs:
            sk_edges = eg[eg.apply(lambda r: (int(r["u"]), int(r["v"])) in sink_uvs, axis=1)]
            if not sk_edges.empty:
                sk_edges.plot(ax=ax, color="#1f77b4", linewidth=2.6, zorder=4)
                for g in sk_edges.geometry:
                    cx, cy = g.centroid.x, g.centroid.y
                    if xmin <= cx <= xmax and ymin <= cy <= ymax:
                        ax.scatter([cx], [cy], marker="*", s=110, color="#1f77b4", edgecolor="white", linewidth=0.5, zorder=7)

        # A / B / C başlangıç noktaları
        for pts, col, lbl, z in [
            (d["pts_C"], "#2ca02c", "C (çıktı)", 5),
            (d["pts_B"], "#9467bd", "B (yolda yakalandı)", 6),
            (d["pts_A"], "#111111", "A (başlangıç kapalı)", 6),
        ]:
            if pts:
                arr = np.array(pts)
                ax.scatter(arr[:, 0], arr[:, 1], s=14, color=col, alpha=0.85, edgecolor="white", linewidth=0.25, zorder=z)

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.set_title(f"{d['mah']} ({rid}) — A={len(d['pts_A'])}, B={len(d['pts_B'])}, C={len(d['pts_C'])}", fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    legend_elems = [
        Line2D([0], [0], color="#8c8c8c", lw=1.2, label="Yol ağı"),
        Line2D([0], [0], color="#d62728", lw=2.2, label="t0=45 dk kapalı kenarlar"),
        Patch(facecolor="#ff8c2b", alpha=0.55, label="Yangın alanı (varış ≤ 45 dk)"),
        Line2D([0], [0], marker="*", color="#1f77b4", lw=2.0, markersize=10, label="Çıkış (sink) kenarları"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#111111", markersize=7, label="Sınıf A başlangıç"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#9467bd", markersize=7, label="Sınıf B başlangıç"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ca02c", markersize=7, label="Sınıf C başlangıç"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=4, frameon=True, fontsize=9.5)
    fig.suptitle("4 Mahalle Maksimum Temsilcisi: Yangın Alanı, Kapalı Kenarlar ve A/B/C Başlangıç Noktaları (t0=45 dk, tohum=48)", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.savefig(FIG_DIR / "fig1_sumo_4temsilci_harita.png", dpi=200)
    plt.close(fig)


def plot_fig2(area_cache: dict) -> None:
    df_k = pd.read_csv(TAB_DIR / "sumo_kaynaklar_s2_kenar_t.csv")
    sub = df_k[(df_k["s2_durum"] == "acik") & (df_k["cikis_modu"] == "a_eszamanli") & (df_k["ppv"] == 2.5)].copy()
    sub = sub.sort_values(["maks_arac_medyan", "maks_kuyruk_arac_medyan"], ascending=[False, False]).head(15).reset_index(drop=True)
    sub["sira"] = np.arange(1, len(sub) + 1)
    sub.to_csv(TAB_DIR / "sumo_darbogaz_top15_kenar.csv", index=False)

    ac = area_cache["buca"]
    eg = ac["edges_gdf"]
    kk = ac["hdf"][ac["hdf"]["mahalle"] == "Kaynaklar"]
    node_xy = {int(r.osmid): (float(r.geometry.x), float(r.geometry.y)) for r in ac["nodes_gdf"].itertuples(index=False)}
    mah_xys = np.array([node_xy[int(sn)] for sn in kk["snap_node"] if int(sn) in node_xy])
    xs, ys = mah_xys[:, 0], mah_xys[:, 1]
    pad = 1200.0
    xmin, xmax = float(xs.min()) - pad, float(xs.max()) + pad
    ymin, ymax = float(ys.min()) - pad, float(ys.max()) + pad

    fig, ax = plt.subplots(figsize=(10, 9), dpi=200)
    eg.cx[xmin:xmax, ymin:ymax].plot(ax=ax, color="#b0b0b0", linewidth=0.8, zorder=1)

    uv_to_sira = {}
    for r in sub.itertuples(index=False):
        uv = ac["eid_to_uv"].get(r.eid)
        if uv:
            uv_to_sira[uv] = (r.sira, r.maks_arac_medyan, r.maks_kuyruk_arac_medyan)

    top_rows = []
    for er in eg.itertuples(index=False):
        uv = (int(er.u), int(er.v))
        if uv in uv_to_sira:
            sira, ma, mk = uv_to_sira[uv]
            top_rows.append((sira, er.geometry, ma, mk))
    top_gdf = gpd.GeoDataFrame(top_rows, columns=["sira", "geometry", "ma", "mk"], crs=eg.crs)
    top_gdf.plot(ax=ax, column="ma", cmap="YlOrRd", linewidth=3.5, legend=True, legend_kwds={"label": "Maksimum Araç Sayısı (10 Tohum Medyanı)", "shrink": 0.75}, zorder=3)

    for r in top_gdf.itertuples(index=False):
        cx, cy = r.geometry.centroid.x, r.geometry.centroid.y
        ax.text(cx, cy, str(r.sira), fontsize=8.5, fontweight="bold", color="white",
                bbox=dict(boxstyle="circle,pad=0.22", fc="#b30000", ec="white", lw=0.7), ha="center", va="center", zorder=5)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Kaynaklar Darboğaz Haritası: En Yüksek Araç/Kuyruk Yüküne Sahip İlk 15 Kenar\n(S2 Açık, Eşzamanlı Çıkış, ppv=2.5, 10 Tohum Medyanı)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_sumo_darbogaz_top15_harita.png", dpi=200)
    plt.close(fig)


def plot_fig3() -> None:
    df = pd.read_csv(TAB_DIR / "sumo_olcekleme_tohumlar_u.csv")
    mah_order = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
    rep_order = ["medyan", "P90", "maks"]
    t0_vals = sorted(df["t0_min"].unique())

    fig, axes = plt.subplots(2, len(t0_vals), figsize=(15, 9), dpi=200, sharex=True)
    x = np.arange(len(mah_order))
    width = 0.25

    for c_idx, t0 in enumerate(t0_vals):
        sub_t = df[df["t0_min"] == t0]
        ax_top = axes[0, c_idx]
        ax_bot = axes[1, c_idx]

        for r_idx, rep in enumerate(rep_order):
            pos = x + (r_idx - 1) * width
            a_med, b_med, c_med = [], [], []
            ab_med, ab_lo, ab_hi = [], [], []
            tot_lo, tot_hi = [], []
            for mah in mah_order:
                g = sub_t[(sub_t["mahalle"] == mah) & (sub_t["temsilci_tip"] == rep)]
                a_med.append(float(g["A_arac"].median()))
                b_med.append(float(g["B_arac"].median()))
                c_med.append(float(g["C_arac"].median()))
                ab_s = (g["A_arac"] + g["B_arac"])
                tot_lo.append(max(0.0, float(ab_s.median() - ab_s.min())))
                tot_hi.append(max(0.0, float(ab_s.max() - ab_s.median())))

                m_ab = float(g["AB_nufus_pct"].median())
                ab_med.append(m_ab)
                ab_lo.append(max(0.0, m_ab - float(g["AB_nufus_pct"].min())))
                ab_hi.append(max(0.0, float(g["AB_nufus_pct"].max() - m_ab)))

            a_med = np.array(a_med)
            b_med = np.array(b_med)
            c_med = np.array(c_med)

            ax_top.bar(pos, a_med, width, color="#222222", edgecolor="white", linewidth=0.4, label="A (başlangıç kapalı)" if (c_idx == 0 and r_idx == 0) else None)
            ax_top.bar(pos, b_med, width, bottom=a_med, color="#9467bd", edgecolor="white", linewidth=0.4, label="B (yolda yakalandı)" if (c_idx == 0 and r_idx == 0) else None)
            ax_top.bar(pos, c_med, width, bottom=a_med + b_med, color="#2ca02c", edgecolor="white", linewidth=0.4, alpha=0.85, label="C (çıktı)" if (c_idx == 0 and r_idx == 0) else None)
            ax_top.errorbar(pos, a_med + b_med, yerr=[tot_lo, tot_hi], fmt="none", ecolor="#d62728", elinewidth=1.3, capsize=2.5, zorder=5, label="A+B tohum min–maks" if (c_idx == 0 and r_idx == 0) else None)

            rep_colors = {"medyan": "#6baed6", "P90": "#fd8d3c", "maks": "#de2d26"}
            ax_bot.bar(pos, ab_med, width, color=rep_colors[rep], edgecolor="white", linewidth=0.4, label=f"{rep} temsilci" if c_idx == 0 else None)
            ax_bot.errorbar(pos, ab_med, yerr=[ab_lo, ab_hi], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=2.5, zorder=5)

        ax_top.set_title(f"t0 = {int(t0)} dk", fontsize=11, fontweight="bold")
        ax_top.grid(axis="y", alpha=0.3)
        ax_bot.grid(axis="y", alpha=0.3)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(mah_order, fontsize=9.5)
        if c_idx == 0:
            ax_top.set_ylabel("Araç Sayısı (Medyan, 10 Tohum)", fontsize=10)
            ax_bot.set_ylabel("AB Nüfus % (Medyan ± Min–Maks)", fontsize=10)

    axes[0, 0].legend(loc="upper right", fontsize=8)
    axes[1, 0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Mahalle × Senaryo (medyan / P90 / maks): A/B/C Araç Dağılımı ve AB Nüfus % (10 Tohum Min–Maks)", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "fig3_sumo_mahalle_senaryo_abc.png", dpi=200)
    plt.close(fig)


def plot_fig4(fig4_box: dict) -> None:
    df_3p = pd.read_csv(TAB_DIR / "sumo_gecikme_3parca_filtrelenmis_z2.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=200, gridspec_kw={"width_ratios": [1.1, 1.0]})

    labels = list(fig4_box.keys())
    data = [fig4_box[k] for k in labels]
    bp = ax1.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=True, flierprops={"marker": ".", "markersize": 4, "alpha": 0.45})
    for patch, col in zip(bp["boxes"], ["#fd8d3c", "#e6550d", "#3182bd", "#756bb1"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax1.axhline(0, color="#555555", linestyle="--", linewidth=0.9)
    ax1.set_ylabel("Toplam Gecikme: Kalabalık − Serbest Akış (dk)", fontsize=10)
    ax1.set_title("4 Maks Temsilcide Toplam Gecikme Dağılımı\n(Sink Eşleşmeli, t0=45 dk, tohum=48)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)

    # Sağ panel: 3 parçalı ayrıştırma YALNIZCA Zafer ve Kaynaklar
    sub = df_3p[df_3p["mahalle"].isin(["Zafer", "Kaynaklar"])].copy()
    x_lbls = [f"{r.mahalle}\n({r.temsilci_tip}, {r.run_id})" for r in sub.itertuples(index=False)]
    x = np.arange(len(x_lbls))
    a_p50 = sub["flt_taban_p50"].values
    b_p50 = sub["flt_uzama_p50"].values
    c_p50 = sub["flt_kuyruk_p50"].values
    a_p90 = sub["flt_taban_p90"].values
    b_p90 = sub["flt_uzama_p90"].values
    c_p90 = sub["flt_kuyruk_p90"].values

    w = 0.35
    ax2.bar(x - w / 2, a_p50, w, color="#4daf4a", label="(a) Taban serbest akış")
    ax2.bar(x - w / 2, b_p50, w, bottom=a_p50, color="#ff7f00", label="(b) Yangın yol uzaması")
    ax2.bar(x - w / 2, c_p50, w, bottom=a_p50 + b_p50, color="#e41a1c", label="(c) Kuyruk beklemesi")

    ax2.bar(x + w / 2, a_p90, w, color="#4daf4a", alpha=0.55, edgecolor="#222222", linewidth=0.5)
    ax2.bar(x + w / 2, b_p90, w, bottom=a_p90, color="#ff7f00", alpha=0.55, edgecolor="#222222", linewidth=0.5)
    ax2.bar(x + w / 2, c_p90, w, bottom=a_p90 + b_p90, color="#e41a1c", alpha=0.55, edgecolor="#222222", linewidth=0.5)

    for xi in x:
        ax2.text(xi - w / 2, a_p50[xi] + b_p50[xi] + c_p50[xi] + 0.2, "P50", ha="center", va="bottom", fontsize=7.5)
        ax2.text(xi + w / 2, a_p90[xi] + b_p90[xi] + c_p90[xi] + 0.2, "P90", ha="center", va="bottom", fontsize=7.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_lbls, fontsize=8.5)
    ax2.set_ylabel("Süre / Gecikme Bileşeni (dk)", fontsize=10)
    ax2.set_title("Zafer ve Kaynaklar: 3 Parçalı Gecikme Ayrıştırması\n(Sol çubuk: P50, Sağ saydam çubuk: P90)", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_sumo_gecikme_kutu_ve_3parca.png", dpi=200)
    plt.close(fig)


def main() -> None:
    fig1_data, fig4_box, area_cache = run_4_maks_for_fig1_and_fig4()
    plot_fig1(fig1_data)
    plot_fig2(area_cache)
    plot_fig3()
    plot_fig4(fig4_box)
    print("4 şekil ve top-15 darboğaz CSV başarıyla üretildi.")


if __name__ == "__main__":
    main()
