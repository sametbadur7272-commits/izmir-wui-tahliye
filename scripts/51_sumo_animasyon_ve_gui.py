"""4.10 Animasyon ve sumo-gui paketi (outputs/animations/):
1) Zafer F132 ve Yıldızlar F232 (t0=45 dk, seed=48, eşzamanlı çıkış) koşularını --fcd-output (5 sn adım) ile yeniden çalıştırır.
2) FCD çıktısından GIF üretir (20-30 sn, sabit zaman hızı, gri yol ağı, turuncu yangın alanı, kırmızı kapalı kenarlar,
   A/B/C renkli araçlar, işaretli çıkış kenarları, sayaç ve altyazı).
3) sumo-gui ile açılabilir .sumocfg ve dinamik kapanış additional-files üretir.
"""

from __future__ import annotations

import importlib.util
import io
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
from PIL import Image
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
SUMO_DIR = PROC_DIR / "sumo"
TAB_DIR = ROOT / "outputs" / "tables"
ANIM_DIR = ROOT / "outputs" / "animations"
ANIM_DIR.mkdir(parents=True, exist_ok=True)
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


def run_and_render(
    mah: str,
    rid: str,
    tag: str,
    port: int,
    ctx: dict,
    D: nx.DiGraph,
    D_rev: nx.DiGraph,
    sinks: set[int],
    base_paths: dict,
    hdf: pd.DataFrame,
    edges_gdf: gpd.GeoDataFrame,
    nodes_gdf: gpd.GeoDataFrame,
    uv_to_eid: dict,
    uv_to_eids: dict,
    eid_to_uv: dict,
    mat_f: pd.DataFrame,
    ign_f: pd.DataFrame,
) -> None:
    rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
    rdict["forest_waf"] = 1.00
    csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rdict)
    rs, cs = ctx["shape"]
    ir = ign_f.loc[rdict["point_id"]]
    t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[int(ir["row"]) * cs + int(ir["col"])], min_only=True).reshape((rs, cs)) / 1.5

    vmap_k = {}
    for u, v, _, _, _, _, in_grid, bufs in ctx["egress_pix"][rdict["fuel_set"]]:
        if not in_grid:
            continue
        v30, _ = m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
        if math.isfinite(v30):
            vmap_k[(int(u), int(v))] = min(vmap_k.get((int(u), int(v)), 1e18), v30)
    vmap_bi = dict(vmap_k)
    for (u, v), vt in list(vmap_k.items()):
        if D.has_edge(v, u):
            vmap_bi[(v, u)] = min(vmap_bi.get((v, u), 1e18), vt)

    t0_min = 45.0
    t0_s = t0_min * 60.0
    closed45 = {uv for uv, vt in vmap_bi.items() if vt <= t0_min and D.has_edge(uv[0], uv[1])}
    Dr = D_rev.copy()
    for u, v in closed45:
        if Dr.has_edge(v, u):
            Dr.remove_edge(v, u)
    _, paths_t0 = nx.multi_source_dijkstra(Dr, sinks, weight="travel_time_s")

    e2c = {}
    for (u, v), vt in vmap_k.items():
        for a, b in [(u, v), (v, u)]:
            for eid in uv_to_eids.get((a, b), []):
                e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

    mah_df = hdf[hdf["mahalle"] == mah].copy().reset_index(drop=True)
    alloc = allocate_vehicles(mah_df["pop_area_bina"].values, 2.5, np.random.default_rng(48))
    node_xy = {int(r.osmid): (float(r.geometry.x), float(r.geometry.y)) for r in nodes_gdf.itertuples(index=False)}

    rou_xml = ANIM_DIR / f"{tag}.rou.xml"
    fcd_xml = ANIM_DIR / f"{tag}.fcd.xml"
    veh_xml = ANIM_DIR / f"{tag}.veh.xml"
    add_xml = ANIM_DIR / f"{tag}_kapanis.add.xml"
    cfg_xml = ANIM_DIR / f"{tag}.sumocfg"
    gif_path = ANIM_DIR / f"{tag}.gif"

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    pts_A = []
    n_A_init = 0
    n_C_zero = 0
    veh_meta = {}
    vid = 0
    for sr, nv in zip(mah_df.itertuples(index=False), alloc):
        if nv <= 0:
            continue
        sn = int(sr.snap_node)
        xy = node_xy.get(sn)
        pb0 = base_paths.get(sn)
        p0 = paths_t0.get(sn)
        ec = None
        if p0 is not None and len(p0) > 1:
            ec = uv_to_eid.get((p0[-1], p0[-2]))
        elif pb0 is not None and len(pb0) > 1:
            ec = uv_to_eid.get((pb0[-1], pb0[-2]))
        if (p0 is None) or (ec is not None and e2c.get(ec, 1e18) <= t0_s):
            n_A_init += int(nv)
            if xy:
                pts_A.extend([xy] * int(nv))
            continue
        if len(p0) <= 1:
            n_C_zero += int(nv)
            continue
        eids = [uv_to_eid[(a, b)] for a, b in zip(reversed(p0[1:]), reversed(p0[:-1])) if (a, b) in uv_to_eid]
        if not eids:
            n_C_zero += int(nv)
            continue
        for _ in range(int(nv)):
            vid += 1
            vn = f"v_{vid}"
            veh_meta[vn] = eids[-1]
            veh = ET.SubElement(r_root, "vehicle", id=vn, type="car", depart=f"{t0_s:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(eids))
    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)

    # sumo-gui için closingReroute additional-files ve .sumocfg
    add_root = ET.Element("additional")
    # sumo-gui rerouter yalnızca ilgili kenar kümesini izler; en yakın kenarlar için tüm kapanışları tek rerouter'a koyuyoruz
    valid_eids = sorted(e2c.keys())
    if valid_eids:
        rr_el = ET.SubElement(add_root, "rerouter", id="fire_closures", edges=valid_eids[0])
        for eid, tc in sorted(e2c.items(), key=lambda x: x[1]):
            iv = ET.SubElement(rr_el, "interval", begin=f"{tc:.1f}", end="86400")
            ET.SubElement(iv, "closingReroute", id=eid, disallow="passenger")
    ET.ElementTree(add_root).write(add_xml, encoding="utf-8", xml_declaration=True)

    net_xml = SUMO_DIR / "buca.net.xml"
    cfg_root = ET.Element("configuration")
    inp = ET.SubElement(cfg_root, "input")
    ET.SubElement(inp, "net-file", value=str(net_xml))
    ET.SubElement(inp, "route-files", value=rou_xml.name)
    ET.SubElement(inp, "additional-files", value=add_xml.name)
    tm = ET.SubElement(cfg_root, "time")
    ET.SubElement(tm, "begin", value=str(int(t0_s)))
    ET.SubElement(tm, "step-length", value="5.0")
    rt = ET.SubElement(cfg_root, "routing")
    ET.SubElement(rt, "device.rerouting.probability", value="1.0")
    ET.SubElement(rt, "device.rerouting.period", value="15")
    pr = ET.SubElement(cfg_root, "processing")
    ET.SubElement(pr, "ignore-route-errors", value="true")
    ET.SubElement(pr, "time-to-teleport", value="-1")
    ET.ElementTree(cfg_root).write(cfg_xml, encoding="utf-8", xml_declaration=True)

    # TraCI + --fcd-output koşusu
    cs = sorted([(tc, eid) for eid, tc in e2c.items()], key=lambda x: x[0])
    cp = 0
    cl = set()
    caught_time: dict[str, tuple[float, float, float]] = {}  # vn -> (t_min, x, y)
    arr_time: dict[str, float] = {}
    last_xy: dict[str, tuple[float, float]] = {}

    traci.start([
        str(SUMO_EXE), "-n", str(net_xml), "-r", str(rou_xml),
        "--begin", str(int(t0_s)), "--step-length", "5.0",
        "--device.rerouting.probability", "1.0", "--device.rerouting.period", "15",
        "--fcd-output", str(fcd_xml), "--vehroute-output", str(veh_xml),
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
                    x, y = traci.vehicle.getPosition(v)
                    caught_time[v] = (tc / 60.0, x, y)
                break
            while cp < len(cs) and cs[cp][0] <= tc:
                eid = cs[cp][1]
                if eid not in cl:
                    for cv in traci.edge.getLastStepVehicleIDs(eid):
                        if cv not in caught_time:
                            x, y = traci.vehicle.getPosition(cv)
                            caught_time[cv] = (tc / 60.0, x, y)
                            traci.vehicle.remove(cv)
                    traci.edge.setDisallowed(eid, ["passenger"])
                    cl.add(eid)
                cp += 1
            traci.simulationStep()
            tn = traci.simulation.getTime()
            for v in traci.vehicle.getIDList():
                last_xy[v] = traci.vehicle.getPosition(v)
            for av in traci.simulation.getArrivedIDList():
                arr_time[av] = tn / 60.0
            act = traci.vehicle.getIDList()
            if act and (tn - t0_s) > 3600.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                for v in act:
                    x, y = traci.vehicle.getPosition(v)
                    caught_time[v] = (tn / 60.0, x, y)
                break
            if not act and traci.simulation.getMinExpectedNumber() == 0:
                break
    finally:
        traci.close()

    used_sinks = set()
    if veh_xml.exists():
        for el in ET.parse(veh_xml).getroot().findall("vehicle"):
            r_el = el.find("route")
            if r_el is not None:
                ed = r_el.attrib.get("edges", "").split()
                if ed:
                    used_sinks.add(ed[-1])
    veh_xml.unlink(missing_ok=True)

    n_dropped = max(0, len(veh_meta) - len(arr_time) - len(caught_time))
    print(f"[{mah} {rid} t0=45 seed=48] n_A_init={n_A_init}, n_dropped={n_dropped}, A={n_A_init+n_dropped}, B={len(caught_time)}, C={len(arr_time)+n_C_zero} (arrived={len(arr_time)})")

    # FCD adımlarını oku
    fcd_steps: dict[float, list[tuple[str, float, float]]] = {}
    for _, el in ET.iterparse(fcd_xml, events=("end",)):
        if el.tag == "timestep":
            t_min = float(el.attrib["time"]) / 60.0
            pts = []
            for v in el.findall("vehicle"):
                pts.append((v.attrib["id"], float(v.attrib["x"]), float(v.attrib["y"])))
            fcd_steps[t_min] = pts
            el.clear()

    # Sabit zaman hızlı GIF (20-28 sn, fps=8)
    ts_sorted = sorted(fcd_steps.keys())
    t_start_m = ts_sorted[0]
    t_end_m = min(ts_sorted[-1], t0_min + 120.0)
    fcd_vehs = {vid_s for pts in fcd_steps.values() for vid_s, _, _ in pts}
    print(f"  FCD benzersiz arac={len(fcd_vehs)}, arrived={len(arr_time)}, B={len(caught_time)}, n_C_zero={n_C_zero}, son_ts={ts_sorted[-1]:.2f} dk")
    n_frames = 200 if (t_end_m - t_start_m) > 30.0 else 160
    fps = 8  # 200/8 = 25.0 sn veya 160/8 = 20.0 sn
    sample_times = np.linspace(t_start_m, t_end_m, n_frames)
    speed_ratio = (t_end_m - t_start_m) / (n_frames / fps)

    mah_xys = np.array([node_xy[int(sn)] for sn in mah_df["snap_node"] if int(sn) in node_xy])
    xs, ys = mah_xys[:, 0], mah_xys[:, 1]
    pad = 950.0
    xmin, xmax = float(xs.min()) - pad, float(xs.max()) + pad
    ymin, ymax = float(ys.min()) - pad, float(ys.max()) + pad

    rs_t, cs_t = t_arr.shape
    tr = ctx["transform"]
    x0, y0 = tr.c, tr.f
    x1, y1 = tr.c + cs_t * tr.a, tr.f + rs_t * tr.e
    extent = [min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)]

    eg_sub = edges_gdf.cx[xmin:xmax, ymin:ymax].copy()
    sink_uvs = {eid_to_uv[e] for e in used_sinks if e in eid_to_uv}
    sk_edges = edges_gdf[edges_gdf.apply(lambda r: (int(r["u"]), int(r["v"])) in sink_uvs, axis=1)] if sink_uvs else edges_gdf.iloc[0:0]

    # Kenarların kapanma zamanını önceden hesapla
    eg_sub["close_min"] = eg_sub.apply(lambda r: min(vmap_bi.get((int(r["u"]), int(r["v"])), 1e18), vmap_bi.get((int(r["v"]), int(r["u"])), 1e18)), axis=1)

    pts_A_arr = np.array(pts_A) if pts_A else np.empty((0, 2))
    frames = []
    for tm in sample_times:
        nearest_t = min(ts_sorted, key=lambda t: abs(t - tm))
        cur_pts = fcd_steps[nearest_t]

        fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=130)
        fire_mask = np.where(t_arr <= tm, 1.0, np.nan)
        ax.imshow(fire_mask, extent=extent, origin="upper", cmap="Oranges", vmin=0.2, vmax=1.2, alpha=0.55, zorder=1)
        eg_sub.plot(ax=ax, color="#9a9a9a", linewidth=0.75, alpha=0.8, zorder=2)

        cl_sub = eg_sub[eg_sub["close_min"] <= tm]
        if not cl_sub.empty:
            cl_sub.plot(ax=ax, color="#d62728", linewidth=2.0, zorder=3)

        if not sk_edges.empty:
            sk_edges.plot(ax=ax, color="#1f77b4", linewidth=2.5, zorder=4)
            for g in sk_edges.geometry:
                cx, cy = g.centroid.x, g.centroid.y
                if xmin <= cx <= xmax and ymin <= cy <= ymax:
                    ax.scatter([cx], [cy], marker="*", s=95, color="#1f77b4", edgecolor="white", lw=0.4, zorder=7)

        if len(pts_A_arr) > 0:
            ax.scatter(pts_A_arr[:, 0], pts_A_arr[:, 1], s=13, color="#111111", zorder=6)

        b_pts = [(x, y) for v, (tc_m, x, y) in caught_time.items() if tc_m <= tm]
        if b_pts:
            ba = np.array(b_pts)
            ax.scatter(ba[:, 0], ba[:, 1], s=18, color="#9467bd", edgecolor="white", lw=0.3, zorder=7)

        c_pts = [(x, y) for vid_s, x, y in cur_pts if vid_s not in caught_time]
        if c_pts:
            ca = np.array(c_pts)
            ax.scatter(ca[:, 0], ca[:, 1], s=16, color="#2ca02c", edgecolor="white", lw=0.25, zorder=6)

        n_out = sum(1 for t_a in arr_time.values() if t_a <= tm) + n_C_zero
        n_b_now = len(b_pts)
        n_onroad = len(c_pts)
        n_mahsur = n_A_init + n_dropped + n_b_now

        ax.text(
            0.02, 0.98,
            f"Dakika: {tm:.1f} dk (1 sn = {speed_ratio:.2f} dk)\nÇıkan: {n_out} | Yolda: {n_onroad} | Mahsur (A+B): {n_mahsur}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#444444", alpha=0.9), zorder=10,
        )
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{mah} ({rid}) — t0=45 dk, tohum=48", fontsize=10.5, fontweight="bold")
        fig.text(0.5, 0.015, "Senaryo gösterimi, tahmin değildir; yangın MTT sonucundan çizilmiştir.", ha="center", fontsize=8.2, style="italic")
        plt.tight_layout(rect=[0, 0.04, 1, 0.98])

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    print(f"  GIF kaydedildi: {gif_path.name} ({n_frames} kare, {n_frames/fps:.1f} sn, 1 sn={speed_ratio:.2f} dk)")


def main() -> None:
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")
    ctx = m22.prepare_area_context("buca")
    G, sinks = m27._prepare_graph_and_sinks("buca")
    D = m27._build_simple_digraph(G)
    D_rev = D.reverse(copy=False)
    _, base_paths = nx.multi_source_dijkstra(D_rev, sinks, weight="travel_time_s")
    hdf, _ = m26.build_area_household_routes("buca")
    edges_gdf = gpd.read_file(PROC_DIR / "roads_buca.gpkg", layer="edges").to_crs(5253)
    nodes_gdf = gpd.read_file(PROC_DIR / "roads_buca.gpkg", layer="nodes").to_crs(5253)

    edg_tree = ET.parse(SUMO_DIR / "buca.edg.xml")
    uv_to_eids = {}
    eid_to_uv = {}
    for el in edg_tree.getroot().findall("edge"):
        u, v = int(el.attrib["from"]), int(el.attrib["to"])
        uv_to_eids.setdefault((u, v), []).append(el.attrib["id"])
        eid_to_uv[el.attrib["id"]] = (u, v)
    uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}

    run_and_render(
        "Zafer", "F132", "zafer_F132_t45_s48", 32100,
        ctx, D, D_rev, sinks, base_paths, hdf, edges_gdf, nodes_gdf,
        uv_to_eid, uv_to_eids, eid_to_uv, mat_f, ign_f,
    )
    run_and_render(
        "Yıldızlar", "F232", "yildizlar_F232_t45_s48", 32101,
        ctx, D, D_rev, sinks, base_paths, hdf, edges_gdf, nodes_gdf,
        uv_to_eid, uv_to_eids, eid_to_uv, mat_f, ign_f,
    )


if __name__ == "__main__":
    main()
