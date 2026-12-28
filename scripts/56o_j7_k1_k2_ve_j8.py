"""GOREV 56 (3. kisim) - J7 & J8:
- J7: H4 kosularini (ayni 5 tutusma x 3 t0, k=3.0, LTBJ_P95) K1 ve K2 cikis kurallariyla 5 tohum (42..46)
      tekrarla (4 x 5 x 3 x 2 x 5 = 600 SUMO kosusu, 6 isci).
      Uc kuralin (K0, K1, K2) hepsinde ilk 10'a giren "dayanikli darbogaz" kenarlari yol adi, uzunluk ve koordinatla listele.
      Cikti: outputs/tables/karar_j7_k1k2_darbogaz.csv, outputs/tables/karar_j7_dayanikli_darbogazlar.csv
- J8: Yalnizca _v2 sonuclarini kullanarak karar_ozet_mahalle_v2.csv uret.
      Sutun adi: "yangin baslangicindan uyariya en fazla sure (algilama dahil)" (exact Turkce).
      Sansurlu isaretleri koru (>=90 - 10 = >=80); <=0 veya "esik yok" ise "uyariyla tahliye icin sure kalmiyor".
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
import networkx as nx
import numpy as np
import pandas as pd
import traci
from pyproj import Transformer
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

MAHS = ["Yakaköy", "Zafer", "Kaynaklar", "Yıldızlar"]
K_VAL = 3.0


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


def worker_j7(task: dict) -> dict:
    mah = task["mahalle"]
    ign_id = task["ign_id"]
    kural = task["kural"]
    t0_min = float(task["t0_min"])
    t0_s = t0_min * 60.0
    seed = int(task["seed"])
    port = int(task["port"])
    net_xml = Path(task["net_xml"])
    rou_xml = SUMO_DIR / f"j7_{mah[:2]}_{ign_id}_{kural}_t{int(t0_min)}_s{seed}.rou.xml"

    mah_rows = task["mah_rows"]
    pops = np.array([r[1] for r in mah_rows], dtype=float)
    rng = np.random.default_rng(seed)
    alloc = allocate_vehicles(pops, 2.5, rng)

    sn_options = task["sn_options"]
    sn_is_A = task["sn_is_A"]
    eid_to_close_s = task["eid_to_close_s"]

    r_root = ET.Element("routes")
    ET.SubElement(r_root, "vType", id="car", accel="2.6", decel="4.5", length="4.5", minGap="2.5", maxSpeed="35.0")
    vid = 0
    for (sn, pop_b), nv in zip(mah_rows, alloc):
        if nv <= 0 or sn_is_A[sn]:
            continue
        opts = sn_options.get(sn, [])
        if not opts or len(opts[0][2]) == 0:
            continue
        for _ in range(int(nv)):
            if kural == "K1":
                top3 = [o for o in opts[:3] if len(o[2]) > 0]
                chosen_eids = top3[int(rng.integers(0, len(top3)))][2] if top3 else opts[0][2]
            else:  # K2
                t_min = max(opts[0][1], 1.0)
                elig = [o for o in opts if o[1] <= 1.5 * t_min and len(o[2]) > 0]
                if not elig:
                    chosen_eids = opts[0][2]
                else:
                    w = np.array([1.0 / max(o[1], 1.0) for o in elig], dtype=float)
                    w /= np.sum(w)
                    chosen_eids = elig[int(rng.choice(len(elig), p=w))][2]
            vid += 1
            veh = ET.SubElement(r_root, "vehicle", id=f"v_{vid}", type="car", depart=f"{t0_s:.1f}", departLane="best")
            ET.SubElement(veh, "route", edges=" ".join(chosen_eids))

    ET.ElementTree(r_root).write(rou_xml, encoding="utf-8", xml_declaration=True)
    cs = sorted([(tc, eid) for eid, tc in eid_to_close_s.items()], key=lambda x: x[0])
    cp, cl = 0, set()
    edge_q_vmin: dict[str, float] = {}
    edge_max_q: dict[str, int] = {}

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
                act = traci.vehicle.getIDList()
                if act:
                    qn = {}
                    for v_id in act:
                        if traci.vehicle.getSpeed(v_id) < 0.2:
                            r_id = traci.vehicle.getRoadID(v_id)
                            if r_id and not r_id.startswith(":"):
                                qn[r_id] = qn.get(r_id, 0) + 1
                    for r_id, qc in qn.items():
                        if qc > edge_max_q.get(r_id, 0):
                            edge_max_q[r_id] = qc
                        edge_q_vmin[r_id] = edge_q_vmin.get(r_id, 0.0) + qc * (5.0 / 60.0)
                    if (tn - t0_s) > 3600.0 and all(traci.vehicle.getSpeed(v) < 0.2 for v in act[:10]):
                        break
                elif traci.simulation.getMinExpectedNumber() == 0:
                    break
        finally:
            traci.close()

    rou_xml.unlink(missing_ok=True)
    top10 = sorted(edge_q_vmin.items(), key=lambda x: x[1], reverse=True)[:10]
    return {"mahalle": mah, "kural": kural, "top10": [(e, int(edge_max_q.get(e, 0)), float(q)) for e, q in top10]}


def fmt_uyari_suresi(esik_str: str, esik_num: float, haz_dk: int) -> str:
    if not isinstance(esik_str, str) or "yetersiz" in esik_str or "esik yok" in esik_str or pd.isna(esik_num) or esik_num < 0:
        return "uyarıyla tahliye için süre kalmıyor"
    rem = int(round(esik_num)) - haz_dk
    if rem <= 0:
        return "uyarıyla tahliye için süre kalmıyor"
    if ">=" in esik_str or "≥" in esik_str:
        return f"≥{rem}"
    return f"{rem}"


def build_j8() -> None:
    j23 = pd.read_csv(TAB_DIR / "karar_j2_j3_esikler_v2.csv")
    h4_s = pd.read_csv(TAB_DIR / "karar_h4_sumo_fark_tohumlar.csv")
    ort = pd.read_csv(TAB_DIR / "karar_j3_ortak_kume_esikler_v2.csv")
    ort_map = {(r["mahalle"], r["k"], r["ruzgar"]): r["ortak_esik_ab_5pct"] for _, r in ort.iterrows()}

    # J5: AB > 0 kosularindan SUMO - 4.8 istatistikleri
    j5_map = {}
    for mah in MAHS:
        sub = h4_s[(h4_s["mahalle"] == mah) & ((h4_s["AB_nufus_pct"] > 0) | (h4_s["ff48_ab_nufus_pct"] > 0))]
        if len(sub):
            d = sub["fark_sumo_eksi_48_pp"]
            j5_map[mah] = (
                int(len(sub)), float(d.min()), float(d.median()), float(d.max()), float(np.percentile(d.abs(), 90))
            )
        else:
            j5_map[mah] = (0, np.nan, np.nan, np.nan, np.nan)

    rows = []
    for _, r in j23.iterrows():
        mah, k_val, wsrc = r["mahalle"], r["k"], r["ruzgar"]
        e_str = str(r["esik_ab_5pct"]).replace(">=", "≥").replace("esik yok", "eşik yok").replace("sagdan sansurlu", "sağdan sansürlü")
        e_num = float(r["esik_ab_5pct_num"]) if pd.notna(r["esik_ab_5pct_num"]) else float("nan")
        ci_str = f"[{int(r['ci90_lo'])}–{int(r['ci90_hi'])}]" if pd.notna(r["ci90_lo"]) else "—"
        if pd.notna(r["boot_esik_yok_pct"]) and r["boot_esik_yok_pct"] > 0:
            ci_str += f" (eşik yok: %{r['boot_esik_yok_pct']:.1f})"

        j5_n, j5_min, j5_med, j5_max, j5_p90abs = j5_map[mah] if (k_val == 3.0 and wsrc == "LTBJ_P95") else (np.nan, np.nan, np.nan, np.nan, np.nan)

        rows.append({
            "mahalle": mah, "k": k_val, "ruzgar": wsrc,
            "n_toplam_nokta": int(r["n_toplam_nokta"]), "n_tehdit": int(r["n_tehdit"]),
            "kosullu_esik_t0_5pct": e_str,
            "ci90_ga_dk": ci_str,
            "ortak_kume_k45_esik": str(ort_map.get((mah, k_val, wsrc), "—")).replace(">=", "≥").replace("esik yok", "eşik yok"),
            "yangın başlangıcından uyarıya en fazla süre (algılama dahil) [t_haz=10 dk]": fmt_uyari_suresi(e_str, e_num, 10),
            "yangın başlangıcından uyarıya en fazla süre (algılama dahil) [t_haz=15 dk]": fmt_uyari_suresi(e_str, e_num, 15),
            "hazirlik_kaynagi": "Siam ve ark. (ort. 8.3 dk, %83 <= 15 dk)",
            "algilama_gecikmesi_kaynagi": "kaynak yok",
            "t45_kosullu_p90_ab_pct": round(float(r["t45_kosullu_p90_ab_pct"]), 2) if pd.notna(r["t45_kosullu_p90_ab_pct"]) else np.nan,
            "sumo_fark_ab_gt0_n": j5_n,
            "sumo_fark_min_pp": round(j5_min, 2) if pd.notna(j5_min) else np.nan,
            "sumo_fark_medyan_pp": round(j5_med, 2) if pd.notna(j5_med) else np.nan,
            "sumo_fark_maks_pp": round(j5_max, 2) if pd.notna(j5_max) else np.nan,
            "sumo_fark_mutlak_p90_pp": round(j5_p90abs, 2) if pd.notna(j5_p90abs) else np.nan,
        })

    out_csv = TAB_DIR / "karar_ozet_mahalle_v2.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")


def main() -> None:
    t0_w = time.perf_counter()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] J7 hazirlaniyor (600 SUMO kosusu: K1 & K2 x 5 tohum)...", flush=True)

    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    h4_s = pd.read_csv(TAB_DIR / "karar_h4_sumo_fark_tohumlar.csv")
    pts_all = pd.read_csv(TAB_DIR / "karar_g2_noktalar.csv")

    area_cache = {}
    for area in ["bornova_yakakoy", "buca"]:
        ctx = m22.prepare_area_context(area)
        G, sinks = m27._prepare_graph_and_sinks(area)
        D = m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        hdf, _ = m26.build_area_household_routes(area)
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eids, eid_to_uv = {}, {}
        for el in edg_tree.getroot().findall("edge"):
            u, v = int(el.attrib["from"]), int(el.attrib["to"])
            uv_to_eids.setdefault((u, v), []).append(el.attrib["id"])
            eid_to_uv[el.attrib["id"]] = (u, v)
        uv_to_eid = {k: v[0] for k, v in uv_to_eids.items()}
        edges_gdf = gpd.read_file(PROC_DIR / f"roads_{area}.gpkg", layer="edges").to_crs(5253)
        # Precompute free-flow distance/paths from EACH sink node (for K1/K2 options!)
        sink_dists_base = {sk: nx.single_source_dijkstra(D_rev, sk, weight="travel_time_s") for sk in sinks}
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "hdf": hdf,
            "uv_to_eid": uv_to_eid, "uv_to_eids": uv_to_eids, "eid_to_uv": eid_to_uv,
            "edges_gdf": edges_gdf, "net_xml": SUMO_DIR / f"{area}.net.xml",
            "sink_dists_base": sink_dists_base,
        }

    tasks = []
    for mah in MAHS:
        sub_h4 = h4_s[h4_s["mahalle"] == mah]
        igns = sorted(sub_h4["ign_id"].unique().tolist())
        t0s = sorted(sub_h4["t0_min"].unique().tolist())
        area = "bornova_yakakoy" if mah == "Yakaköy" else "buca"
        ac = area_cache[area]
        ctx = ac["ctx"]
        rs, cs = ctx["shape"]
        mah_df = ac["hdf"][ac["hdf"]["mahalle"] == mah].copy().reset_index(drop=True)
        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in mah_df.itertuples(index=False)]
        unique_sns = sorted(set(r[0] for r in mah_rows))
        egress_dusuk = [x for x in ctx["egress_pix"]["dusuk"] if x[6]]

        rcfg = mat_f[
            (mat_f["mahalle"] == mah) & (mat_f["period"] == "Gunduz")
            & (mat_f["wind_source"] == "LTBJ_P95") & (mat_f["fuel_set"] == "dusuk")
            & (mat_f["moisture_level"] == "tipik")
        ].iloc[0].to_dict()
        rcfg["forest_waf"] = 1.00
        csr_g, _, _, _, _ = m22.build_spread_and_csr_graph(ctx, rcfg)

        for ign_id in igns:
            pr = pts_all[(pts_all["mahalle"] == mah) & (pts_all["ign_id"] == ign_id)].iloc[0]
            ign = int(pr["row"]) * cs + int(pr["col"])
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

            for t0_v in t0s:
                cl_t0 = {uv for uv, vt in vbi.items() if vt <= t0_v and ac["D"].has_edge(uv[0], uv[1])}
                Dr = ac["D_rev"].copy()
                for u, v in cl_t0:
                    if Dr.has_edge(v, u):
                        Dr.remove_edge(v, u)

                # Each sink's open-graph paths
                sink_open = {sk: nx.single_source_dijkstra(Dr, sk, weight="travel_time_s") for sk in ac["sinks"]}
                sn_options = {}
                sn_is_A = {}
                for sn in unique_sns:
                    opts = []
                    for sk in ac["sinks"]:
                        d_s, p_s = sink_open[sk]
                        if sn in d_s:
                            p = p_s[sn]
                            eids = [ac["uv_to_eid"][(a, b)] for a, b in zip(reversed(p[1:]), reversed(p[:-1])) if (a, b) in ac["uv_to_eid"]]
                            opts.append((sk, float(d_s[sn]), eids))
                    opts.sort(key=lambda x: x[1])
                    sn_options[sn] = opts
                    is_A = (len(opts) == 0)
                    if not is_A and opts[0][2]:
                        if e2c.get(opts[0][2][0], 1e18) <= t0_v * 60.0:
                            is_A = True
                    sn_is_A[sn] = is_A

                for kural in ["K1", "K2"]:
                    for seed in range(42, 47):
                        tasks.append({
                            "mahalle": mah, "ign_id": ign_id, "kural": kural, "t0_min": float(t0_v),
                            "seed": seed, "port": 38000 + (len(tasks) % 1000),
                            "net_xml": str(ac["net_xml"]), "mah_rows": mah_rows,
                            "sn_options": sn_options, "sn_is_A": sn_is_A, "eid_to_close_s": e2c,
                        })

    print(f"[{datetime.now().strftime('%H:%M:%S')}] J7: {len(tasks)} SUMO kosusu (6 isci)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        res_all = list(ex.map(worker_j7, tasks))

    # Top-10 per (mahalle, kural)
    k0_df = pd.read_csv(TAB_DIR / "karar_darbogaz_kenarlar.csv")
    bn_rows = []
    rob_rows = []
    tr_to_4326 = Transformer.from_crs("EPSG:5253", "EPSG:4326", always_xy=True)

    for mah in MAHS:
        area = "bornova_yakakoy" if mah == "Yakaköy" else "buca"
        ac = area_cache[area]
        egdf = ac["edges_gdf"]
        k0_set = set(k0_df[k0_df["mahalle"] == mah]["eid"].astype(str))
        sets = {"K0": k0_set}
        for kural in ["K1", "K2"]:
            sub_r = [r for r in res_all if r["mahalle"] == mah and r["kural"] == kural]
            freq, qvm_d, mq_d = {}, {}, {}
            for r in sub_r:
                for e, mq, qvm in r["top10"]:
                    freq[e] = freq.get(e, 0) + 1
                    qvm_d.setdefault(e, []).append(qvm)
                    mq_d.setdefault(e, []).append(mq)
            top10 = sorted(freq.items(), key=lambda x: (x[1], float(np.median(qvm_d[x[0]]))), reverse=True)[:10]
            sets[kural] = set(e for e, _ in top10)
            for rk, (e, cnt) in enumerate(top10, start=1):
                bn_rows.append({"mahalle": mah, "kural": kural, "sira": rk, "eid": e, "ilk10_kosu": cnt, "maks_kuyruk_med": float(np.median(mq_d[e])), "kuyruk_arac_dk_med": float(np.median(qvm_d[e]))})

        robust = sorted(sets["K0"] & sets["K1"] & sets["K2"])
        for e in robust:
            name_s, len_m, cx, cy, lon, lat = "isimsiz", np.nan, np.nan, np.nan, np.nan, np.nan
            if e in ac["eid_to_uv"]:
                u, v = ac["eid_to_uv"][e]
                eg = egdf[((egdf["u"] == u) & (egdf["v"] == v)) | ((egdf["u"] == v) & (egdf["v"] == u))]
                if len(eg):
                    row0 = eg.iloc[0]
                    name_s = str(row0["name"]) if pd.notna(row0.get("name")) else "isimsiz"
                    len_m = float(row0.geometry.length)
                    c = row0.geometry.centroid
                    cx, cy = float(c.x), float(c.y)
                    lon, lat = tr_to_4326.transform(cx, cy)
            rob_rows.append({
                "mahalle": mah, "eid": e, "yol_adi": name_s, "uzunluk_m": round(len_m, 1) if pd.notna(len_m) else np.nan,
                "x_5253": round(cx, 1) if pd.notna(cx) else np.nan, "y_5253": round(cy, 1) if pd.notna(cy) else np.nan,
                "lon": round(lon, 5) if pd.notna(lon) else np.nan, "lat": round(lat, 5) if pd.notna(lat) else np.nan,
            })

    pd.DataFrame(bn_rows).to_csv(TAB_DIR / "karar_j7_k1k2_darbogaz.csv", index=False)
    df_rob = pd.DataFrame(rob_rows)
    df_rob.to_csv(TAB_DIR / "karar_j7_dayanikli_darbogazlar.csv", index=False)
    print(f"\n=== J7 DAYANIKLI DARBOGAZLAR (K0 & K1 & K2 ilk 10, sure={time.perf_counter()-t0_w:.1f}s) ===")
    print(df_rob.to_string(index=False))

    build_j8()


if __name__ == "__main__":
    main()
