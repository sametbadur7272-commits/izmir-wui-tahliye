"""GOREV 58 (4. kisim) - M3 (_s2, dinamik cikis degisimi, (i) hemen ogrenme):
L2'nin 8 kosusunu (F086, F132, F360, F232; k=1.5, tohum=48, t0=15 ve 45) (i) kuralıyla yenile.
Cikti: outputs/sim_paketi_s2.zip (<= 25 MB).
Her FCD CSV dosyasinda arac icin `sonuc` sutunu ekli: cikti / B / dusen / mahsur.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROC_DIR = ROOT / "data" / "processed"
SUMO_DIR = PROC_DIR / "sumo"
TAB_DIR = ROOT / "outputs" / "tables"
OUT_DIR = TAB_DIR / "g58_4_s2"
PACK_DIR = OUT_DIR / "sim_paketi_s2_tmp"
PACK_DIR.mkdir(parents=True, exist_ok=True)
ZIP_PATH = ROOT / "outputs" / "sim_paketi_s2.zip"

_spec58h = importlib.util.spec_from_file_location("m58h", ROOT / "scripts" / "58h_m1_m2_s2.py")
m58h = importlib.util.module_from_spec(_spec58h)
assert _spec58h.loader is not None
_spec58h.loader.exec_module(m58h)

RUNS = [
    ("Yakaköy", "F086"),
    ("Zafer", "F132"),
    ("Kaynaklar", "F360"),
    ("Yıldızlar", "F232"),
]
T0_LIST = [15.0, 45.0]
K_VAL = 1.5
SEED = 48


def fcd_xml_to_csv(fcd_xml: Path, out_csv: Path, t0_s: float, net_offset: tuple[float, float], tr_4326: Transformer, outcomes: dict) -> int:
    caught_set = set(outcomes["caught"])
    mahsur_set = set(outcomes["mahsur"])
    arrived_set = set(outcomes["arrived"])

    def get_sonuc(vid: str) -> str:
        if vid in arrived_set:
            return "cikti"
        if vid in caught_set:
            return "B"
        if vid in mahsur_set:
            return "mahsur"
        return "dusen"

    ox, oy = net_offset
    rows = []
    for event, elem in ET.iterparse(str(fcd_xml), events=("end",)):
        if elem.tag == "timestep":
            ts = float(elem.attrib["time"])
            min_t0 = round((ts - t0_s) / 60.0, 3)
            for v in elem.findall("vehicle"):
                vid = v.attrib["id"]
                x = float(v.attrib["x"]) - ox
                y = float(v.attrib["y"]) - oy
                lon, lat = tr_4326.transform(x, y)
                rows.append((
                    round(ts, 1), min_t0, vid,
                    round(x, 1), round(y, 1),
                    round(lon, 5), round(lat, 5),
                    round(float(v.attrib.get("speed", "0")), 2),
                    v.attrib.get("lane", "").rsplit("_", 1)[0],
                    get_sonuc(vid),
                ))
            elem.clear()
    df = pd.DataFrame(rows, columns=[
        "time_s", "min_from_t0", "vehicle_id",
        "x_5253", "y_5253", "lon", "lat", "speed_ms", "edge_id", "sonuc",
    ])
    df.to_csv(out_csv, index=False)
    return len(df)


def main() -> None:
    t0_wall = time.perf_counter()
    mat_f = pd.read_csv(TAB_DIR / "mtt_kosu_matrisi_f.csv")
    ign_f = pd.read_csv(TAB_DIR / "atesleme_s5_esit_f.csv").set_index("point_id")
    tr_4326 = Transformer.from_crs("EPSG:5253", "EPSG:4326", always_xy=True)

    area_cache = {}
    for area in ["bornova_yakakoy", "buca"]:
        ctx = m58h.m22.prepare_area_context(area)
        G, sinks = m58h.m27._prepare_graph_and_sinks(area)
        D = m58h.m27._build_simple_digraph(G)
        D_rev = D.reverse(copy=False)
        hdf, _ = m58h.m26.build_area_household_routes(area)
        edg_tree = ET.parse(SUMO_DIR / f"{area}.edg.xml")
        uv_to_eids, eid_to_uv = {}, {}
        for el in edg_tree.getroot().findall("edge"):
            u, v = int(el.attrib["from"]), int(el.attrib["to"])
            eid = el.attrib["id"]
            uv_to_eids.setdefault((u, v), []).append(eid)
            eid_to_uv[eid] = (u, v)
        net_root = ET.parse(SUMO_DIR / f"{area}.net.xml").getroot()
        loc = net_root.find("location")
        ox, oy = [float(x) for x in loc.attrib["netOffset"].split(",")] if loc is not None else (0.0, 0.0)
        eid_len = {}
        for el in net_root.findall("edge"):
            eid = el.attrib["id"]
            if eid.startswith(":"):
                continue
            lanes = el.findall("lane")
            if lanes:
                eid_len[eid] = float(lanes[0].attrib.get("length", "0.0"))
        area_cache[area] = {
            "ctx": ctx, "D": D, "D_rev": D_rev, "sinks": sinks, "hdf": hdf,
            "uv_to_eid": {k: v[0] for k, v in uv_to_eids.items()},
            "uv_to_eids": uv_to_eids, "eid_to_uv": eid_to_uv, "eid_len": eid_len,
            "net_xml": SUMO_DIR / f"{area}.net.xml", "net_offset": (ox, oy),
        }

    sum_rows = []
    pack_files = []
    port = 49400
    for mah, rid in RUNS:
        rdict = mat_f[mat_f["run_id"] == rid].iloc[0].to_dict()
        area = str(rdict["area"])
        ac = area_cache[area]
        rcfg = dict(rdict)
        rcfg["forest_waf"] = 1.00
        csr_g, _, _, _, _ = m58h.m22.build_spread_and_csr_graph(ac["ctx"], rcfg)
        rs, cs = ac["ctx"]["shape"]
        ir = ign_f.loc[rdict["point_id"]]
        t_arr = dijkstra(csgraph=csr_g, directed=True, indices=[int(ir["row"]) * cs + int(ir["col"])], min_only=True).reshape((rs, cs)) / K_VAL
        vm = {}
        for u, v, _, _, _, _, ig, bufs in ac["ctx"]["egress_pix"][rdict["fuel_set"]]:
            if not ig:
                continue
            v30, _ = m58h.m22._min_arrival_horizon(t_arr, bufs[30.0], 720.0)
            if math.isfinite(v30):
                vm[(int(u), int(v))] = min(vm.get((int(u), int(v)), 1e18), v30)
        vbi = dict(vm)
        for (u, v), vt in list(vm.items()):
            if ac["D"].has_edge(v, u):
                vbi[(v, u)] = min(vbi.get((v, u), 1e18), vt)
        e2c = {}
        for (u, v), vt in vm.items():
            for a, b in [(u, v), (v, u)]:
                for eid in ac["uv_to_eids"].get((a, b), []):
                    e2c[eid] = min(e2c.get(eid, 1e18), vt * 60.0)

        # Kapanan kenarlar CSV
        cl_csv = PACK_DIR / f"kapanan_kenarlar_{rid}.csv"
        pd.DataFrame([
            {"edge_id": eid, "kapanma_s": round(tc, 2), "kapanma_dk": round(tc / 60.0, 3)}
            for eid, tc in sorted(e2c.items(), key=lambda x: x[1])
        ]).to_csv(cl_csv, index=False)
        pack_files.append(cl_csv)

        mah_rows = [(int(r.snap_node), float(r.pop_area_bina)) for r in ac["hdf"][ac["hdf"]["mahalle"] == mah].itertuples(index=False)]

        for t0_min in T0_LIST:
            sn_options, sn_is_A = m58h.prep_options(ac, mah_rows, vbi, e2c, t0_min)
            fcd_xml = PACK_DIR / f"tmp_fcd_{rid}_t{int(t0_min)}.xml"
            fcd_csv = PACK_DIR / f"fcd_{rid}_t{int(t0_min)}_s48_s2.csv"
            port += 1
            res = m58h.run_dynamic_sink_sim(
                mah, rid, K_VAL, "i_hemen", ac, mah_rows, sn_options, sn_is_A, e2c, port,
                t0_min=t0_min, seed=SEED, fcd_path=fcd_xml, fcd_period=2.0,
            )
            n_fcd = fcd_xml_to_csv(fcd_xml, fcd_csv, t0_min * 60.0, ac["net_offset"], tr_4326, res["_outcomes"])
            fcd_xml.unlink(missing_ok=True)
            pack_files.append(fcd_csv)
            rc = {k: v for k, v in res.items() if k != "_outcomes"}
            rc["fcd_satir"] = n_fcd
            sum_rows.append(rc)
            print(f"[{mah} {rid} t0={int(t0_min)}] A={rc['A_init']} dusen={rc['dusen']} B={rc['B']} mahsur={rc['mahsur']} cikan={rc['cikan']} C0={rc['C_zero']} tot={rc['toplam']} t95={rc['t95_cikis_dk']:.2f} maxQ={rc['maks_kuyruk']} degisen={rc['cikis_degistiren_arac']} nr={rc['no_route_uyarisi_arac']} coll={rc['carpisma']} tele={rc['isinlanma']} fcd={n_fcd}", flush=True)

    df_sum = pd.DataFrame(sum_rows)
    oz_csv = PACK_DIR / "sinif_sayilari_ve_ozet_s2.csv"
    df_sum.to_csv(oz_csv, index=False)
    pack_files.append(oz_csv)

    okubeni = PACK_DIR / "OKUBENI.md"
    okubeni.write_text(
        "# Simülasyon Paketi `_s2` (Dinamik Çıkış Değişimi, Kural i)\n\n"
        "- Ayarlar: `--step-length 1.0`, `--collision.action warn`, `k = 1.5`, `tohum = 48`, `t0 = 15` ve `45 dk`, FCD örnekleme `2 sn`.\n"
        "- Dinamik çıkış kuralı `(i)`: Aracın hedef çıkışı veya kalan rotası kapandığında, o anki açık yol ağı üzerinde **mevcut çıkış kümesindeki** en yakın açık ve ulaşılabilir çıkışa anında yönlendirilir.\n"
        "- Hiçbir açık çıkışa ulaşamayan araç `mahsur` sayılır (`B`'den ayrı), yolu tıkamamak için kaldırılır. Kapanan kenar üzerindeki araç `B` sayılır.\n"
        "- FCD dosyalarında her satırda `sonuc` sütunu vardır: `cikti`, `B`, `dusen`, `mahsur`.\n"
        "- Koordinatlar: `EPSG:5253` (`x_5253, y_5253`) ve `WGS84` (`lon, lat`).\n",
        encoding="utf-8",
    )
    pack_files.append(okubeni)

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(pack_files):
            zf.write(p, arcname=p.name)

    sz_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"\nZIP: {ZIP_PATH} ({sz_mb:.2f} MB)")
    print(df_sum[["mahalle", "run_id", "t0_min", "A_init", "dusen", "B", "mahsur", "cikan", "C_zero", "toplam", "t95_cikis_dk", "maks_kuyruk", "cikis_degistiren_arac", "no_route_uyarisi_arac"]].round(2).to_string(index=False))
    print(f"\nTOPLAM SURE: {time.perf_counter() - t0_wall:.1f}s")


if __name__ == "__main__":
    main()
