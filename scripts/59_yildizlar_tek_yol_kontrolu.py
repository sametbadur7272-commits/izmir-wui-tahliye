"""Yıldızlar paftasındaki ana bulgunun bağımsız kontrolü: kaç kişi arabayla yalnızca tek yoldan çıkabiliyor?

Yol ağındaki köprü kenarlar (kapanınca ağı ikiye bölen yollar) çıkarılır. En büyük parça ana ağdır. En yakın yolu
ana ağın dışında kalan bina "tek yola bağlı" sayılır. Nüfus iki yolla dağıtılır: binalara eşit ve kat alanına göre.

Bu betik paftayı çizen özgün betik değildir; bulguyu ham yol ve bina verisinden yeniden hesaplar.
Çalıştırma: python scripts/59_yildizlar_tek_yol_kontrolu.py [veri_klasoru]
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely import wkt
from shapely.geometry import LineString
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parent.parent
ALANLAR = {"buca": ["Yıldızlar", "Kaynaklar", "Zafer"], "bornova_yakakoy": ["Yakaköy"]}
PAFTA = {"Yıldızlar": 77, "Yakaköy": 38, "Kaynaklar": 21, "Zafer": 17}


def yollar(dosya: Path) -> dict:
    """Yön ayrımı olmadan tekil yol kenarları: (düğüm1, düğüm2, uzunluk) -> geometri."""
    m = nx.read_graphml(dosya)
    e = {}
    for u, v, d in m.edges(data=True):
        k = (min(u, v), max(u, v), round(float(d["length"]), 1))
        if u == v or k in e:
            continue
        e[k] = wkt.loads(d["geometry"]) if "geometry" in d else LineString(
            [(float(m.nodes[n]["x"]), float(m.nodes[n]["y"])) for n in (u, v)])
    return e


def ana_ag(kenarlar) -> set:
    """Köprüler çıkarıldıktan sonra kalan en büyük parça: her noktasının en az iki ayrı çıkışı var."""
    g = nx.Graph()
    for u, v, _ in kenarlar:
        g.add_edge(u, v, n=g[u][v]["n"] + 1 if g.has_edge(u, v) else 1)
    g.remove_edges_from([(u, v) for u, v in nx.bridges(g) if g[u][v]["n"] == 1])
    return max(nx.connected_components(g), key=len)


def main(veri: Path) -> pd.DataFrame:
    satir = []
    for alan, mahalleler in ALANLAR.items():
        e = yollar(veri / f"roads_{alan}.graphml")
        k, ana = list(e), ana_ag(e)
        b = gpd.read_file(veri / f"buildings_{alan}.gpkg")
        b = b[b.eligible_pop.fillna(False).astype(bool)]
        en_yakin = STRtree([e[x] for x in k]).nearest(b.geometry.centroid.values)
        b["tek"] = np.array([not (k[i][0] in ana and k[i][1] in ana) for i in en_yakin])
        for m in mahalleler:
            q = b[b.neighborhood == m]
            es, al = q.pop_eq_bina[q.tek].sum(), q.pop_area_bina[q.tek].sum()
            satir.append({"mahalle": m, "nufus": round(q.pop_eq_bina.sum()), "bina": len(q), "tek_yol_bina": int(q.tek.sum()),
                          "kisi_esit": round(es), "kisi_kat_alani": round(al), "pay_esit_%": round(100 * es / q.pop_eq_bina.sum()),
                          "pay_kat_alani_%": round(100 * al / q.pop_area_bina.sum()), "paftadaki_%": PAFTA[m]})
    return pd.DataFrame(satir)


if __name__ == "__main__":
    t = main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "processed")
    print(t.to_string(index=False))
    cikti = ROOT / "outputs" / "tables"
    cikti.mkdir(parents=True, exist_ok=True)
    t.to_csv(cikti / "yildizlar_tek_yol_kontrolu.csv", index=False)
