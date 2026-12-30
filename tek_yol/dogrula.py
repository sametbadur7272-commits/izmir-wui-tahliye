# Bağımsız iki denetim: (1) PostGIS + pgRouting, (2) OSMnx. Ana tarama ile aynı bina sayılarını veriyor mu?
# python dogrula.py <veri_klasörü> <osm.pbf> <postgres_bağlantı> B G D K
import os, sys, subprocess, tempfile, json
import numpy as np, pandas as pd, shapely, networkx as nx, osmium, osmnx as ox
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tarama, ege_tara as E

veri, pbf, baglanti = sys.argv[1:4]; alan = tuple(map(float, sys.argv[4:8])); w, s, e, n = alan
Y = E.yollar_oku(veri, w, s, e, n); bx, _ = E.binalar_oku(veri, w, s, e, n)
G, XY = tarama.ag_kur(Y, E.tr, alan)
def cift(g):
    for r in list(g['DIS']) if 'DIS' in g else []: nx.add_path(g, [r, ('DIS2', r), 'DIS'])
cift(G)
D, *_ = tarama.tara(G, XY, bx, [], E.CRS, ayrinti=True)
ana = {shapely.LineString(r.giris_hat).centroid.coords[0]: r.bina for r in D.itertuples()}
print('ana tarama: küme', len(D), 'yapı', int(D.bina.sum()))

# 1) PostGIS / pgRouting
dugum = {}
def no(u): return dugum.setdefault(u, len(dugum) + 1)
tmp = tempfile.mkdtemp()
with open(f'{tmp}/yol.tsv', 'w') as f:
    for i, (u, v, d) in enumerate(((u, v, d) for u, v, d in G.edges(data=True) if 'geom' in d), 1):
        g = d['geom']
        if g.coords[0] != XY[u]: u, v = v, u
        f.write(f"{i}\t{no(u)}\t{no(v)}\t\t{d['sinif']}\tSRID=32635;{g.wkt}\n")
    son = i
with open(f'{tmp}/bina.tsv', 'w') as f:
    for i, (x, y) in enumerate(bx, 1): f.write(f'{i}\tSRID=32635;POINT({x} {y})\n')
with open(f'{tmp}/cikis.tsv', 'w') as f:
    for u in [r for r in (G['DIS'] if 'DIS' in G else []) if not (isinstance(r, tuple) and r[0] == 'DIS2')]: f.write(f'{no(u)}\n')
sql = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tarama_postgis.sql'), encoding='utf-8').read()
kur = ('CREATE EXTENSION IF NOT EXISTS postgis; CREATE EXTENSION IF NOT EXISTS pgrouting;\n'
       'DROP TABLE IF EXISTS yol, bina, cikis, kenar, kopru, guvenli, giris, parca, cep;\n'
       'CREATE TABLE yol(id bigint primary key, kaynak bigint, hedef bigint, ad text, sinif text, geom geometry(LineString,32635));\n'
       'CREATE TABLE bina(id bigint primary key, geom geometry(Point,32635));\nCREATE TABLE cikis(dugum bigint);\n'
       f"\\copy yol from '{tmp}/yol.tsv'\n\\copy bina from '{tmp}/bina.tsv'\n\\copy cikis from '{tmp}/cikis.tsv'\n"
       'CREATE INDEX ON yol USING gist(geom);\n') + sql + '\nCOPY (SELECT ST_X(ST_Centroid(geom)), ST_Y(ST_Centroid(geom)), bina FROM cep) TO STDOUT;\n'
open(f'{tmp}/calis.sql', 'w').write(kur)
r = subprocess.run(['psql', baglanti, '-q', '-v', 'ON_ERROR_STOP=1', '-f', f'{tmp}/calis.sql'], capture_output=True, text=True, check=True)
pg = [tuple(map(float, l.split('\t'))) for l in r.stdout.splitlines() if l.count('\t') == 2 and l[0].isdigit()]
def karsilastir(ad, baska):
    K = list(ana); from scipy.spatial import cKDTree
    T = cKDTree(np.array([(a, b) for a, b, _ in baska])); ayni = yakin = 0
    for c in K:
        d, j = T.query(c)
        if d < 2:
            ayni += baska[j][2] == ana[c]; yakin += abs(baska[j][2] - ana[c]) <= max(2, .05 * ana[c])
    print(f'{ad}: küme {len(baska)}; ana taramanın {len(K)} kümesinden {ayni} tanesi birebir aynı sayıda, {yakin} tanesi %5 içinde')
karsilastir('pgRouting', pg)

# 1b) veri farkı mı, yöntem farkı mı: aynı pbf, kendi okuyucumuz
yo, _, _ = tarama.pbf_oku(pbf, alan)
Gp, XYp = tarama.ag_kur(yo, E.tr, alan); cift(Gp)
Dp, *_ = tarama.tara(Gp, XYp, bx, [], E.CRS, ayrinti=True)
pbfk = [(*shapely.LineString(r.giris_hat).centroid.coords[0], r.bina) for r in Dp.itertuples()]
karsilastir('Aynı pbf, kendi okuyucumuz', pbfk)

# 2) OSMnx: aynı alanın yollarını pbf'den kesip bağımsız ağ kur
osm = f'{tmp}/alan.osm'
class Kes(osmium.SimpleHandler):
    def __init__(s2): super().__init__(); s2.yol = []; s2.n = {}
    def way(s2, wy):
        h = wy.tags.get('highway')
        if h not in tarama.ARAC or wy.tags.get('access') in ('private', 'no'): return
        try: p = [(nd.ref, nd.lon, nd.lat) for nd in wy.nodes]
        except osmium.InvalidLocationError: return
        if len(p) > 1 and any(w <= x <= e and s <= y <= n for _, x, y in p):
            s2.yol.append((wy.id, h, [a[0] for a in p])); s2.n.update({a[0]: (a[1], a[2]) for a in p})
k = Kes(); k.apply_file(pbf, locations=True, idx='flex_mem')
with open(osm, 'w') as f:
    f.write('<?xml version="1.0"?><osm version="0.6">')
    for i, (x, y) in k.n.items(): f.write(f'<node id="{i}" lat="{y}" lon="{x}"/>')
    for i, h, nd in k.yol: f.write(f'<way id="{i}">' + ''.join(f'<nd ref="{a}"/>' for a in nd) + f'<tag k="highway" v="{h}"/></way>')
    f.write('</osm>')
M = ox.graph_from_xml(osm, simplify=True, retain_all=True, bidirectional=True)
U = nx.Graph(ox.convert.to_undirected(M))
print('OSMnx ağı: düğüm', U.number_of_nodes(), 'kenar', U.number_of_edges())
M2 = ox.project_graph(M, to_crs=E.CRS)
Yx = []
for no_, (u, v, d) in enumerate(ox.convert.to_undirected(M2).edges(data=True)):
    g = d.get('geometry') or shapely.LineString([(M2.nodes[u]['x'], M2.nodes[u]['y']), (M2.nodes[v]['x'], M2.nodes[v]['y'])])
    c = list(g.coords); a, b = (u, v) if np.hypot(c[0][0] - M2.nodes[u]['x'], c[0][1] - M2.nodes[u]['y']) < 1 else (v, u)
    h = d['highway'] if isinstance(d['highway'], str) else d['highway'][0]
    Yx.append(dict(p=[(a, *c[0])] + [(('ara', no_, i), *q) for i, q in enumerate(c[1:-1])] + [(b, *c[-1])], sinif=h, ad='', en=np.nan))
# koordinatlar zaten metre; dış çıkış düğümleri için ana tarama ile aynı kural
Gx, XYx = tarama.ag_kur(Yx, lambda x, y: (x, y), None)
sinir = shapely.box(w, s, e, n)
for y in Yx:
    if y['sinif'].split('_')[0] not in tarama.ANA: continue
    for r_, x, z in (y['p'][0], y['p'][-1]):
        lo, la = E.ters(x, z)
        if not shapely.contains_xy(sinir, lo, la) and r_ in Gx: Gx.add_edge(r_, 'DIS')
cift(Gx)
Dx, *_ = tarama.tara(Gx, XYx, bx, [], E.CRS, ayrinti=True)
karsilastir('OSMnx', [(*shapely.LineString(r.giris_hat).centroid.coords[0], r.bina) for r in Dx.itertuples()])

ana = {(a, b): c for a, b, c in pbfk}
karsilastir('OSMnx (aynı pbf sonucuna karşı)', [(*shapely.LineString(r.giris_hat).centroid.coords[0], r.bina) for r in Dx.itertuples()])
