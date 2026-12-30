#!/usr/bin/env python3
"""Tek yola bağlı yerleşimleri tarar ve öncelik sırasına koyar.

Girdi : OpenStreetMap .osm.pbf dosyası (ör. turkey-latest.osm.pbf) ve alan sınırı (batı güney doğu kuzey)
Çıktı : cepler.csv, cepler.geojson, yerlesim_ozeti.csv, altlik.gpkg (rapor.py bunları okur)

Örnek : python tarama.py turkey-latest.osm.pbf --alan 26.1 37.8 28.6 39.4 --cikti izmir_tarama
        --dem Copernicus_DEM.tif --orman ESA_WorldCover.tif --yanan effis.geojson

Kurulum: pip install osmium geopandas networkx rasterio scipy shapely pyproj pandas

Ne yapar?
 1. Araç yollarını ve binaları okur.
 2. Her binayı en yakın yola bağlar (varsayılan en çok 300 m).
 3. Kapanınca arkasındaki binaları dışarıdan koparan yolları bulur (ağ kuramında "köprü" kenar).
 4. Aynı tek yola bağlı binaları bir "cep" sayar.
 5. Her cep için en kısa ikinci bağlantıyı arar (kuş uçuşu, en çok 450 m;
    kapanan yere 75 m'den yakın geçen sayılmaz). 'inis' sütunu öbür ucun açık yolda mı yoksa
    başka bir cepte mi olduğunu söyler. Bu bir yol önerisi değil, bakılacak ilk yerdir.
 6. Orman yakınlığı, eğim, rüzgâr yönü ve yanan alanı ekler, sıraya koyar.
Kişi sayısı üretmez, BİNA sayar. Hane için muhtarlık ya da TÜİK verisi gerekir.
"""
import argparse, math, re, shapely
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, networkx as nx
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPoint, Point
from shapely.strtree import STRtree

ARAC = {'motorway','motorway_link','trunk','trunk_link','primary','primary_link','secondary','secondary_link',
        'tertiary','tertiary_link','unclassified','residential','living_street','service','road'}
ANA = {'motorway','trunk','primary','secondary','tertiary'}
YER = {'village','hamlet','neighbourhood','suburb','quarter','town','isolated_dwelling'}

def pbf_oku(yol, alan):
    """Yolları, bina merkezlerini ve yer adlarını okur."""
    import osmium
    b, g, d, k = alan
    yollar, binalar, yerler = [], [], []
    ic = lambda x, y: b <= x <= d and g <= y <= k
    class H(osmium.SimpleHandler):
        def node(s, n):
            t = n.tags.get('place')
            if t in YER and n.location.valid() and ic(n.location.lon, n.location.lat):
                yerler.append((n.tags.get('name', '?'), t, n.location.lon, n.location.lat))
        def way(s, w):
            h, bn = w.tags.get('highway'), w.tags.get('building')
            if not h and not bn: return
            try: p = [(n.ref, n.lon, n.lat) for n in w.nodes]
            except osmium.InvalidLocationError: return
            if len(p) < 2 or not any(ic(x, y) for _, x, y in p): return
            if h in ARAC and w.tags.get('access') not in ('private', 'no'):
                m = re.match(r'[\d.]+', w.tags.get('width', ''))
                yollar.append(dict(p=p, sinif=h, ad=w.tags.get('name', ''), en=float(m[0]) if m else np.nan))
            elif bn and bn != 'no':
                q = p[:-1] or p
                binalar.append((np.mean([a[1] for a in q]), np.mean([a[2] for a in q])))
    H().apply_file(str(yol), locations=True, idx='flex_mem')
    return yollar, binalar, yerler

def ag_kur(yollar, tr, alan=None):
    """Yolları düğümlerden böler. Aynı iki düğüm arasında ikinci bir yol varsa ara düğüm ekler."""
    say = {}
    for y in yollar:
        for i, (r, *_ ) in enumerate(y['p']): say[r] = say.get(r, 0) + (2 if i in (0, len(y['p'])-1) else 1)
    G, XY, ek = nx.Graph(), {}, 0
    for y in yollar:
        x, z = tr([a[1] for a in y['p']], [a[2] for a in y['p']])
        for (r, *_), u, v in zip(y['p'], x, z): XY[r] = (u, v)
        bas = 0
        for i in range(1, len(y['p'])):
            if say[y['p'][i][0]] < 2: continue
            idd = [a[0] for a in y['p'][bas:i+1]]; bas = i; a, c = idd[0], idd[-1]
            if a == c: continue
            geo = LineString([XY[r] for r in idd]); oz = dict(sinif=y['sinif'], ad=y['ad'], en=y['en'])
            if G.has_edge(a, c):
                ek -= 1; o = geo.interpolate(.5, normalized=True); XY[ek] = (o.x, o.y)
                G.add_edge(a, ek, geom=LineString([XY[a], XY[ek]]), **oz); G.add_edge(ek, c, geom=LineString([XY[ek], XY[c]]), **oz)
            else: G.add_edge(a, c, geom=geo, **oz)
    # Alan sınırından dışarı taşan anayolları tek bir 'DIS' düğümüne bağla; yoksa sınır kesiği sahte çıkmaz üretir
    if alan:
        b, g, d, k = alan
        for y in yollar:
            if y['sinif'].split('_')[0] not in ANA: continue
            for r, x, z in (y['p'][0], y['p'][-1]):
                if not (b <= x <= d and g <= z <= k) and r in G: G.add_edge(r, 'DIS')
    return G, XY

def raster(yollar):
    """Bir ya da birkaç rasterdan nokta okur; metre cinsinden (x, y) alır."""
    import rasterio, pyproj
    A = [rasterio.open(y) for y in yollar]; donusum = {}
    def oku(pts, crs):
        P = np.asarray(pts, float).reshape(-1, 2); v = np.full(len(P), np.nan); ll = {}
        for r in A:
            anahtar = (crs, r.crs.to_string())
            if anahtar not in donusum: donusum[anahtar] = pyproj.Transformer.from_crs(crs, r.crs, always_xy=True).transform   # bir kez kur
            if anahtar not in ll: ll[anahtar] = donusum[anahtar](P[:, 0], P[:, 1])
            x, y = ll[anahtar]; bb = r.bounds
            ic = (x >= bb.left) & (x <= bb.right) & (y >= bb.bottom) & (y <= bb.top) & np.isnan(v)
            if ic.any():                        # noktaları saran pencereyi bir kerede oku
                xi, yi = x[ic], y[ic]; T = ~r.transform
                c, s = (np.floor(q).astype(int) for q in (T.a*xi+T.c, T.e*yi+T.f)); c = np.clip(c, 0, r.width-1); s = np.clip(s, 0, r.height-1)
                w = r.read(1, window=((s.min(), s.max()+1), (c.min(), c.max()+1))); v[ic] = w[s-s.min(), c-c.min()]
        return v
    return oku

DILIM = ((0, 30), (30, 120), (120, 400), (400, 1000), (1000, 2000), (2000, 4000))      # aday hatlar kısadan uzuna, dilim dilim denenir
OTOYOL = ('motorway', 'motorway_link')      # erişim denetimli: köy yolu bağlanamaz, üstünden de geçilemez
def otoyol(G):
    """Ağdaki otoyol ve bağlantı kolları: (geometri ağacı, yalnız otoyola değen düğümler)."""
    g = [d['geom'] for _, _, d in G.edges(data=True) if d.get('sinif') in OTOYOL and d.get('geom') is not None]
    dugum = {n for n in G if G.degree(n) and all(d.get('sinif') in OTOYOL for _, _, d in G.edges(n, data=True) if 'geom' in d) and any('geom' in d for _, _, d in G.edges(n, data=True))}
    return shapely.STRtree(g), dugum

def kuru(A, B, orman, crs, oto=None, yapi=None):
    """Hat başına: arazi örtüsünde su (ESA WorldCover sınıf 80) üstünden geçmiyorsa True. 10 m arayla bakar; 2 ve üzeri su noktası = su geçişi. Otoyola 40 m ve daha yakın hat da elenir (gişe ve servis kolları)."""
    A = np.atleast_2d(np.asarray(A, float)); B = np.atleast_2d(np.asarray(B, float))
    n = np.maximum(2, (np.hypot(*(B-A).T)//10).astype(int)+1); no = np.repeat(np.arange(len(A)), n)
    f = np.concatenate([np.linspace(0, 1, k) for k in n])[:, None]; P = A[no]+(B[no]-A[no])*f
    su = np.asarray(orman([tuple(q) for q in P], crs)) == 80
    iyi = np.bincount(no, weights=su, minlength=len(A)) < 2
    if oto is not None and len(oto.geometries):
        k = oto.query(shapely.linestrings(np.stack([A, B], 1)), predicate='dwithin', distance=40)[0]; iyi[np.unique(k)] = False
    if yapi is not None and iyi.any():      # bina üstünden geçmesin: 4 m arayla, yapıya (tabanı kare sayılır) değen hat elenir
        ix = np.where(iyi)[0]; n = np.maximum(2, (np.hypot(*(B[ix]-A[ix]).T)//4).astype(int)+1); no = np.repeat(np.arange(len(ix)), n)
        f = np.concatenate([np.linspace(0, 1, k) for k in n])[:, None]; P = A[ix][no]+(B[ix][no]-A[ix][no])*f
        d, j = yapi[0].query(P, k=3, distance_upper_bound=30); var = np.isfinite(d); r = np.zeros_like(d); r[var] = yapi[1][j[var]]
        iyi[ix[np.unique(no[(var & (d < r)).any(1)])]] = False
    return iyi

def tara(G, XY, bina, yer, crs, dem=None, orman=None, yanan=None, enaz=5, baglanti=450, yol_uzakligi=300, ayrinti=False, yapi=None):
    """Cepleri bulur ve özelliklerini hesaplar. bina: (n,2) dizi; yer: [(ad, x, y)]
    G içinde 'DIS' düğümü varsa alan sınırından çıkan yolları temsil eder."""
    es = [e for e in G.edges if 'geom' in G.edges[e]]; T = STRtree([G.edges[e]['geom'] for e in es]); bn = np.asarray(bina, float)
    pts = [Point(p) for p in bn]; ei, uz = T.query_nearest(pts, return_distance=True, all_matches=False); ei = ei[1]; ok = uz <= yol_uzakligi
    br = {frozenset(e) for e in nx.bridges(G)}
    W = G.copy(); W.remove_edges_from([tuple(e) for e in br]); no = {}; bil = list(nx.connected_components(W))
    for i, c in enumerate(bil):
        for n in c: no[n] = i
    # Güvenli taraf: hangi tek yol kapanırsa kapansın dışarıyla bağı süren ağ
    # ('DIS' düğümünün parçası; yoksa köprüsüz en büyük parça).
    kok = no['DIS'] if 'DIS' in G else max(range(len(bil)), key=lambda i: len(bil[i])); guv = {kok}
    Q = nx.Graph(); Q.add_nodes_from(range(len(bil)))
    for e in br: u, v = tuple(e); Q.add_edge(no[u], no[v], e=e)
    ana = nx.node_connected_component(Q, kok); dis = Q.subgraph(ana - guv); bb = {}
    for i in np.where(ok)[0]: bb.setdefault(frozenset(es[ei[i]]), []).append(i)
    oto, oto_d = otoyol(G)
    def sik(dugum):                          # yol boyunca 15 m arayla nokta
        P = [XY[n] for n in dugum if n in XY and n not in oto_d]
        for a, c, d_ in G.subgraph(dugum).edges(data=True):
            g = d_.get('geom')
            if g is not None and d_.get('sinif') not in OTOYOL: P += [g.interpolate(t).coords[0] for t in np.arange(15, g.length, 15)]
        return np.array(P).reshape(-1, 2)
    cepler_ = [set().union(*[bil[a] for a in c]) for c in nx.connected_components(dis)]; hepsi = [sik(bil[kok])]+[sik(c) for c in cepler_]
    nokt = np.vstack(hepsi); sahip = np.repeat(np.arange(len(hepsi)), [len(h) for h in hepsi])   # 0: güvenli ağ, k: k. cep
    KN = cKDTree(nokt); KY = cKDTree([(a[1], a[2]) for a in yer]) if yer else None; cepler = []
    for no_, c in enumerate(nx.connected_components(dis), 1):
        gir = [Q[a][b]['e'] for a in c for b in Q[a] if b in guv]
        nd = set().union(*[bil[a] for a in c]); u, v = tuple(gir[0]); up, dn = (u, v) if v in nd else (v, u)
        idx = list(bb.get(frozenset(gir[0]), []))
        for a, b in G.subgraph(nd).edges: idx += bb.get(frozenset((a, b)), [])
        if len(idx) < enaz: continue
        P = bn[idx]; m = P.mean(0); ge = G[up][dn]
        r = dict(bina=len(idx), x=XY[up][0], y=XY[up][1], mx=m[0], my=m[1], yol=ge['ad'] or '(adsız)', yol_sinifi=ge['sinif'], yol_eni_m=ge['en'])
        if KY is not None: dd, j = KY.query(m); r.update(yerlesim=yer[j][0], yerlesime_m=round(dd))
        # ikinci bağlantı: girişten en az 100 m uzağa inen en kısa kuş uçuşu
        r['baglanti_m'] = np.nan; A = hepsi[no_]; yk = np.empty(0, int) if not len(A) else np.array(KN.query_ball_point(A.mean(0), baglanti+np.hypot(*(A-A.mean(0)).T).max()+1), int); yk = yk[(sahip[yk] != no_) & (np.hypot(*(nokt[yk]-np.array(XY[up])).T) >= 100)]; hed = nokt[yk]; hs_ = sahip[yk]
        if len(yk):
            K2 = cKDTree(hed); k = min(40, len(yk)); dd, j = K2.query(A, k=k, distance_upper_bound=baglanti); dd = dd.reshape(len(A), -1); j = j.reshape(len(A), -1)
            duz = dd.ravel(); aday = np.where(np.isfinite(duz))[0]; aday = aday[np.argsort(duz[aday], kind='stable')]
            if len(aday):                                                    # hat, kapanan yere 75 m'den yakın geçmesin; su üstünden geçmesin
                a_ = A[aday//dd.shape[1]]; b_ = hed[j.ravel()[aday]]
                uz_ = shapely.distance(shapely.linestrings(np.stack([a_, b_], 1)), Point(XY[up])) >= 75
                sira_ = np.where(uz_)[0]
                for g0, g1 in DILIM:
                    sec = sira_[g0:g1]
                    if not len(sec): break
                    ku = kuru(a_[sec], b_[sec], orman, crs, oto, yapi) if orman else np.ones(len(sec), bool)
                    if ku.any():
                        q = sec[int(np.argmax(ku))]; k_ = aday[q]
                        r.update(baglanti_m=round(duz[k_]), bx1=a_[q][0], by1=a_[q][1], bx2=b_[q][0], by2=b_[q][1], inis='başka cep' if hs_[j.ravel()[k_]] else 'açık yol'); break
        if orman:
            ac = np.arange(0, 360, 22.5); ya = np.array([25, 50, 75, 100, 150, 200, 300.]); ornek = P[np.linspace(0, len(P)-1, min(25, len(P))).astype(int)]
            gr = [(p[0]+R*math.sin(math.radians(a)), p[1]+R*math.cos(math.radians(a))) for p in ornek for a in ac for R in ya]
            o = (orman(gr, crs) == 10).reshape(len(ornek), len(ac), len(ya))
            r['orman_100m_bina_orani'] = round(float(o[:, :, :4].any((1, 2)).mean()), 2)
            kd = np.isin(ac, [0, 22.5, 45, 67.5]); lo = np.isin(ac, [157.5, 180, 202.5, 225])
            r['poyraz_yonunde_orman'] = round(float(o[:, kd].mean()), 2); r['lodos_yonunde_orman'] = round(float(o[:, lo].mean()), 2)
            if dem:
                hz = dem(ornek, crs)[:, None, None]; hg = dem(gr, crs).reshape(o.shape); eg = (hz-hg)/ya
                r['orman_asagida_egim_yuzde'] = round(100*float(np.nanmean(eg[o])), 1) if o.any() else 0.
        if yanan is not None: r['yanan_alana_m'] = round(yanan.distance(MultiPoint(P)))
        if ayrinti:                            # harita icin: giris yolu, cebin yollari ve binalari
            r['giris_hat'] = list(ge['geom'].coords); r['ic_dugum'] = nd; r['bina_no'] = idx
        cepler.append(r)
    D = pd.DataFrame(cepler)
    if D.empty: return D, ok.sum(), len(bn)
    # Öncelik: tek yola bağlı bina sayısı x risk katsayısı. Katsayılar seçimdir, tablo sütunlarından yeniden kurulabilir.
    f = lambda k: D[k].fillna(0) if k in D else 0
    D['oncelik'] = (D.bina*(1+f('orman_100m_bina_orani'))*(1+.5*np.maximum(f('poyraz_yonunde_orman'), f('lodos_yonunde_orman')))*(1+np.clip(f('orman_asagida_egim_yuzde'), 0, 30)/30)).round(1)
    return D.sort_values('oncelik', ascending=False).reset_index(drop=True), int(ok.sum()), len(bn)

def suz(D, crs, mulkiyet=None, arac_eni=None):
    """Kurum verisi gelince calisan iki suzgec.
    mulkiyet: parsel dosyasi ('malik' alani: hazine, sahis, orman...). Ikinci cikis boslugunun hangi malikten gectigini yazar.
    arac_eni: itfaiye aracinin istedigi en (metre, degeri belediyeden alin). Giris yolu genisligi biliniyorsa dar olanlari isaretler."""
    if arac_eni and 'yol_eni_m' in D:
        D['giris_dar_mi'] = np.where(D.yol_eni_m.isna(), 'genislik verisi yok', np.where(D.yol_eni_m < arac_eni, 'dar', 'yeterli'))
    if mulkiyet and 'bx1' in D:
        P = gpd.read_file(mulkiyet).to_crs(crs); hat = [LineString([(a, b), (c, d)]) if np.isfinite(a) else None for a, b, c, d in zip(D.bx1, D.by1, D.bx2, D.by2)]
        D['bosluk_malik'] = ['' if h is None else ', '.join(sorted(set(P[P.intersects(h)].malik.astype(str)))) or 'parsel verisi yok' for h in hat]
    return D

def yaz(D, crs, cikti):
    c = Path(cikti); c.mkdir(parents=True, exist_ok=True); import pyproj
    t = pyproj.Transformer.from_crs(crs, 4326, always_xy=True).transform
    for a, b, k, l in (('x','y','giris_boylam','giris_enlem'), ('bx1','by1','b1_boylam','b1_enlem'), ('bx2','by2','b2_boylam','b2_enlem')):
        if a in D: D[k], D[l] = np.round(t(D[a].values, D[b].values), 6)
    geo = gpd.GeoSeries(gpd.points_from_xy(D.x, D.y), crs=crs).to_crs(4326); S = D.drop(columns=[k for k in ('x','y','mx','my','bx1','by1','bx2','by2') if k in D]); S.insert(0, 'sira', range(1, len(S)+1))
    S.to_csv(c/'cepler.csv', index=False, encoding='utf-8-sig'); gpd.GeoDataFrame(S, geometry=geo).to_file(c/'cepler.geojson', driver='GeoJSON')
    if 'yerlesim' in S: S.groupby('yerlesim').agg(tek_yola_bagli_bina=('bina','sum'), cep=('bina','size'), oncelik=('oncelik','sum')).sort_values('oncelik', ascending=False).to_csv(c/'yerlesim_ozeti.csv', encoding='utf-8-sig')
    return S

def katman(G, bina, cikti, crs):
    """Rapor haritası için yolları ve binaları kaydeder."""
    E = [d for *_, d in G.edges(data=True) if 'geom' in d]; f = Path(cikti)/'altlik.gpkg'; f.unlink(missing_ok=True)
    gpd.GeoDataFrame({'sinif': [d['sinif'] for d in E], 'ad': [d['ad'] for d in E]}, geometry=[d['geom'] for d in E], crs=crs).to_file(f, layer='yol')
    gpd.GeoDataFrame(geometry=gpd.points_from_xy(*np.asarray(bina).T), crs=crs).to_file(f, layer='bina')

if __name__ == '__main__':
    a = argparse.ArgumentParser(description='Tek yola bağlı yerleşimleri tarar'); a.add_argument('pbf'); a.add_argument('--alan', nargs=4, type=float, required=True, metavar=('BATI','GUNEY','DOGU','KUZEY'))
    a.add_argument('--cikti', default='tarama'); a.add_argument('--dem', nargs='*'); a.add_argument('--orman', nargs='*'); a.add_argument('--yanan'); a.add_argument('--mulkiyet'); a.add_argument('--arac-eni', type=float); a.add_argument('--enaz', type=int, default=5); a.add_argument('--yol-uzakligi', type=float, default=300); a.add_argument('--epsg', type=int, default=32635); s = a.parse_args()
    import pyproj; crs = f'EPSG:{s.epsg}'; tr = pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform
    print('Okunuyor (büyük dosyada uzun sürer)...', flush=True); y, b, p = pbf_oku(s.pbf, s.alan); print(f'{len(y)} yol, {len(b)} bina, {len(p)} yer adı', flush=True)
    G, XY = ag_kur(y, tr, s.alan); bx = np.column_stack(tr([k[0] for k in b], [k[1] for k in b])); yr = [(n, *tr(x, z)) for n, _, x, z in p]
    yn = gpd.read_file(s.yanan).to_crs(crs).union_all() if s.yanan else None
    D, bagli, tum = tara(G, XY, bx, yr, crs, raster(s.dem) if s.dem else None, raster(s.orman) if s.orman else None, yn, s.enaz, yol_uzakligi=s.yol_uzakligi)
    print(f'{tum} binanın {bagli} tanesi yola bağlandı ({s.yol_uzakligi:.0f} m içinde).')
    if D.empty: print('Tek yola bağlı yer bulunamadı.')
    else: D = suz(D, crs, s.mulkiyet, s.arac_eni); S = yaz(D, crs, s.cikti); katman(G, bx, s.cikti, crs); print(f'{len(S)} cep, {S.bina.sum()} bina. İlk 10:'); print(S.head(10).to_string(index=False))
