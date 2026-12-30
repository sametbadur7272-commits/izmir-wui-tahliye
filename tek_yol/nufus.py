# TÜİK 2025 mahalle/köy nüfusunu yapılara dağıtır.
# Girdi: <veri>/nufus/mahalle2025.csv ve koy2025.csv (TÜİK MEDAS, "Belediye, köy ve mahalle nüfusları", CSV)
# Çekirdek: aynı ilçede aynı adlı yer noktası (İzmir'de mahalle sınırı). Her konut boyutunda yapı en yakın çekirdeğe gider,
# mahalle nüfusu o yapılara eşit bölünür. Böylece bir mahallenin toplamı TÜİK nüfusunu geçemez.
import re, os, pickle, glob
import numpy as np, pandas as pd, geopandas as gpd, shapely, pyarrow.parquet as pq
from scipy.spatial import cKDTree
def sade(s):
    s = str(s).replace('İ', 'i').replace('I', 'ı').lower().replace('ı', 'i').replace('â', 'a').replace('î', 'i').replace('û', 'u')
    for a, b in zip('çğöşü', 'cgosu'): s = s.replace(a, b)
    s = re.sub(r'\b(mah|koy|mahallesi|koyu|mh|mahalle)\b\.?', ' ', s)
    return re.sub(r'[^a-z0-9]', '', s)
def tablo(D):
    r = []
    for f in ('mahalle2025', 'koy2025'):
        for l in open(f'{D}/nufus/{f}.csv', encoding='utf-8-sig'):
            m = re.search(r'\|?([^|(]+)\((.+)\)-(\d+)\|([\d.]+)', l)
            if m:
                p = m[2].split('/'); r.append((m[1].strip(), p[0].strip(), p[-1].strip(), int(m[3]), int(float(m[4])), f[:3]))
    return pd.DataFrame(r, columns=['il', 'ilce', 'ad', 'kod', 'nufus', 'tur'])

_EV = {}
def cekirdek(D, ILLER, tr, crs, izmir=None):
    """TÜİK satırlarını haritadaki yer noktalarına (İzmir'de mahalle sınırına) bağlar."""
    if D in _EV: return _EV[D]
    T = tablo(D); T = T[T.il.isin(ILLER.values())].copy()
    al = pd.read_pickle(f'{D}/alanlar.pkl'); c = al[al.subtype == 'county']
    c = gpd.GeoDataFrame({'ilce': c.ad.values, 'il': c.region.map({f'TR-{k}': v for k, v in ILLER.items()}).values}, geometry=shapely.from_wkb(c.geometry.values), crs=4326).dropna(subset=['il']).reset_index(drop=True)
    c['ik'] = [i + '|' + ('merkez' if sade(a) == sade(i) + 'merkez' else sade(a)) for i, a in zip(c.il, c.ilce)]
    y = pq.read_table(f'{D}/yer.parquet').to_pandas(); y = y[~y.subtype.isin(['country', 'region', 'county'])]
    y = gpd.GeoDataFrame({'ad': [v['primary'] if v else '' for v in y.names]}, geometry=gpd.points_from_xy([b['xmin'] for b in y.bbox], [b['ymin'] for b in y.bbox]), crs=4326)
    g = gpd.sjoin(y, c, predicate='within'); g['k'] = g.ik + '|' + g.ad.map(sade)
    var = set(g.k)
    T['ik'] = T.il + '|' + T.ilce.map(sade); T['k'] = T.ik + '|' + T.ad.map(sade)
    # haritada ayrı noktası olmayan kasaba mahalleleri: belediyenin adındaki noktaya toplanır
    bel = {}
    for l in open(f'{D}/nufus/mahalle2025.csv', encoding='utf-8-sig'):
        m = re.search(r'\|?([^|(]+)\((.+)\)-(\d+)\|', l)
        if m and m[2].count('/') >= 2: bel[int(m[3])] = re.sub(r'\bBel\.?', '', m[2].split('/')[1])
    def yedek(r):
        if r.k in var: return r.k
        b = sade(bel.get(r.kod, '')); b = sade(r.il) if b == sade(r.il) + 'merkez' or r.ik.endswith('|merkez') and b in ('merkez', '') else b
        k = f'{r.ik}|{b}'
        return k if k in var else None
    T['k'] = [yedek(r) for r in T.itertuples()]
    pay = T.dropna(subset=['k']).groupby('k').nufus.sum()
    g = g[g.k.isin(pay.index)]
    X = np.column_stack(tr(g.geometry.x.values, g.geometry.y.values)); K = g.k.values
    sinir = None
    if izmir and os.path.exists(izmir):
        M = pickle.load(open(izmir, 'rb'))[2].to_crs(crs).copy()
        M['k'] = 'İzmir|' + M.ilce.map(sade) + '|' + M.ad.map(sade); p2 = T[T.il == 'İzmir'].copy(); p2['k'] = p2.ik + '|' + p2.ad.map(sade)
        sinir = (M[['k', 'geometry']], p2.groupby('k').nufus.sum())
    _EV[D] = (T, X, K, pay, sinir, c.to_crs(crs)); return _EV[D]

def agirlik(D, bx, konut, ILLER, tr, crs, izmir=None):
    """Her yapıya düşen kayıtlı kişi (konut boyutunda olmayan yapıya 0). Döner: ağırlık, mahalle anahtarı"""
    T, X, K, pay, sinir, c = cekirdek(D, ILLER, tr, crs, izmir)
    an = np.full(len(bx), '', object); P = shapely.points(bx)
    t = shapely.STRtree(c.geometry.values); bi, ci = t.query(P, predicate='within'); ilc = np.full(len(bx), -1); ilc[bi] = ci
    kik = np.array(['|'.join(k.split('|')[:2]) for k in K])
    for j, ik in enumerate(c.ik.values):
        m = np.where(ilc == j)[0]; s = np.where(kik == ik)[0]
        if len(m) and len(s): an[m] = K[s][cKDTree(X[s]).query(bx[m])[1]]
    nf = dict(pay)
    if sinir is not None:
        M, p2 = sinir; t = shapely.STRtree(M.geometry.values); bi, mi = t.query(P, predicate='within'); mk = M.k.values
        izm = np.isin(ilc, np.where(c.il.values == 'İzmir')[0])
        ek = {}
        for i, q in zip(bi, mi): ek[i] = mk[q]
        for i in np.where(izm)[0]:
            k = ek.get(i)
            if k in p2.index: an[i] = 'S' + k
        nf.update({'S' + k: v for k, v in p2.items()})
    s = pd.Series(an[konut]); n = s[s != ''].value_counts()
    # mahalle taranan alanın kenarında kesilmişse pay değişir; il içi mahalleler tamdır
    # 30'dan az yapı düşen mahallede yer noktası şüphelidir: yapı başına en çok 10 kişi (seçim)
    oran = {k: min(nf.get(k, 0) / v, 10.) if v < 30 else nf.get(k, 0) / v for k, v in n.items()}
    w = np.array([oran.get(k, 0.) for k in an]) * konut
    return w, an
