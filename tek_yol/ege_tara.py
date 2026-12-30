# Ege taraması (il il). Kullanım: python ege_tara.py <veri_klasörü> <il_kodu> [...]   ör: 35 45 09 20 48 03 43 64
# Aynı hesap hem öncelik listesini hem "yola tıkla" ekranını besler (tek kaynak, çelişki olmasın).
import sys, os, glob, pickle, time, math
import numpy as np, pandas as pd, geopandas as gpd, networkx as nx, shapely, pyproj, pyarrow.parquet as pq
from shapely.geometry import LineString, Point
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import tarama, nufus

CRS = 'EPSG:32635'
ILLER = {'35': 'İzmir', '45': 'Manisa', '09': 'Aydın', '20': 'Denizli', '48': 'Muğla', '03': 'Afyonkarahisar', '43': 'Kütahya', '64': 'Uşak'}
HANE_KISI = 3.08          # TÜİK 2025 Türkiye ortalaması; il bazında değil
BAGLANTI = 450
tr = pyproj.Transformer.from_crs(4326, CRS, always_xy=True).transform
ters = pyproj.Transformer.from_crs(CRS, 4326, always_xy=True).transform

def alanlar(D):
    a = pd.read_pickle(f'{D}/alanlar.pkl')
    a['geo'] = shapely.from_wkb(a.geometry.values)
    return a

def yollar_oku(D, w, s, e, n):
    out = []
    for f in sorted(glob.glob(f'{D}/yol/*.parquet')):
        t = pq.read_table(f, columns=['bbox', 'geometry', 'class', 'names', 'width_rules', 'access_restrictions'])
        bb = t['bbox'].combine_chunks()
        x0, x1, y0, y1 = [bb.field(k).to_numpy(zero_copy_only=False) for k in ('xmin', 'xmax', 'ymin', 'ymax')]
        m = (x0 <= e) & (x1 >= w) & (y0 <= n) & (y1 >= s)
        sinif = np.array(t['class'].to_pylist(), object)
        # Overture 'unknown' sınıfı alınmaz: yapım aşaması / öneri yolları da içine düşer, gerçek yol sayılmaz
        m &= np.isin(sinif.astype(str), list(tarama.ARAC))
        idx = np.where(m)[0]
        if not len(idx): continue
        t2 = t.take(idx)
        geo = shapely.from_wkb(t2['geometry'].to_numpy(zero_copy_only=False))
        adlar, eni, er = t2['names'].to_pylist(), t2['width_rules'].to_pylist(), t2['access_restrictions'].to_pylist()
        for g, c, a, wr, ar in zip(geo, sinif[idx], adlar, eni, er):
            if ar and any(r.get('access_type') == 'denied' and not r.get('when') and not r.get('between') for r in ar): continue
            k = np.round(shapely.get_coordinates(g), 7)
            if len(k) < 2: continue
            vals = [r.get('value') for r in (wr or []) if r.get('value')]
            out.append(dict(p=[((x, y), x, y) for x, y in k.tolist()], sinif=c, ad=(a or {}).get('primary') or '', en=float(min(vals)) if vals else np.nan))
    # düğüm anahtarı: koordinat -> tam sayı
    no = {}
    for y in out: y['p'] = [(no.setdefault(k, len(no) + 1), x, z) for k, x, z in y['p']]
    return out

def binalar_oku(D, w, s, e, n):
    V = []
    for f in sorted(glob.glob(f'{D}/bina/*.npz')):
        v = np.load(f)['v']
        m = (v[:, 0] >= w) & (v[:, 0] <= e) & (v[:, 1] >= s) & (v[:, 1] <= n) & (v[:, 2] >= 20)
        V.append(v[m])
    V = np.vstack(V)
    return np.column_stack(tr(V[:, 0], V[:, 1])), V[:, 2]

def agac(G, XY, bx, konut, kisi):
    """Köprü ağacı: her tek-bağlantı kenarı için arkada kalan yapı ve konut sayısı."""
    es = [e for e in G.edges if 'geom' in G.edges[e]]
    geo = [G.edges[e]['geom'] for e in es]
    T = shapely.STRtree(geo)
    ei, uz = T.query_nearest(shapely.points(bx), return_distance=True, all_matches=False)
    bina_e = np.full(len(bx), -1)
    ok = uz <= 300
    bina_e[ei[0][ok]] = ei[1][ok]
    eb = np.bincount(bina_e[ok], minlength=len(es))
    ek = np.bincount(bina_e[ok], weights=konut[ok].astype(float), minlength=len(es)).astype(int)
    ep = np.bincount(bina_e[ok], weights=kisi[ok], minlength=len(es))
    br = {frozenset(e) for e in nx.bridges(G)}
    W = G.copy(); W.remove_edges_from([tuple(e) for e in br])
    bil = list(nx.connected_components(W))
    no = {}
    for i, c in enumerate(bil):
        for u in c: no[u] = i
    kok = no['DIS'] if 'DIS' in G else max(range(len(bil)), key=lambda i: len(bil[i]))
    Q = [[] for _ in bil]
    for e in br:
        u, v = tuple(e)
        Q[no[u]].append((no[v], v, u)); Q[no[v]].append((no[u], u, v))     # (komşu, iç uç, dış uç)
    tin = np.full(len(bil), -1); tout = np.full(len(bil), -1); ust = {}; sira = []
    yigin = [(kok, -1)]; t = 0
    while yigin:
        c, p = yigin.pop()
        tin[c] = t; t += 1; sira.append(c)
        for k, ic, dis in Q[c]:
            if k != p: ust[k] = (c, dis, ic); yigin.append((k, c))
    boy = np.ones(len(bil), int)
    for c in sira[::-1]:
        if c in ust: boy[ust[c][0]] += boy[c]
    tout[tin >= 0] = (tin + boy - 1)[tin >= 0]
    cb = np.zeros(len(bil), int); ck = np.zeros(len(bil), int); cp = np.zeros(len(bil)); ebilgi = []
    for i, (u, v) in enumerate(es):
        a, b = no[u], no[v]
        if frozenset((u, v)) in br:
            c = a if (a in ust and ust[a][0] == b) else b
            ebilgi.append((c, True))
        else:
            ebilgi.append((a, False)); cb[a] += eb[i]; ck[a] += ek[i]; cp[a] += ep[i]
    kb = cb.copy(); kk = ck.copy(); kp = cp.copy()
    kopru_e = {c: i for i, (c, b) in enumerate(ebilgi) if b}
    for c in sira[::-1]:
        if c in ust:
            i = kopru_e[c]
            kb[c] += eb[i]; kk[c] += ek[i]; kp[c] += ep[i]            # köprü kenarındaki yapılar dahil
            kb[ust[c][0]] += kb[c]; kk[ust[c][0]] += kk[c]; kp[ust[c][0]] += kp[c]
    return dict(es=es, geo=geo, ebilgi=ebilgi, tin=tin, tout=tout, kok=kok, ust=ust, bil=bil, kb=kb, kk=kk, kp=kp, kopru_e=kopru_e)

def baglantilar(G, XY, A, enaz=5, wc=None, yapi=None):
    """enaz ve üzeri yapıyı koparan her kenar için en kısa ikinci bağlantı (tarama.py ile aynı kurallar)."""
    oto, oto_d = tarama.otoyol(G)
    P, PT, PE = [], [], []          # nokta, bileşen sırası, ait olduğu köprü bileşeni (-1: değil)
    for c, dugum in enumerate(A['bil']):
        if A['tin'][c] < 0: continue
        for u in dugum:
            if u in XY and u not in oto_d: P.append(XY[u]); PT.append(A['tin'][c]); PE.append(-1)
    for i, (c, kopru) in enumerate(A['ebilgi']):
        g = A['geo'][i]
        if A['tin'][c] < 0 or g.length <= 15 or G.edges[A['es'][i]].get('sinif') in tarama.OTOYOL: continue
        if kopru and A['ust'][c][0] == A['kok']: continue      # açık ağdan cebe giren yol: hedef sayılmaz
        for q in shapely.get_coordinates(shapely.line_interpolate_point(g, np.arange(15, g.length, 15))):
            P.append(tuple(q)); PT.append(A['tin'][c]); PE.append(c if kopru else -1)
    P = np.array(P); PT = np.array(PT); PE = np.array(PE)
    s = np.argsort(PT, kind='stable'); P, PT, PE = P[s], PT[s], PE[s]
    K = cKDTree(P); kok_t = A['tin'][A['kok']]; sonuc = {}
    for c in A['ust']:
        if A['kb'][c] < enaz: continue
        lo, hi = np.searchsorted(PT, A['tin'][c]), np.searchsorted(PT, A['tout'][c], 'right')
        X = P[lo:hi][PE[lo:hi] != c]
        if not len(X): continue
        up = np.array(XY[A['ust'][c][1]])
        m = X.mean(0); R = BAGLANTI + np.hypot(*(X - m).T).max() + 1
        yk = np.array(K.query_ball_point(m, R), int)
        yk = yk[((yk < lo) | (yk >= hi)) & (np.hypot(*(P[yk] - up).T) >= 100)]
        if not len(yk): continue
        K2 = cKDTree(P[yk]); k = min(40, len(yk))
        dd, j = K2.query(X, k=k, distance_upper_bound=BAGLANTI)
        dd = dd.reshape(len(X), -1); j = j.reshape(len(X), -1)
        duz = dd.ravel(); aday = np.where(np.isfinite(duz))[0]; aday = aday[np.argsort(duz[aday])]
        if not len(aday): continue
        a_ = X[aday // dd.shape[1]]; b_ = P[yk[j.ravel()[aday]]]
        uzak = shapely.distance(shapely.linestrings(np.stack([a_, b_], 1)), Point(up)) >= 75
        sira_ = np.where(uzak)[0]
        for g0, g1 in tarama.DILIM:
            sec = sira_[g0:g1]
            if not len(sec): break
            ku = tarama.kuru(a_[sec], b_[sec], wc, CRS, oto, yapi) if wc else np.ones(len(sec), bool)      # su üstünden geçmesin
            if ku.any():
                f = int(sec[int(np.argmax(ku))])
                sonuc[c] = (float(duz[aday][f]), a_[f], b_[f], bool(PT[yk[j.ravel()[aday[f]]]] == kok_t)); break
    return sonuc

def il_tara(D, kod):
    t0 = time.time(); ad = ILLER[kod]
    al = alanlar(D)
    pol = shapely.union_all(al[(al.region == f'TR-{kod}') & (al.subtype == 'region')].geo.values)
    w, s, e, n = pol.bounds; w, s, e, n = w - .12, s - .1, e + .12, n + .1
    Y = yollar_oku(D, w, s, e, n); print(ad, 'yol', len(Y), flush=True)
    bx, alan = binalar_oku(D, w, s, e, n); konut = (alan >= 40) & (alan <= 500); print(ad, 'bina', len(bx), flush=True)
    G, XY = tarama.ag_kur(Y, tr, (w, s, e, n)); del Y
    # alan dışına çıkan anayol 'dışarıdır': çift hatla bağlanır, sınır kesiği kendisi köprü sayılmaz
    if 'DIS' in G:
        for r in list(G['DIS']): nx.add_path(G, [r, ('DIS2', r), 'DIS'])
    yv = pq.read_table(f'{D}/yer.parquet').to_pandas()
    yv = yv[~yv.subtype.isin(['country', 'region', 'county'])]
    yad = np.array([v['primary'] if v else '?' for v in yv.names]); ybb = np.array([(b['xmin'], b['ymin']) for b in yv.bbox])
    yer = [(a, *xy) for a, xy in zip(yad, np.column_stack(tr(ybb[:, 0], ybb[:, 1])))]
    dem = tarama.raster(sorted(glob.glob(f'{D}/dem_*.tif'))); wc = tarama.raster(sorted(glob.glob(f'{D}/wc_*.tif')))
    yapi = (cKDTree(bx), np.sqrt(alan) / 2)
    R, bagli, tum = tarama.tara(G, XY, bx, yer, CRS, dem, wc, None, 5, ayrinti=True, yapi=yapi)   # yanan alan uzaklığı paket.py'de eklenir
    print(ad, 'tarama', len(R), 'cep', round(time.time() - t0), 's', flush=True)
    kisi, _ = nufus.agirlik(D, bx, konut, ILLER, tr, CRS, f'{D}/../izmir/sonuc.pkl'); A = agac(G, XY, bx, konut, kisi); B = baglantilar(G, XY, A, wc=wc, yapi=yapi)
    print(ad, 'köprü', len(A['ust']), 'bağlantı', len(B), round(time.time() - t0), 's', flush=True)

    # cep -> il, ilçe, konut, kırsallık
    lon, lat = ters(R.mx.values, R.my.values)
    shapely.prepare(pol); R['il_icinde'] = shapely.contains_xy(pol, lon, lat); R['il'] = ad
    ilce = al[(al.region == f'TR-{kod}') & (al.subtype == 'county')]
    ip = gpd.sjoin(gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=4326),
                   gpd.GeoDataFrame({'ilce': ilce.ad.values}, geometry=ilce.geo.values, crs=4326), how='left', predicate='within')
    R['ilce'] = ip[~ip.index.duplicated()].ilce.values
    R['konut'] = [int(konut[np.array(i, int)].sum()) for i in R.bina_no]
    R['kisi'] = [round(float(kisi[np.array(i, int)].sum()), 1) for i in R.bina_no]
    KB = cKDTree(bx)
    R['cevre_1km_bina'] = KB.query_ball_point(np.column_stack([R.mx, R.my]), 1000, return_length=True)
    R['kirsal'] = R.cevre_1km_bina < 1500
    # İzmir: daha önce teslim edilen harita ile aynı mahalle sınırları ve aynı kırsal listesi (sayılar çelişmesin)
    eski = f'{D}/../izmir/sonuc.pkl'
    if kod == '35' and os.path.exists(eski):
        _, _, M, Kes, _ = pickle.load(open(eski, 'rb'))
        jt = gpd.sjoin(gpd.GeoDataFrame(geometry=gpd.points_from_xy(R.mx, R.my), crs=CRS), M[['id', 'ad', 'ilce', 'geometry']], how='left', predicate='within')
        jt = jt[~jt.index.duplicated()]
        var = jt.id.notna().values
        R.loc[var, 'yerlesim'] = jt.ad.values[var]; R.loc[var, 'ilce'] = jt.ilce.values[var]
        R['kirsal'] = jt.id.isin(Kes.id).values
    # ikinci çıkış boşluğunun örtüsü (mülkiyet DEĞİL; yalnız arazi türü)
    ortu = []
    for a, b, c_, d in zip(*(R.get(k, pd.Series(np.nan, R.index)) for k in ('bx1', 'by1', 'bx2', 'by2'))):
        if not np.isfinite(a): ortu.append(''); continue
        pts = [(a + (c_ - a) * f, b + (d - b) * f) for f in np.linspace(0, 1, 21)]
        v = wc(pts, CRS)
        g = {'ağaçlık/çalılık': np.isin(v, [10, 20]).mean(), 'tarım/otlak': np.isin(v, [30, 40]).mean(), 'yapılaşmış': (v == 50).mean(), 'çıplak/diğer': np.isin(v, [60, 70, 80, 90, 95, 100]).mean()}
        ortu.append(max(g, key=g.get))
    R['bosluk_ortusu'] = ortu

    # ekran verisi: yol parçaları 0.25 derecelik karolarda
    karo = {}
    def kod_(xy):
        lo, la = ters(xy[:, 0], xy[:, 1])
        q = np.round(np.column_stack([la, lo]) * 1e5).astype(int)
        q[1:] -= q[:-1].copy()
        return q.ravel().tolist()
    ham = shapely.get_coordinates(shapely.centroid(np.array(A['geo'])))
    clo, cla = ters(ham[:, 0], ham[:, 1]); icinde = shapely.contains_xy(pol, clo, cla)
    basit = shapely.simplify(np.array(A['geo']), 6)
    for i, (c, kopru) in enumerate(A['ebilgi']):
        if not icinde[i]: continue
        k = (math.floor(cla[i] * 4), math.floor(clo[i] * 4))
        t = int(A['tin'][c])
        r = [kod_(shapely.get_coordinates(basit[i])), t]
        if kopru and t >= 0 and A['kb'][c] >= 1:
            r += [int(A['tout'][c]), int(A['kb'][c]), int(A['kk'][c])]
            if c in B:
                m, p1, p2, acik = B[c]
                lo2, la2 = ters([p1[0], p2[0]], [p1[1], p2[1]])
                r += [round(m), [round(float(la2[0]), 5), round(float(lo2[0]), 5), round(float(la2[1]), 5), round(float(lo2[1]), 5)]]
            else: r += [0, 0]
            r.append(round(float(A['kp'][c])))
        karo.setdefault(k, []).append(r)
    R['noktalar'] = [bx[np.array(i, int)] for i in R.bina_no]
    R = R.drop(columns=['giris_hat', 'ic_dugum', 'bina_no'])
    meta = dict(il=ad, kod=kod, yapi=int(shapely.contains_xy(pol, *ters(bx[:, 0], bx[:, 1])).sum()), sure=round(time.time() - t0), surum=3)
    pickle.dump((R, karo, meta), open(f'{D}/sonuc_{kod}.pkl', 'wb'))
    P = R[R.il_icinde & R.kirsal]
    print(ad, meta, 'kırsal cep', len(P), 'yapı', int(P.bina.sum()), 'konut', int(P.konut.sum()), flush=True)

if __name__ == '__main__':
    D = sys.argv[1]
    for kod in sys.argv[2:]:
        if os.path.exists(f'{D}/sonuc_{kod}.pkl'): continue
        try: os.close(os.open(f'{D}/kilit_{kod}', os.O_CREAT | os.O_EXCL))      # iki koşu aynı ili almasın
        except FileExistsError: continue
        il_tara(D, kod)
