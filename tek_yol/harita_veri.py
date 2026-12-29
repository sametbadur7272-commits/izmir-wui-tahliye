# Tarama sonucundan harita sayfasinin verisini uretir: izmir.json (genel) ve d/<ilce>.json (yer ayrintisi)
import pickle, json, os, sys, numpy as np, pandas as pd, shapely, pyproj
from shapely.strtree import STRtree
D, M, ilc, bx, yn, G, XY = pickle.load(open('/home/claude/izmir/sonuc2.pkl', 'rb'))
C = '/home/claude/arac/izmir_harita'; os.makedirs(C + '/d', exist_ok=True)
geri = pyproj.Transformer.from_crs(32635, 4326, always_xy=True).transform
def ll(x, y):
    lo, la = geri(np.asarray(x, float), np.asarray(y, float))
    return np.column_stack([np.round(la, 5), np.round(lo, 5)]).tolist()
hat = lambda co: ll([p[0] for p in co], [p[1] for p in co])

P = D.dropna(subset=['mid']).copy(); P['mid'] = P.mid.astype(int); P = P[P.mid.isin(M[M.yeterli].id)]
R = P.groupby('mid').agg(tek=('bina', 'sum'), yer=('bina', 'size'), puan=('oncelik', 'sum')).sort_values('puan', ascending=False)
R = R.join(M.set_index('id')[['ad', 'ilce', 'bina', 'uydu_pay', 'geometry']])
ilceler = sorted([a for a in ilc.ad.dropna().unique() if not a.endswith(('ada', ' Ada', ' Adası'))], key=lambda a: a.replace('Ç', 'C~').replace('İ', 'I~').replace('Ö', 'O~').replace('Ş', 'S~'))
E = [(u, v, d['geom']) for u, v, d in G.edges(data=True) if 'geom' in d]; ET = STRtree([e[2] for e in E])
BT = STRtree(shapely.points(bx))

mah, det = [], {}
for sira, (mid, r) in enumerate(R.iterrows(), 1):
    Q = P[P.mid == mid].sort_values('bina', ascending=False)
    pt = r.geometry.representative_point(); ii = ilceler.index(r.ilce) if r.ilce in ilceler else -1
    yerler = []
    for n_, q in enumerate(Q.itertuples()):
        if n_ >= 6 or (n_ > 0 and q.bina < 10): break
        ic_set = set(q.bina_no); P_ = bx[q.bina_no]
        gir = np.array(q.giris_hat)
        hepsi = np.vstack([P_, gir] + ([[[q.bx1, q.by1], [q.bx2, q.by2]]] if np.isfinite(q.baglanti_m) else []))
        kutu = shapely.box(*(hepsi.min(0) - 220), *(hepsi.max(0) + 220))
        ic, dis = [], []
        for i in ET.query(kutu):
            u, v, g = E[i]
            (ic if u in q.ic_dugum and v in q.ic_dugum else dis).append(hat(g.simplify(3).coords))
        diger = [i for i in BT.query(kutu) if i not in ic_set]
        if len(diger) > 900: diger = list(np.random.default_rng(1).choice(diger, 900, replace=False))
        kirmizi = q.bina_no if len(q.bina_no) <= 1200 else list(np.random.default_rng(1).choice(q.bina_no, 1200, replace=False))
        mid_ = shapely.LineString(q.giris_hat).interpolate(0.5, normalized=True)
        g_ = None if not np.isfinite(q.baglanti_m) else int(q.baglanti_m)
        yerler.append(dict(n=int(q.bina), x=ll([mid_.x], [mid_.y])[0], e=hat(q.giris_hat), g=g_,
                           h=None if g_ is None else ll([q.bx1, q.bx2], [q.by1, q.by2]),
                           o=None if pd.isna(q.orman_100m_bina_orani) else int(round(100 * q.orman_100m_bina_orani)),
                           f=int(q.yanan_alana_m), ic=ic, dr=dis,
                           b=ll(bx[kirmizi, 0], bx[kirmizi, 1]), d=ll(bx[diger, 0], bx[diger, 1]) if len(diger) else []))
    mah.append([r.ad, ii, sira, int(r.bina), int(r.tek), int(r.yer), ll([pt.x], [pt.y])[0], int(round(100 * r.uydu_pay))])
    det.setdefault(ii, {})[sira] = yerler
for ii, v in det.items():
    json.dump(v, open(f'{C}/d/{ii if ii >= 0 else "x"}.json', 'w'), separators=(',', ':'))
gri = M[M.kirsal & ~M.yeterli]
def cerceve(g):
    g = g.simplify(150)
    return [hat(p.exterior.coords) for p in (g.geoms if hasattr(g, 'geoms') else [g]) if p.area > 3e5]
oz = dict(kirsal=int(M.kirsal.sum()), yeterli=int(M.yeterli.sum()), sirali=len(R), bina=int(M[M.yeterli].bina.sum()), tek=int(P.bina.sum()),
          yok=int(P[P.baglanti_m.isna()].bina.sum()), uydu=int(round(100 * np.average(M[M.yeterli].uydu_pay, weights=M[M.yeterli].bina))))
J = dict(oz=oz, sinir=json.load(open('/home/claude/izmir/zemin_sinir.json')), ilce=[[a, cerceve(ilc[ilc.ad == a].geometry.union_all())] for a in ilceler],
         mah=mah, gri=[cerceve(g) for g in gri.geometry])
json.dump(J, open(C + '/izmir.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(oz, 'genel', os.path.getsize(C + '/izmir.json') // 1024, 'KB, ayrinti', sum(os.path.getsize(f'{C}/d/{f}') for f in os.listdir(C + '/d')) // 1024, 'KB', len(det), 'dosya')
