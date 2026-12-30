"""Yapı biçimlerini ve dereleri ekran karolarına yazar.  python karo_bicim.py ege ege/urun/site"""
import glob, json, os, sys
import numpy as np, pyarrow.parquet as pq, shapely
D, S = sys.argv[1:3]; M = 5e5; T = json.load(open(f'{S}/ozet.json'))['bina']; os.makedirs(f'{S}/y', exist_ok=True); A = {a: ([], []) for a in T}; top = [0, 0]
def ad(c): return [f'{int(np.floor(b*2))}_{int(np.floor(a*2))}' for a, b in c]
gor = set()
for f in sorted(glob.glob(f'{D}/bicim/*.npz')):
    v = dict(np.load(f))
    if not len(v['c']): continue
    n = v['n']; b = np.r_[0, np.cumsum(n)]; p = np.round(v['p'][:, ::-1] * M).astype(np.int64)
    for i, a in enumerate(ad(v['c'])):
        k = (round(v['c'][i][0], 6), round(v['c'][i][1], 6))
        if a in A and k not in gor and 3 <= n[i] <= 60: gor.add(k); A[a][1 - int(v['t'][i])].append(p[b[i]:b[i+1]]); top[1 - int(v['t'][i])] += 1
t = pq.read_table(f'{D}/su.parquet').to_pandas(); g = shapely.from_wkb(t.geometry.values); ok = np.isin(shapely.get_type_id(g), (1, 5)) & t['class'].isin(['stream', 'river']).values; g, buyuk = shapely.get_parts(g[ok], return_index=True); nehir = (t['class'].values[ok] == 'river')[buyuk]; g = shapely.simplify(g, 6e-5)
W = {a: [] for a in T}; kut = shapely.box(*np.array([[int(a.split('_')[1])/2, int(a.split('_')[0])/2, int(a.split('_')[1])/2+.5, int(a.split('_')[0])/2+.5] for a in T]).T); R = shapely.STRtree(kut); gi, ki = R.query(g, predicate='intersects')
for i, j in zip(gi, ki):
    for q in shapely.get_parts(shapely.intersection(g[i], kut[j])):
        if q.geom_type == 'LineString': W[T[j]].append((int(nehir[i]), np.round(shapely.get_coordinates(q)[:, ::-1] * 1e5).astype(np.int64)))
def kod(L):      # köşe sayısı, başlangıç farkı, köşe farkları
    o = []; s = np.zeros(2, np.int64)
    for q in sorted(L, key=lambda q: (q[0][0] // 2000, q[0][1])): o += [len(q), *(q[0] - s).tolist(), *np.diff(q, axis=0).ravel().tolist()]; s = q[0]
    return o
b_ = 0
for a in T:
    w = []
    for r, q in W[a]: w.append([r, *q[0].tolist(), *np.diff(q, axis=0).ravel().tolist()])
    json.dump(dict(m=kod(A[a][0]), k=kod(A[a][1]), w=w), open(f'{S}/y/{a}.json', 'w'), separators=(',', ':')); b_ += os.path.getsize(f'{S}/y/{a}.json')
print('mahsur', top[0], 'komşu', top[1], 'dere', sum(map(len, W.values())), round(b_ / 2**20, 1), 'MB', sorted((os.path.getsize(f'{S}/y/{a}.json') // 1024, a) for a in T)[-3:])
