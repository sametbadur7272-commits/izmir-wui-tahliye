# Izmir taramasi (Overture binalari + OSM yollari). Girdiler /home/claude/izmir ve /home/claude/overture altinda.
import sys, glob, pickle, time, collections
import numpy as np, pandas as pd, geopandas as gpd, shapely, pyproj, pyarrow.parquet as pq
from shapely.geometry import LineString
sys.path.insert(0, '/home/claude/arac'); import tarama

t0 = time.time(); crs = 'EPSG:32635'
tr = pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform
Yo, _, Ye, _ = pickle.load(open('/home/claude/izmir/okunan.pkl', 'rb'))
_, _, M, _, ilc = pickle.load(open('/home/claude/izmir/sonuc.pkl', 'rb'))        # mahalle ve ilce sinirlari, uydu yapilasma alani
M = M.drop(columns=['bina', 'yog', 'kirsal'], errors='ignore')
il = M.union_all().buffer(0); shapely.prepare(il)

T = pq.read_table('/home/claude/overture/izmir_overture.parquet')
g = shapely.from_wkb(T['geometry'].to_numpy(zero_copy_only=False)); ml = np.array(T['kaynak'].to_pylist()) != 'OpenStreetMap'
c = shapely.get_coordinates(shapely.centroid(g)); x, y = tr(c[:, 0], c[:, 1]); enlem = c[:, 1]
alan = shapely.area(g) * (111320 ** 2) * np.cos(np.radians(enlem)); del g, T, c
bx = np.column_stack([x, y]); k = shapely.contains_xy(il, x, y) & (alan >= 20); bx, ml, alan = bx[k], ml[k], alan[k]
print('il icinde bina', len(bx), 'uydudan', int(ml.sum()), 'OSM', int((~ml).sum()), flush=True)

j = gpd.sjoin(gpd.GeoDataFrame({'ml': ml}, geometry=gpd.points_from_xy(*bx.T), crs=crs), M[['id', 'geometry']], predicate='within')
M['bina'] = j.groupby('id').size().reindex(M.id).fillna(0).astype(int).values
M['uydu_pay'] = j.groupby('id').ml.mean().reindex(M.id).fillna(0).values
M['yog'] = M.bina / M.km2
M['kirsal_bina'] = 0
# kirsal: onceki taramayla ayni 921 mahalle (OSM yogunlugu < 150 bina/km2) -- tanim degismesin diye eski K listesi
_, _, _, Kes, _ = pickle.load(open('/home/claude/izmir/sonuc.pkl', 'rb'))
M['kirsal'] = M.id.isin(Kes.id)
M['m2_bina'] = M.yapi_ha * 1e4 / M.bina.clip(lower=1)
M['yeterli'] = M.kirsal & (M.bina >= 30) & (M.m2_bina <= 2500)
print('kirsal', int(M.kirsal.sum()), 'verisi yeterli', int(M.yeterli.sum()), 'onceki', int(Kes.yeterli.sum() if 'yeterli' in Kes else 280), flush=True)

G, XY = tarama.ag_kur(Yo, tr, (26.1, 37.8, 28.6, 39.4))
yer = [(n, *tr(a, b)) for n, _, a, b in Ye]
dem = tarama.raster(sorted(glob.glob('/home/claude/izmir/dem_*.tif'))); wc = tarama.raster(sorted(glob.glob('/home/claude/izmir/wc_*.tif')))
yn = gpd.read_file('/home/claude/izmir/yanan_2024_2026.geojson').to_crs(crs)
D, bagli, tum = tarama.tara(G, XY, bx, yer, crs, dem, wc, yn.union_all(), 5, ayrinti=True)
print('yola baglanan', bagli, '/', tum, 'yer', len(D), round(time.time() - t0), 'sn', flush=True)
jt = gpd.sjoin(gpd.GeoDataFrame(geometry=gpd.points_from_xy(D.mx, D.my), crs=crs), M[['id', 'geometry']], how='left', predicate='within')
D['mid'] = jt[~jt.index.duplicated()].id.values
pickle.dump((D, M, ilc, bx, yn, G, XY), open('/home/claude/izmir/sonuc2.pkl', 'wb'))
P = D.dropna(subset=['mid']).copy(); P['mid'] = P.mid.astype(int); P = P[P.mid.isin(M[M.yeterli].id)]
R = P.groupby('mid').agg(tek=('bina', 'sum'), yer=('bina', 'size'), puan=('oncelik', 'sum')).sort_values('puan', ascending=False)
R = R.join(M.set_index('id')[['ad', 'ilce', 'bina', 'uydu_pay']]); R['pay'] = (100 * R.tek / R.bina).round()
print('yeterli mahallelerde bina', int(M[M.yeterli].bina.sum()), 'tek yola bagli', int(P.bina.sum()), 'ikinci cikisi gorunmeyen', int(P[P.baglanti_m.isna()].bina.sum()), 'yanan alana 500 m icindeki yerlerde bina', int(P[P.yanan_alana_m <= 500].bina.sum()))
print(R.head(15).to_string())
print(R[R.ad.isin(['Yıldızlar', 'Yakaköy', 'Özbek'])].assign(sira=lambda z: [list(R.index).index(i) + 1 for i in z.index]).to_string())
