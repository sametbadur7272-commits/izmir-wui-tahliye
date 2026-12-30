# Yanan alan maskesini Ege için 1 derecelik kutularda üretir ve birleştirir (bellek yetsin diye).
# python yanan_ege.py <veri_klasörü>
import glob, os, subprocess, sys
import numpy as np, pandas as pd, geopandas as gpd, rasterio, pyarrow.parquet as pq, shapely
D = sys.argv[1]; os.makedirs(f'{D}/yanan', exist_ok=True)
al = pd.read_pickle(f'{D}/alanlar.pkl')
al = al[al.region.isin([f'TR-{k}' for k in ('35', '45', '09', '20', '48', '03', '43', '64')]) & (al.subtype == 'region')]
kara = shapely.union_all(shapely.from_wkb(al.geometry.values))
for lo in np.arange(26.0, 31.65, 1.0):
    for la in np.arange(36.25, 39.95, 1.0):
        kutu = shapely.box(lo, la, min(lo + 1, 31.65), min(la + 1, 39.95))
        h = f'{D}/yanan/y_{lo:.2f}_{la:.2f}.geojson'
        if os.path.exists(h) or kutu.intersection(kara).area < 0.01: continue
        b = [str(round(float(v), 3)) for v in kutu.bounds]
        for deneme in range(2):
            r = subprocess.run([sys.executable, f'{os.path.dirname(os.path.abspath(__file__))}/yanan_alan.py', '--alan', *b, '--yillar', '2024', '2025', '2026',
                                '--orman', f'{D}/wc_*.tif', '--cikti', h], capture_output=True, text=True, timeout=1500)
            if r.returncode == 0: break
        print(lo, la, 'tamam' if r.returncode == 0 else 'HATA: ' + r.stderr[-300:], ' | '.join(l for l in r.stdout.splitlines() if 'leke' in l or 'kaplama' in l), flush=True)
G = [gpd.read_file(f) for f in sorted(glob.glob(f'{D}/yanan/*.geojson'))]
G = [g for g in G if len(g)]
T = gpd.GeoDataFrame(pd.concat(G, ignore_index=True), crs=4326)
T = T[T.intersects(kara)]
T.to_file(f'{D}/yanan.geojson', driver='GeoJSON')
print('toplam', T.groupby('yil').hektar.sum().round().to_dict())
