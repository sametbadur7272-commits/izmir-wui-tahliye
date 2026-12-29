# Sentinel-2 ile yanan alan maskesi: ardisik yillarin Eylul-Ekim goruntuleri karsilastirilir (dNBR).
# python yanan_alan.py --alan 26.1 37.8 28.6 39.4 --yillar 2024 2025 2026 --orman "wc_*.tif" --cikti yanan.geojson
import argparse, glob, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, rasterio, pyproj, geopandas as gpd
from rasterio.warp import reproject, Resampling
from rasterio.features import shapes
from rasterio.transform import from_origin
from scipy.ndimage import binary_opening
from shapely.geometry import shape

a = argparse.ArgumentParser(); a.add_argument('--alan', nargs=4, type=float, required=True); a.add_argument('--yillar', nargs='+', type=int, required=True)
a.add_argument('--orman', required=True); a.add_argument('--cikti', required=True); a.add_argument('--esik', type=float, default=0.27); a.add_argument('--enaz-ha', type=float, default=5)
s = a.parse_args(); B, G, D, K = s.alan
CRS, COZ = 'EPSG:32635', 80
T = pyproj.Transformer.from_crs(4326, 32635, always_xy=True)
xs, ys = T.transform([B, D, B, D], [G, G, K, K]); x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
W, H = int((x1 - x0) / COZ), int((y1 - y0) / COZ); TR = from_origin(x0, y1, COZ, COZ)
import os
os.environ.update(CURL_CA_BUNDLE='/root/.ccr/ca-bundle.crt', GDAL_CURL_CA_BUNDLE='/root/.ccr/ca-bundle.crt', GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MAX_RETRY='4', GDAL_HTTP_RETRY_DELAY='2')
ENV = {}

def ara(yil):
    govde = dict(collections=['sentinel-2-l2a'], bbox=s.alan, datetime=f'{yil}-09-01T00:00:00Z/{yil}-11-05T00:00:00Z', limit=500, query={'eo:cloud_cover': {'lt': 20}})
    r = urllib.request.urlopen(urllib.request.Request('https://earth-search.aws.element84.com/v1/search', json.dumps(govde).encode(), {'Content-Type': 'application/json'}), timeout=120)
    F = json.load(r)['features']; kare = {}
    for f in sorted(F, key=lambda f: (f['properties'].get('s2:nodata_pixel_percentage', 0) > 40, f['properties']['eo:cloud_cover'])):
        kare.setdefault(f['properties'].get('grid:code'), []).append(f)
    return [f for v in kare.values() for f in v[:3]]

def oku(f):
    kay = not f['properties'].get('earthsearch:boa_offset_applied', False) and float(f['properties'].get('s2:processing_baseline', 0)) >= 4
    out = {}
    with rasterio.Env(**ENV):
        for ad, k in (('n', 'nir08'), ('s', 'swir22'), ('c', 'scl')):
            with rasterio.open(f['assets'][k]['href']) as r:
                f_ = 4                                         # 20 m bantlar ~80 m'ye indirilir
                v = r.read(1, out_shape=(r.height // f_, r.width // f_), resampling=Resampling.nearest if ad == 'c' else Resampling.average)
                tr = r.transform * r.transform.scale(r.width / v.shape[1], r.height / v.shape[0])
                d = np.zeros((H, W), np.uint16 if ad != 'c' else np.uint8)
                reproject(v, d, src_transform=tr, src_crs=r.crs, dst_transform=TR, dst_crs=CRS, resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
                out[ad] = d
    n = out['n'].astype(np.float32); w = out['s'].astype(np.float32)
    if kay: n -= 1000; w -= 1000
    iyi = (out['n'] > 0) & (out['s'] > 0) & np.isin(out['c'], [4, 5, 7]) & (n + w > 0)
    return np.where(iyi, (n - w) / np.where(n + w == 0, 1, n + w), np.nan).astype(np.float32)

def bilesik(yil):
    F = ara(yil); t = time.time()
    with ThreadPoolExecutor(8) as ex: A = np.stack(list(ex.map(oku, F)))
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore'); m = np.nanmedian(A, axis=0)
    print(yil, len(F), 'goruntu,', round(float(np.isfinite(m).mean()), 2), 'kaplama,', round(time.time() - t), 'sn', flush=True)
    return m

# agaclik + calilik maskesi (ESA WorldCover 10 ve 20); tarim alani hasadi yanik sanilmasin
bit = np.zeros((H, W), np.uint8)
for f in sorted(glob.glob(s.orman)):
    with rasterio.open(f) as r:
        d = np.zeros((H, W), np.uint8)
        reproject(rasterio.band(r, 1), d, dst_transform=TR, dst_crs=CRS, resampling=Resampling.nearest, dst_nodata=0)
        bit = np.where(d > 0, d, bit)
orman = np.isin(bit, [10, 20])

onceki = {}; kayit = []
for yil in s.yillar:
    for y in (yil - 1, yil):
        if y not in onceki: onceki[y] = bilesik(y)
    d = onceki[yil - 1] - onceki[yil]
    d -= np.nanmedian(d[orman])
    m = binary_opening((d > s.esik) & orman, np.ones((2, 2)))
    for g, v in shapes(m.astype(np.uint8), mask=m, transform=TR, connectivity=8):
        p = shape(g)
        if p.area >= s.enaz_ha * 1e4: kayit.append((yil, round(p.area / 1e4, 1), p.simplify(COZ / 2)))
    k = [r for r in kayit if r[0] == yil]; print(yil, len(k), 'leke,', round(sum(r[1] for r in k)), 'hektar', flush=True)
gpd.GeoDataFrame({'yil': [r[0] for r in kayit], 'hektar': [r[1] for r in kayit]}, geometry=[r[2] for r in kayit], crs=CRS).to_crs(4326).to_file(s.cikti, driver='GeoJSON')
