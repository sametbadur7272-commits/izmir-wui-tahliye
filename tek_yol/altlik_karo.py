"""Karar ekranının altlık verisi: c/<karo>.png arazi sınıfı (ESA WorldCover), e/<karo>.png yükseklik (Copernicus DEM).
Ekran bunları tarayıcıda çizer; bu yüzden her ölçekte keskin görünür.  python altlik_karo.py ege ege/urun/site [karo]"""
import glob, os, sys, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np, rasterio, pyproj
from PIL import Image
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
from scipy.ndimage import gaussian_filter
D, S = sys.argv[1:3]; WC = sorted(glob.glob(f'{D}/wc_*.tif')); DEM = sorted(glob.glob(f'{D}/dem_*.tif'))
SINIF = {10: 1, 20: 4, 50: 2, 80: 3, 0: 3, 90: 4}      # 0 açık alan, 1 ağaçlık, 2 yapılı, 3 su, 4 çalılık
merk = pyproj.Transformer.from_crs(4326, 3857, always_xy=True).transform
def oku(F, w, s, e, n, W, H, T, yon, bos):
    o = np.full((H, W), bos, np.float32)
    for f in F:
        with rasterio.open(f) as r:
            b = r.bounds
            if b.left >= e or b.right <= w or b.bottom >= n or b.top <= s: continue
            d = np.full((H, W), -9999, np.float32); reproject(rasterio.band(r, 1), d, dst_transform=T, dst_crs='EPSG:3857', resampling=yon, dst_nodata=-9999); o = np.where(d > -9999, d, o)
    return o
def karo(ad):
    la, lo = map(int, ad.split('_')); w, s, e, n = lo / 2, la / 2, lo / 2 + .5, la / 2 + .5; (x0, x1), (y0, y1) = merk([w, e], [s, n])
    W = 3400; H = round(W * (y1 - y0) / (x1 - x0)); a = oku(WC, w, s, e, n, W, H, from_bounds(x0, y0, x1, y1, W, H), Resampling.nearest, 0)
    k = np.zeros((H, W), np.uint8)
    for v, q in SINIF.items(): k[a == v] = q
    F = np.stack([gaussian_filter((k == q).astype(np.float32), .9) for q in range(5)]); k = F.argmax(0).astype(np.uint8)      # tek hücrelik lekeleri temizle
    im = Image.fromarray(k, 'P'); im.putpalette([0, 0, 0, 50, 0, 0, 100, 0, 0, 150, 0, 0, 200, 0, 0] + [0] * (768 - 15)); im.save(f'{S}/c/{ad}.png', optimize=True, bits=4)
    W = 600; H = round(W * (y1 - y0) / (x1 - x0)); px, py = (x1 - x0) / W, (y1 - y0) / H      # kenarlarda 2 hücre pay: komşu karoyla dikiş olmasın
    T = from_bounds(x0 - 2 * px, y0 - 2 * py, x1 + 2 * px, y1 + 2 * py, W + 4, H + 4); h = oku(DEM, w - .01, s - .01, e + .01, n + .01, W + 4, H + 4, T, Resampling.average, 0)
    v = np.clip(np.round((h + 50) * 2), 0, 65535).astype(np.uint16); Image.fromarray(np.dstack([v >> 8, v & 255, np.zeros_like(v)]).astype(np.uint8)).save(f'{S}/e/{ad}.png', optimize=True)
    return ad, os.path.getsize(f'{S}/c/{ad}.png'), os.path.getsize(f'{S}/e/{ad}.png')
if __name__ == '__main__':
    os.makedirs(f'{S}/c', exist_ok=True); os.makedirs(f'{S}/e', exist_ok=True); L = sys.argv[3:] or json.load(open(f'{S}/ozet.json'))['bina']
    with ProcessPoolExecutor(2) as p: R = list(p.map(karo, L))
    print(R[:3], sum(r[1] for r in R) / 2**20, sum(r[2] for r in R) / 2**20)
