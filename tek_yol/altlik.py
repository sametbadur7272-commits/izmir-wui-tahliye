# Izmir altlik resmi: ESA WorldCover (ortu) + Copernicus DEM (kabartma), Web Mercator. Harita sayfasi bunu zemin yapar.
import glob, pickle, json, numpy as np, rasterio, pyproj
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from PIL import Image
_, _, M, _, _ = pickle.load(open('/home/claude/izmir/sonuc.pkl', 'rb'))
il = M.to_crs(3857).union_all().buffer(250).buffer(-200)
x0, y0, x1, y1 = il.buffer(9000).bounds
W = 2800; c = (x1 - x0) / W; H = int((y1 - y0) / c); TR = from_origin(x0, y1, c, c)
def doku(desen, tip, yontem):
    d = np.full((H, W), np.nan if tip == np.float32 else 0, tip)
    for f in sorted(glob.glob(desen)):
        with rasterio.open(f) as r:
            t = d.copy(); t[:] = np.nan if tip == np.float32 else 0
            reproject(rasterio.band(r, 1), t, dst_transform=TR, dst_crs='EPSG:3857', resampling=yontem, src_nodata=None, dst_nodata=np.nan if tip == np.float32 else 0)
            iyi = np.isfinite(t) if tip == np.float32 else t > 0
            d[iyi] = t[iyi]
    return d
wc = doku('/home/claude/izmir/wc_*.tif', np.uint8, Resampling.mode)
z = np.nan_to_num(doku('/home/claude/izmir/dem_*.tif', np.float32, Resampling.average))
renk = {0: (196, 220, 234), 80: (196, 220, 234), 10: (188, 212, 170), 20: (212, 223, 184), 30: (233, 232, 205), 40: (241, 238, 218), 50: (206, 196, 190), 60: (232, 226, 210), 90: (200, 220, 205), 95: (188, 212, 170), 100: (225, 228, 210)}
a = np.zeros((H, W, 3), np.float32)
for k, v in renk.items(): a[wc == k] = v
gy, gx = np.gradient(z, c * 0.79)
egim = np.arctan(2.0 * np.hypot(gx, gy)); baki = np.arctan2(-gx, gy)
az, alt = np.radians(315), np.radians(45)
golge = np.sin(alt) * np.cos(egim) + np.cos(alt) * np.sin(egim) * np.cos(az - baki)
kat = np.clip(1 + 0.45 * (golge - np.sin(alt)), 0.72, 1.12); su = np.isin(wc, [0, 80]); kat[su] = 1
a *= kat[..., None]
ic = rasterize([il], (H, W), transform=TR, dtype='uint8').astype(bool)
a[~ic & ~su] = a[~ic & ~su] * 0.35 + 255 * 0.65
Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save('/home/claude/arac/izmir_harita/zemin.jpg', quality=82)
t = pyproj.Transformer.from_crs(3857, 4326, always_xy=True).transform
(lo0, la0), (lo1, la1) = t(x0, y1 - H * c), t(x0 + W * c, y1)
json.dump([[la0, lo0], [la1, lo1]], open('/home/claude/izmir/zemin_sinir.json', 'w'))
print(W, H, la0, lo0, la1, lo1)
