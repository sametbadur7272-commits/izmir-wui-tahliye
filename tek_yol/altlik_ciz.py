"""Pafta altlığı: arazi örtüsü, kabartma, eş yükselti ve ağaç simgeleri; istenen kâğıt boyunda keskin çizer (ekrandaki altlik.js ile aynı görünüm)."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
SINIF = {10: 1, 20: 4, 50: 2, 80: 3, 0: 3, 90: 4}
RENK = np.array([(.968, .949, .886), (.752, .843, .672), (.925, .902, .866), (.667, .808, .886), (.862, .890, .745)], np.float32)
yum = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))
def kaydet(veri, tarama, CRS, q, hedef):
    """q: çevrelenecek noktalar. 10 m sınıf ve 25 m yükseklik ızgarasını köy klasörüne yazar."""
    from pathlib import Path
    x0, x1, y0, y1 = q[:, 0].min()-3000, q[:, 0].max()+3000, q[:, 1].min()-3000, q[:, 1].max()+3000
    g = max(x1-x0, y1-y0); x0, y0 = (x0+x1-g)/2, (y0+y1-g)/2
    def al(d, adim):
        n = int(g//adim)+1; X, Y = np.meshgrid(x0+np.arange(n)*adim, y0+np.arange(n)*adim); return np.nan_to_num(tarama.raster(sorted(map(str, Path(veri).glob(d))))(np.column_stack([X.ravel(), Y.ravel()]), CRS)).reshape(n, n)
    a = al('wc_*.tif', 10.).astype(int); k = np.zeros(a.shape, np.uint8)
    for v, s in SINIF.items(): k[a == v] = s
    k = np.stack([gaussian_filter((k == s).astype(np.float32), .8) for s in range(5)]).argmax(0).astype(np.uint8)
    np.savez_compressed(hedef, k=k, h=al('dem_*.tif', 25.).astype(np.float32), o=np.array([x0, y0]))
def ciz(yol, x0, x1, y0, y1, W, H):
    """(x0,x1,y0,y1) alanını W x H piksel çizer; üst satır kuzey."""
    v = np.load(yol); k, h, (ox, oy) = v['k'], v['h'], v['o']; px = (x1-x0)/W; X = x0+(np.arange(W)+.5)*px; Y = y1-(np.arange(H)+.5)*px
    A = np.meshgrid((Y-oy)/10, (X-ox)/10, indexing='ij'); ad = max(.95, px/10*.9); g = np.stack([map_coordinates(gaussian_filter((k == s).astype(np.float32), ad), A, order=1, mode='nearest') for s in range(5)]) + 1e-6; w = g/g.sum(0)
    kes = np.clip(2.2*10/(px*1.3), 3, 30); g = (w/w.max(0))**kes; g /= g.sum(0); c = np.tensordot(g, RENK, (0, 0)); kara = 1-g[3]
    hs = gaussian_filter(h, 2.2); hh = map_coordinates(hs, np.meshgrid((Y-oy)/25, (X-ox)/25, indexing='ij'), order=3, mode='nearest'); dy, dx = np.gradient(hh, px); dy = -dy; yak = 1-yum(4, 14, px)
    ab = 1.7-.45*yak; n = np.sqrt((dx*ab)**2+(dy*ab)**2+1); L = np.array([-.62, .62, .95])/np.sqrt(.62**2*2+.95**2); s = (-dx*ab*L[0]-dy*ab*L[1]+L[2])/n/L[2]; c *= (1+(np.clip(.30+.70*s, .55, 1.10)-1)*kara*(.95-.33*yak))[..., None]
    gy, gx = np.gradient(w[1]); kc = (1-yum(.5, 1.5, np.abs(w[1]-.5)/np.maximum(np.abs(gx)+np.abs(gy), 1e-5)))*.55*yak*kara; c += (np.array([.45, .60, .38])-c)*kc[..., None]
    if px < 5:      # ağaç simgeleri
        hc, r_ = 15., np.random.default_rng(7); op = 1-yum(2.6, 5, px); i0, j0 = int(x0//hc)-1, int(y0//hc)-1; ni, nj = int((x1-x0)//hc)+4, int((y1-y0)//hc)+4
        R = r_.random((4, nj, ni)); mx = (np.arange(ni)+i0+.5+(R[0]-.5)*.72)*hc; my = ((np.arange(nj)+j0+.5)[:, None]+(R[1]-.5)*.72)*hc; kl = k[np.clip(((my-oy)/10).round().astype(int), 0, k.shape[0]-1), np.clip(((mx-ox)/10).round().astype(int), 0, k.shape[1]-1)]
        ok = ((kl == 1) & (R[2] < .8)) | ((kl == 4) & (R[2] < .34)); gol, tac, isik = (np.zeros((H, W), np.float32) for _ in range(3))
        for a, b, t, u in zip(mx[ok], my[ok], kl[ok], R[3][ok]):
            r = 3+2.2*u if t == 1 else 2.1; p, q = (a-x0)/px-.5, (y1-b)/px-.5; m = int(np.ceil(r*1.5/px))+1; i, j = int(p)-m, int(q)-m; I, J = slice(max(i, 0), min(i+2*m+2, W)), slice(max(j, 0), min(j+2*m+2, H))
            if I.start >= I.stop or J.start >= J.stop: continue
            ex = (np.arange(I.start, I.stop)-p)*px; ey = -(np.arange(J.start, J.stop)-q)[:, None]*px; gol[J, I] = np.maximum(gol[J, I], 1-yum(r-px, r+.6*px, np.hypot(ex-.34*r, ey+.34*r))); ic = 1-yum(r-px, r+.4*px, np.hypot(ex, ey)); y = ic > tac[J, I]; tac[J, I][y] = ic[y]; isik[J, I][y] = np.clip(.5+(ey*.7-ex*.7)/r*.5, 0, 1)[y]
        c *= 1+(np.array([.70, .76, .68])-1)*(gol*.65*op)[..., None]; t = np.array([.452, .600, .372])+(np.array([.655, .780, .545])-np.array([.452, .600, .372]))*isik[..., None]; c += (t-c)*(tac*.92*op)[..., None]
    ar = 10. if px < 2.6 else 20. if px < 7 else 50. if px < 20 else 100.; eg = np.hypot(dx, dy); u = hh/ar; m = np.abs(u-np.round(u))*ar/(eg*px+1e-4); an = np.round(u) % 5 == 0
    kl = (1-yum(np.where(an, .75, .35), np.where(an, 1.6, 1.05), m))*np.where(an, .52, .30)*yum(.004, .02, eg)*kara*(1-g[2]*.6); c += (np.array([.60, .47, .30])-c)*kl[..., None]
    return (np.clip(c, 0, 1)*255).astype(np.uint8)
