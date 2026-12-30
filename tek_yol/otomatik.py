#!/usr/bin/env python3
"""Form verisi geldikçe 2 sayfa özet + A3 paftayı kendiliğinden üretir.

Klasör izleme :  python otomatik.py --veri ege --yer Yıldızlar --ilce Buca --gelen gelen_formlar --cikti raporlar
Kobo'dan çekme:  python otomatik.py --veri ege --yer Yıldızlar --ilce Buca --kobo-ayar kobo.json --cikti raporlar
  kobo.json (yalnız kendi bilgisayarında dursun, kimseye gönderme):
  {"sunucu": "https://kf.kobotoolbox.org", "form": "<asset uid>", "anahtar": "<API anahtarı>"}
--bir-kez : bir kez bakar ve çıkar (zamanlanmış görev için). Aksi halde 10 dakikada bir bakar.
Aynı klasörde tarama.py, ege_tara.py, rapor.py bulunmalı. --veri: ege_indir.py ve ege_tara.py'nin doldurduğu klasör (sonuc_*.pkl).
"""
import argparse, hashlib, json, os, pickle, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from PIL import Image
BURASI = Path(__file__).resolve().parent; sys.path.insert(0, str(BURASI))
import tarama, ege_tara as E

def koy_klasoru(veri, yer, ilce, hedef):
    """Ege taramasının sonucundan seçilen yerleşimi alır; sayılar karar ekranı ve listeyle aynı olur.
    Harita altlığı için yalnız o çevrenin yol ve binalarını okur."""
    hepsi = []
    for f in sorted(Path(veri).glob('sonuc_*.pkl')):
        R = pickle.load(open(f, 'rb'))[0]; a = R[(R.yerlesim == yer) & R.il_icinde & R.kirsal & (R.bina <= 1500)]      # liste ve karar ekranıyla aynı süzgeç
        if ilce: a = a[a.ilce == ilce]
        if len(a): hepsi.append(a)
    if not hepsi: raise SystemExit(f"Taramada '{yer}' yok. Önce ege_tara.py çalışmış olmalı; ad ve --ilce listedeki gibi yazılmalı.")
    D = pd.concat(hepsi)
    if D.ilce.nunique() > 1: raise SystemExit(f"'{yer}' birden çok ilçede var ({', '.join(sorted(D.ilce.unique()))}); --ilce ver.")
    D = D.sort_values('oncelik', ascending=False).reset_index(drop=True); mahsur = D.pop('noktalar')
    q = np.vstack([np.vstack(mahsur.values), D[['mx', 'my']].values]); lon, lat = E.ters(q[:, 0], q[:, 1])
    w, s, e, n = lon.min() - .025, lat.min() - .02, lon.max() + .025, lat.max() + .02
    Y = E.yollar_oku(veri, w, s, e, n); bx, _ = E.binalar_oku(veri, w, s, e, n)
    G, _ = tarama.ag_kur(Y, E.tr, (w, s, e, n))
    tarama.yaz(D, E.CRS, hedef); tarama.katman(G, bx, hedef, E.CRS)
    gpd.GeoDataFrame({'no': [i + 1 for i, m in enumerate(mahsur) for _ in m]}, geometry=gpd.points_from_xy(*np.vstack(mahsur.values).T), crs=E.CRS).to_file(Path(hedef) / 'altlik.gpkg', layer='mahsur')
    f = Path(veri) / 'yanan.geojson'      # 2024-2026 yanan alan (Sentinel-2, yanan_ege.py)
    if f.exists():
        yn = gpd.read_file(f, bbox=(w, s, e, n)).to_crs(E.CRS)
        if len(yn): gpd.GeoDataFrame(geometry=gpd.GeoSeries([yn.buffer(12).union_all().buffer(-12).simplify(8)], crs=E.CRS).explode(ignore_index=True)).to_file(Path(hedef) / 'altlik.gpkg', layer='yanan')
    zemin(veri, q, Path(hedef))

RENK = {10: (150, 187, 138), 20: (186, 204, 158), 30: (226, 230, 200), 40: (243, 237, 214), 50: (232, 226, 218), 60: (232, 226, 214), 80: (165, 200, 224), 90: (180, 210, 200)}
def zemin(veri, q, hedef):
    """Harita zemini: arazi örtüsü (ESA WorldCover) ve kabartma (Copernicus DEM), 8 m aralıklı."""
    wc = tarama.raster(sorted(map(str, Path(veri).glob('wc_*.tif')))); dem = tarama.raster(sorted(map(str, Path(veri).glob('dem_*.tif'))))
    x0, x1, y0, y1 = q[:, 0].min() - 3000, q[:, 0].max() + 3000, q[:, 1].min() - 3000, q[:, 1].max() + 3000
    gen = max(x1 - x0, y1 - y0); x0, x1, y0, y1 = (x0 + x1 - gen) / 2, (x0 + x1 + gen) / 2, (y0 + y1 - gen) / 2, (y0 + y1 + gen) / 2; a_ = max(8., gen / 2500)      # kareye tamamla, yatay kâğıtta boş kalmasın
    xs, ys = np.arange(x0, x1, a_), np.arange(y1, y0, -a_); X, Y = np.meshgrid(xs, ys); P = np.column_stack([X.ravel(), Y.ravel()])
    k = np.nan_to_num(wc(P, E.CRS)).astype(int).reshape(X.shape); h = np.nan_to_num(dem(P, E.CRS)).reshape(X.shape)
    from scipy.ndimage import gaussian_filter
    im = np.full((*X.shape, 3), 238.)
    for a, c in RENK.items(): im[k == a] = c
    im = gaussian_filter(im, (1, 1, 0)); dy, dx = np.gradient(gaussian_filter(h, 3), a_); im *= np.clip(1 + (dx - dy) * .7, .72, 1.12)[..., None]
    Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(hedef / 'zemin.png'); (hedef / 'zemin.json').write_text(json.dumps([x0, x1, y0, y1]))

def kobo_cek(ayar, gelen):
    """KoboToolbox API'sinden kayıtları CSV olarak indirir."""
    a = json.loads(Path(ayar).read_text(encoding='utf-8'))
    u = f"{a['sunucu'].rstrip('/')}/api/v2/assets/{a['form']}/data/?format=json"
    kayit = []
    while u:
        r = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'Authorization': 'Token ' + a['anahtar']}), timeout=60))
        kayit += r['results']; u = r.get('next')
        if u and not u.startswith(a['sunucu'].rstrip('/')): raise SystemExit('Beklenmeyen sayfa adresi; durdu.')
    if kayit: pd.DataFrame(kayit).to_csv(gelen / 'kobo.csv', index=False, encoding='utf-8-sig')

def main():
    a = argparse.ArgumentParser(description='Form verisinden otomatik rapor')
    a.add_argument('--veri', required=True); a.add_argument('--yer', required=True); a.add_argument('--ilce'); a.add_argument('--gelen', default='gelen_formlar')
    a.add_argument('--kobo-ayar'); a.add_argument('--cikti', default='raporlar'); a.add_argument('--nufus', type=float); a.add_argument('--toplam-bina', type=int); a.add_argument('--parsel'); a.add_argument('--durak')
    a.add_argument('--bir-kez', action='store_true'); s = a.parse_args()
    gelen = Path(s.gelen); gelen.mkdir(parents=True, exist_ok=True); klasor = Path(s.cikti) / s.yer
    if not (klasor / 'cepler.geojson').exists(): koy_klasoru(s.veri, s.yer, s.ilce, klasor)
    iz = klasor / '.son_veri'
    while True:
        try:
            if s.kobo_ayar: kobo_cek(s.kobo_ayar, gelen)
            dosyalar = sorted(gelen.glob('*.csv'), key=os.path.getmtime)
            ozet = hashlib.sha256(dosyalar[-1].read_bytes()).hexdigest() if dosyalar else 'form-yok'
            if not iz.exists() or iz.read_text() != ozet:
                komut = [sys.executable, str(BURASI / 'rapor.py'), str(klasor), '--yerlesim', s.yer]
                if dosyalar: komut += ['--kobo', str(dosyalar[-1])]
                if s.nufus and s.toplam_bina: komut += ['--nufus', str(s.nufus), '--toplam-bina', str(s.toplam_bina)]
                if s.durak: komut += ['--durak', s.durak]
                if s.parsel: komut += ['--parsel', s.parsel]
                subprocess.run(komut, check=True); iz.write_text(ozet)
                print(time.strftime('%d.%m %H:%M'), 'rapor yenilendi', flush=True)
        except (OSError, subprocess.CalledProcessError, ValueError) as h:
            print('Olmadı, sonraki turda yeniden denenecek:', type(h).__name__, flush=True)
        if s.bir_kez: break
        time.sleep(600)

if __name__ == '__main__': main()
