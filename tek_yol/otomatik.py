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
import tarama, altlik_ciz, ege_tara as E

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
    f = sorted((Path(veri) / 'bicim').glob('*.npz')); sec = []      # yapıların gerçek taban biçimi (bina_bicim.py)
    from scipy.spatial import cKDTree
    import shapely
    for y in f:
        v = np.load(y)
        c = v['c']
        if not len(c) or c[:, 0].max() < w or c[:, 0].min() > e or c[:, 1].max() < s or c[:, 1].min() > n: continue
        ic = (c[:, 0] > w) & (c[:, 0] < e) & (c[:, 1] > s) & (c[:, 1] < n)
        if ic.any():
            no = np.repeat(np.arange(len(c)), v['n']); m = ic[no]; p = v['p'][m]; sec.append(shapely.polygons(shapely.linearrings(np.column_stack(E.tr(p[:, 0], p[:, 1])), indices=np.unique(no[m], return_inverse=True)[1])))
    if sec:
        B = gpd.GeoDataFrame(geometry=np.concatenate(sec), crs=E.CRS).drop_duplicates('geometry'); kume = np.concatenate([[i + 1] * len(m) for i, m in enumerate(mahsur)]); T = cKDTree(np.vstack(mahsur.values))
        d, j = T.query(shapely.get_coordinates(shapely.centroid(B.geometry.values))); B['no'] = np.where(d < 2.5, kume[j], 0); B.to_file(Path(hedef) / 'altlik.gpkg', layer='bicim')
    f = Path(veri) / 'su.parquet'
    if f.exists():
        import pyarrow.parquet as pq
        t = pq.read_table(f, columns=['bbox', 'geometry', 'class']).to_pandas(); bb = pd.DataFrame(list(t.bbox)); t = t[((bb.xmax > w) & (bb.xmin < e) & (bb.ymax > s) & (bb.ymin < n)).values & t['class'].isin(['stream', 'river']).values]; g_ = shapely.from_wkb(t.geometry.values); cizgi = np.isin(shapely.get_type_id(g_), (1, 5))
        if cizgi.any(): gpd.GeoDataFrame({'nehir': (t['class'].values[cizgi] == 'river').astype(int)}, geometry=g_[cizgi], crs=4326).to_crs(E.CRS).to_file(Path(hedef) / 'altlik.gpkg', layer='su')
    altlik_ciz.kaydet(veri, tarama, E.CRS, q, Path(hedef) / 'zemin.npz')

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
