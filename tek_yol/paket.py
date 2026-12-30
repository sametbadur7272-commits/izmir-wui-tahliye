# İl sonuçlarından ürün dosyaları: ekran verisi (site/), sıralama listeleri (Excel/CSV), mahalle bölgeleri.
# python paket.py <veri_klasörü> <çıktı_klasörü>
import sys, glob, pickle, json, os, math, shutil
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, geopandas as gpd, shapely, pyproj, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
from PIL import Image

D, C = sys.argv[1], sys.argv[2]; S = f'{C}/site'
for k in ('k', 'z'): os.makedirs(f'{S}/{k}', exist_ok=True)
ters = pyproj.Transformer.from_crs(32635, 4326, always_xy=True).transform
al = pd.read_pickle(f'{D}/alanlar.pkl'); al['geo'] = shapely.from_wkb(al.geometry.values)

R, karo, meta = [], {}, []
for f in sorted(glob.glob(f'{D}/sonuc_*.pkl')):
    r, k, m = pickle.load(open(f, 'rb')); R.append(r); meta.append(m)
    for t, e in k.items(): karo.setdefault((t[0] // 2, t[1] // 2), {}).setdefault(m['kod'], []).extend(e)     # 0,5 derecelik dosyalar
R = pd.concat(R, ignore_index=True)
R = R[R.il_icinde].copy()
yn = gpd.read_file(f'{D}/yanan.geojson').to_crs(32635).union_all(); shapely.prepare(yn)
NOKTA = R.pop('noktalar'); R['yanan_alana_m'] = [round(yn.distance(shapely.multipoints(p))) for p in NOKTA]
R['kisi'] = R.kisi.round().astype(int)                       # TÜİK 2025 kayıtlı nüfus, mahalle içinde konutlara eşit dağıtılır (nufus.py)
R['dolu'] = (R.konut * 3.08).round().astype(int)             # bütün konutlar doluysa (yazlık sezonu için üst sınır)
for a, b, k in (('x', 'y', 'giris'), ('bx1', 'by1', 'b1'), ('bx2', 'by2', 'b2'), ('mx', 'my', 'm')):
    R[f'{k}_boylam'], R[f'{k}_enlem'] = np.round(ters(R[a].values, R[b].values), 5)
R['apartman'] = R.kisi > 5 * R.konut.clip(lower=1)             # konut başına 5 kişiden çok: apartman dokusu, kırsal sayılmaz (seçim)
R['kisi_metre'] = np.where((R.baglanti_m >= 30) & ~R.apartman, R.kisi / R.baglanti_m, np.nan).round(2)      # 30 m altı: önce veri kontrolü, sıralamaya girmez
R['uyari'] = np.where(R.baglanti_m < 30, 'boşluk 30 m altında: önce haritada bak, harita çizim hatası olabilir', '')
# itfaiye ön elemesi: ölçülmüş en varsa 4 m eşiği (Binaların Yangından Korunması Hakkında Yönetmelik m.22), yoksa yol sınıfı
def itfaiye(en, sinif):
    if pd.notna(en): return f'geçer görünüyor (en {en:g} m)' if en >= 4 else f'dar (en {en:g} m)'
    if str(sinif).split('_')[0] in ('trunk', 'primary', 'secondary', 'tertiary'): return 'geçmesi beklenir (ana yol), ölçülmedi'
    return 'ölçülmeli (mahalle ya da köy yolu)' if sinif in ('residential', 'unclassified') else 'dar olabilir, ölçülmeli'
R['itfaiye'] = [itfaiye(a, b) for a, b in zip(R.yol_eni_m, R.yol_sinifi)]
# arazi ön elemesi: örtü; elle bakılan yerlerde TKGM tapu niteliği (parsel_kontrol.csv: b1_enlem,b1_boylam,arazi)
R['arazi'] = R.bosluk_ortusu.map({'ağaçlık/çalılık': 'ağaçlık: orman olabilir, OGM\'ye sorulmalı', 'tarım/otlak': 'tarım ya da otlak: özel mülk olabilir, tapuya bakılmalı', 'yapılaşmış': 'yapılı alan: özel mülk ya da sokak olabilir', 'çıplak/diğer': 'açık alan: tapuya bakılmalı'}).fillna('')
# dere, nehir, kanal geçişi: köprü ya da menfez ister (elenmez, işaretlenir)
import pyarrow.parquet as pq
R['dere'] = ''
if os.path.exists(f'{D}/su.parquet'):
    w = pq.read_table(f'{D}/su.parquet').to_pandas(); w = w[w['class'].isin(['stream', 'river', 'canal', 'drain', 'ditch', 'water', 'reservoir', 'lake', 'pond'])]
    ws = gpd.GeoSeries(shapely.from_wkb(w.geometry.values), crs=4326).to_crs(32635).values; v = R.baglanti_m.notna().values
    h = shapely.linestrings(np.stack([R.loc[v, ['bx1', 'by1']].values, R.loc[v, ['bx2', 'by2']].values], 1).astype(float))
    kes = np.zeros(len(h), bool); kes[np.unique(shapely.STRtree(np.asarray(ws)).query(h, predicate='intersects')[0])] = True
    R.loc[v, 'dere'] = np.where(kes, 'dere ya da kanal geçiyor: köprü ya da menfez gerekir', '')
pkf = f'{D}/parsel_kontrol.csv'
if os.path.exists(pkf):
    for q in pd.read_csv(pkf).itertuples():
        m = (R.b1_enlem.sub(q.b1_enlem).abs() < 2e-5) & (R.b1_boylam.sub(q.b1_boylam).abs() < 2e-5); R.loc[m, 'arazi'] = 'TKGM: ' + q.arazi
R['yer_no'] = R.groupby(['il', 'yerlesim', 'yerlesime_m'], sort=False).ngroup()

BUYUK = R[R.kirsal & (R.bina > 1500)].sort_values('bina', ascending=False)     # tek küme ilçe merkezi / yarımada ölçeğinde
K = R[R.kirsal & (R.bina <= 1500)].copy()
# aynı adlı yer noktası: (il, ilçe, ad)
g = K.groupby(['il', 'ilce', 'yerlesim'], dropna=False)
Y = g.agg(cep=('bina', 'size'), yapi=('bina', 'sum'), konut=('konut', 'sum'), kisi=('kisi', 'sum'), dolu=('dolu', 'sum'), puan=('oncelik', 'sum'),
          ikinci_yok_kisi=('kisi', lambda s: int(s[K.loc[s.index, 'baglanti_m'].isna()].sum())),
          en_iyi_kisi_metre=('kisi_metre', 'max'), yanan_m=('yanan_alana_m', 'min'), lat=('m_enlem', 'mean'), lon=('m_boylam', 'mean')).reset_index()
en = K.dropna(subset=['kisi_metre']).sort_values('kisi_metre', ascending=False).groupby(['il', 'ilce', 'yerlesim'], dropna=False).head(1)
Y = Y.merge(en[['il', 'ilce', 'yerlesim', 'baglanti_m', 'kisi', 'b1_enlem', 'b1_boylam', 'b2_enlem', 'b2_boylam', 'bosluk_ortusu', 'arazi', 'itfaiye', 'dere']].rename(columns={'kisi': 'en_iyi_kisi'}), how='left', on=['il', 'ilce', 'yerlesim'])
Y = Y.sort_values('puan', ascending=False).reset_index(drop=True)
Y['oncelik_sira'] = np.arange(1, len(Y) + 1)
Y['fayda_sira'] = Y.en_iyi_kisi_metre.rank(ascending=False, method='first')
# mahalle bölge kodu ve öncelik sınıfı (il içinde: ilk %10 A, sonraki %20 B, kalan C)
Y['sira_il'] = Y.groupby('il').cumcount()
n_il = Y.il.map(Y.il.value_counts())
Y['sinif'] = np.where(Y.sira_il < n_il * .10, 'A', np.where(Y.sira_il < n_il * .30, 'B', 'C'))
kod = {'İzmir': 'IZM', 'Manisa': 'MAN', 'Aydın': 'AYD', 'Denizli': 'DEN', 'Muğla': 'MUG', 'Afyonkarahisar': 'AFY', 'Kütahya': 'KUT', 'Uşak': 'USK'}
Y['bolge'] = [f'{kod[i]}-{s + 1:04d}' for i, s in zip(Y.il, Y.sira_il)]

# Excel + CSV
sut = {'oncelik_sira': 'Risk sırası', 'fayda_sira': 'En kısa yolla en çok kişi sırası', 'bolge': 'Bölge kodu', 'sinif': 'Öncelik sınıfı', 'il': 'İl', 'ilce': 'İlçe', 'yerlesim': 'En yakın yerleşim',
       'cep': 'Tek yola bağlı küme', 'yapi': 'Mahsur kalabilecek yapı', 'konut': 'Konut boyutunda yapı', 'kisi': 'Kişi (TÜİK 2025 nüfusuna göre)', 'dolu': 'Bütün evler doluysa kişi', 'ikinci_yok_kisi': 'İkinci yol bulunamayan kişi (450 m)',
       'baglanti_m': 'En verimli bağlantı (m, kuş uçuşu)', 'en_iyi_kisi': 'O bağlantının kurtardığı kişi', 'en_iyi_kisi_metre': 'Metre başına kişi', 'arazi': 'Boşluğun arazisi (ön eleme)', 'dere': 'Dere geçişi', 'itfaiye': 'Giriş yolundan itfaiye aracı geçer mi (ön eleme)', 'yanan_m': '2024-2026 yanan alana en yakın (m)', 'lat': 'Enlem', 'lon': 'Boylam', 'puan': 'Risk puanı'}
T = Y[list(sut)].rename(columns=sut)
T.to_csv(f'{C}/Ege_oncelik_listesi.csv', index=False, encoding='utf-8-sig')
cs = ['il', 'ilce', 'yerlesim', 'bina', 'konut', 'kisi', 'dolu', 'oncelik', 'kisi_metre', 'baglanti_m', 'arazi', 'dere', 'itfaiye', 'yol', 'yol_sinifi', 'yol_eni_m', 'orman_100m_bina_orani', 'poyraz_yonunde_orman', 'lodos_yonunde_orman', 'orman_asagida_egim_yuzde', 'yanan_alana_m', 'inis', 'giris_enlem', 'giris_boylam', 'b1_enlem', 'b1_boylam', 'b2_enlem', 'b2_boylam', 'uyari']
K.sort_values('oncelik', ascending=False)[cs].to_csv(f'{C}/Ege_tum_kumeler.csv', index=False, encoding='utf-8-sig')
with pd.ExcelWriter(f'{C}/Ege_oncelik_listesi.xlsx', engine='openpyxl') as x:
    O = T.groupby('İl').agg(**{'Yerleşim': ('Bölge kodu', 'size'), 'Mahsur kalabilecek yapı': ('Mahsur kalabilecek yapı', 'sum'), 'Kişi (TÜİK 2025 nüfusuna göre)': ('Kişi (TÜİK 2025 nüfusuna göre)', 'sum'), 'Bütün evler doluysa kişi': ('Bütün evler doluysa kişi', 'sum'), 'İkinci yol bulunamayan kişi': ('İkinci yol bulunamayan kişi (450 m)', 'sum')}).reset_index()
    O.to_excel(x, sheet_name='İl özeti', index=False)
    bs = {'il': 'İl', 'ilce': 'İlçe', 'yerlesim': 'En yakın yerleşim', 'bina': 'Yapı', 'kisi': 'Kişi (TÜİK 2025)', 'yol': 'Tek bağlantı yolu', 'baglanti_m': 'En kısa 2. bağlantı (m)', 'giris_enlem': 'Enlem', 'giris_boylam': 'Boylam'}
    BUYUK[list(bs)].rename(columns=bs).to_excel(x, sheet_name='Büyük kümeler', index=False)
    V = K[K.baglanti_m < 30].sort_values('kisi', ascending=False)
    V[list(bs)].rename(columns=bs).head(500).to_excel(x, sheet_name='Veri kontrolü (30 m altı)', index=False)
    T.head(500).to_excel(x, sheet_name='Risk sırası ilk 500', index=False)
    T.dropna(subset=['En kısa yolla en çok kişi sırası']).sort_values('En kısa yolla en çok kişi sırası').head(500).to_excel(x, sheet_name='En çok kişi ilk 500', index=False)
    for il in kod:
        T[T['İl'] == il].to_excel(x, sheet_name=il, index=False)
    pd.DataFrame({'Açıklama': [
        'Küme: dışarıya tek yol parçasıyla bağlı, en az 5 yapılık grup. O parça kapanırsa arkadakiler araçla çıkamaz.',
        'Kaynak: Overture Maps 2026-12-16 (yollar OpenStreetMap kökenli; binalar OSM + uydudan çıkarım), Copernicus DEM 30 m, ESA WorldCover 2021, Sentinel-2 2024-2026.',
        'Kırsal: İzmir dışında kümenin 1 km çevresinde 1500 yapıdan az olması; İzmir\'de daha önceki 921 kırsal mahalle listesi. 1500 yapıdan büyük kümeler ayrı sayfadadır (seçim).',
        'En kısa yolla en çok kişi: kişi / bağlantı uzunluğu. 30 m altındaki boşluklar harita hatası olabileceği için, konut başına 5 kişiden çok düşen yerler (apartman dokusu) kırsal sayılmadığı için bu sıralamaya alınmaz.',
        'Kişi = TÜİK 2025 mahalle/köy nüfusunun o mahalledeki 40-500 m2 tabanlı yapılara eşit dağıtılması. Mahalle toplamı TÜİK nüfusunu geçmez; hangi evde kaç kişi olduğu bilinmez.',
        'Bütün evler doluysa = aynı yapılar x 3,08 (TÜİK 2025 ortalama hane). Kıyı ve yazlık yerlerde yangın mevsimi için üst sınırdır; ahır ve depo da sayıldığı için yüksektir.',
        'İzmir dışında mahalle sınırı açık veride yoktur; yapı, aynı ilçede en yakın mahalle/köy noktasına yazılır. Sınırdaki yapılar komşuya kayabilir.',
        'İkinci bağlantı su üstünden, bina üstünden, otoyoldan ya da otoyola 40 m yakından geçemez.',
        'İtfaiye ve arazi sütunları ön elemedir. Ölçülmüş genişlik açık veride çok azdır; malik adı açık değildir. "TKGM" ile başlayanlara 30 Aralık 2026\'da Parsel Sorgu\'dan tek tek bakıldı; tapu niteliği malik demek değildir.',
        'Risk puanı = yapı x (1+orman yakınlığı) x (1+0,5 x poyraz/lodos yönünde orman) x (1+aşağı eğim/30). Katsayılar seçimdir.',
        'İkinci bağlantı kuş uçuşudur, yol projesi değildir; arazide bakılacak yerdir. Kesin karar için belediye, OGM ve Milli Emlak kaydı gerekir.',
        'Öncelik sınıfı il içinde: ilk %10 A, sonraki %20 B, kalanı C.']}).to_excel(x, sheet_name='Okuma kılavuzu', index=False)
    for ws in x.book.worksheets:
        ws.freeze_panes = 'A2'; ws.auto_filter.ref = ws.dimensions
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 110 if ws.title == 'Okuma kılavuzu' else 18
        for c in ws[1]: c.font = c.font.copy(bold=True)

# mahalle bölgeleri: yerleşim noktalarının Voronoi hücreleri, il sınırıyla kesilir
B = []
for il, y in Y.groupby('il'):
    k_ = [k for k, v in {'35': 'İzmir', '45': 'Manisa', '09': 'Aydın', '20': 'Denizli', '48': 'Muğla', '03': 'Afyonkarahisar', '43': 'Kütahya', '64': 'Uşak'}.items() if v == il][0]
    pol = shapely.union_all(al[(al.region == f'TR-{k_}') & (al.subtype == 'region')].geo.values)
    pts = shapely.points(y.lon.values, y.lat.values)
    hucre = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(pts), extend_to=pol))
    T_ = shapely.STRtree(hucre)
    for (i, r), p in zip(y.iterrows(), pts):
        j = T_.query(p, predicate='intersects')
        if not len(j): continue
        h = shapely.simplify(hucre[j[0]].intersection(pol).intersection(p.buffer(.03)), .0008)
        if h.is_empty: continue
        B.append((i, h))
poli = {}
for i, h in B:
    poli[i] = [[[round(a, 4), round(b, 4)] for b, a in shapely.get_coordinates(p.exterior)] for p in shapely.get_parts(h) if p.geom_type == 'Polygon']
yz = lambda v: None if pd.isna(v) else v
liste = [dict(b=r.bolge, s=r.sinif, il=r.il, ilce=yz(r.ilce), ad=r.yerlesim, ll=[round(r.lat, 5), round(r.lon, 5)], cep=int(r.cep), yapi=int(r.yapi), kisi=int(r.kisi), dolu=int(r.dolu), yok=int(r.ikinci_yok_kisi),
              rs=int(r.oncelik_sira), fs=None if pd.isna(r.fayda_sira) else int(r.fayda_sira), m=None if pd.isna(r.baglanti_m) else int(r.baglanti_m), mk=None if pd.isna(r.en_iyi_kisi) else int(r.en_iyi_kisi),
              ar=yz(r.arazi) or None, it=yz(r.itfaiye) or None, dr=1 if yz(r.dere) else None, ym=None if pd.isna(r.yanan_m) else int(r.yanan_m), p=poli.get(i, [])) for i, r in Y.iterrows()]
json.dump(liste, open(f'{S}/yerler.json', 'w'), ensure_ascii=False, separators=(',', ':'))

# il sınırları (genel görünümde kara parçası)
sn = {}
for k_, v in {'35': 'İzmir', '45': 'Manisa', '09': 'Aydın', '20': 'Denizli', '48': 'Muğla', '03': 'Afyonkarahisar', '43': 'Kütahya', '64': 'Uşak'}.items():
    pol = shapely.simplify(shapely.union_all(al[(al.region == f'TR-{k_}') & (al.subtype == 'region')].geo.values), .003)
    sn[v] = [[[round(b, 4), round(a, 4)] for a, b in shapely.get_coordinates(p.exterior)] for p in shapely.get_parts(pol) if p.area > 2e-4]
json.dump(sn, open(f'{S}/sinir.json', 'w'), ensure_ascii=False, separators=(',', ':'))

# 2024-2026 yanan alanlar (uydu, sahada doğrulanmadı)
yk = []
for g_ in gpd.read_file(f'{D}/yanan.geojson').to_crs(4326).geometry.values:
    for p_ in shapely.get_parts(shapely.simplify(g_.buffer(.0004).buffer(-.0007).buffer(.0003), .00012)):
        if p_.geom_type == 'Polygon' and not p_.is_empty:
            yk.append([[round(b, 5), round(a, 5)] for a, b in shapely.get_coordinates(p_.exterior)])
json.dump(yk, open(f'{S}/yanik.json', 'w'), separators=(',', ':'))

# yol karoları ve zemin resimleri
rasterlar_wc = sorted(glob.glob(f'{D}/wc_*.tif')); rasterlar_dem = sorted(glob.glob(f'{D}/dem_*.tif'))
def oku(dosyalar, w, s, e, n, W, H, yontem):
    out = np.zeros((H, W), np.float32)
    for f in dosyalar:
        with rasterio.open(f) as r:
            b = r.bounds
            if b.left >= e or b.right <= w or b.bottom >= n or b.top <= s: continue
            d = np.full((H, W), -9999, np.float32)
            reproject(rasterio.band(r, 1), d, dst_transform=from_bounds(w, s, e, n, W, H), dst_crs='EPSG:4326', resampling=yontem, dst_nodata=-9999)
            out = np.where(d > -9999, d, out)
    return out
RENK = {10: (150, 187, 138), 20: (186, 204, 158), 30: (226, 230, 200), 40: (243, 237, 214), 50: (232, 226, 218), 60: (232, 226, 214), 80: (170, 202, 224), 90: (180, 210, 200), 0: (170, 202, 224)}
from scipy.ndimage import gaussian_filter
merk = pyproj.Transformer.from_crs(4326, 3857, always_xy=True).transform
def zemin(w, s_, e, n, W, yol, kalite, kabart, yum):
    """Web haritasıyla birebir çakışan (EPSG:3857) arazi örtüsü ve kabartma resmi."""
    (x0, x1), (y0, y1) = merk([w, e], [s_, n]); H = int(round(W * (y1 - y0) / (x1 - x0))); T = from_bounds(x0, y0, x1, y1, W, H)
    def al_(ds, yon, bos):
        out = np.full((H, W), bos, np.float32)
        for f in ds:
            with rasterio.open(f) as r:
                b = r.bounds
                if b.left >= e or b.right <= w or b.bottom >= n or b.top <= s_: continue
                d = np.full((H, W), -9999, np.float32); reproject(rasterio.band(r, 1), d, dst_transform=T, dst_crs='EPSG:3857', resampling=yon, dst_nodata=-9999); out = np.where(d > -9999, d, out)
        return out
    wc = al_(rasterlar_wc, Resampling.mode if W < 3000 and (e - w) > 1 else Resampling.nearest, 0).astype(int); dem = al_(rasterlar_dem, Resampling.average if (e - w) > 1 else Resampling.bilinear, 0)
    img = np.full((H, W, 3), 238, np.float32)
    for k, c in RENK.items(): img[wc == k] = c
    img = gaussian_filter(img, (yum, yum, 0)); px = (x1 - x0) / W * math.cos(math.radians((s_ + n) / 2)); dy, dx = np.gradient(gaussian_filter(dem, 1.2), px)
    golge = np.clip(1 + (dx - dy) * kabart, .70, 1.13); su = (wc == 80) | (wc == 0)
    Image.fromarray(np.clip(np.where(su[..., None], img, img * golge[..., None]), 0, 255).astype(np.uint8)).save(yol, quality=kalite, optimize=True, progressive=True)
zemin(26.0, 36.25, 31.65, 39.95, 2600, f'{S}/z/genel.jpg', 95, 2.2, .8)
# genel görünüm: yalnız 8 ilin karası; il sınırları çizilir, dışarısı düz zemin
from rasterio.features import rasterize
im = np.asarray(Image.open(f'{S}/z/genel.jpg')).astype(np.float32); H_, W_ = im.shape[:2]; (x0, x1), (y0, y1) = merk([26.0, 31.65], [36.25, 39.95]); T_ = from_bounds(x0, y0, x1, y1, W_, H_)
il_ = al[al.subtype.eq('region') & al.region.isin([f'TR-{k}' for k in ('35', '45', '09', '20', '48', '03', '43', '64')])]
il_ = gpd.GeoSeries(il_.geo.values, crs=4326).to_crs(3857); no_ = rasterize([(g, i + 1) for i, g in enumerate(il_)], (H_, W_), transform=T_)
su_ = np.abs(im - np.array(RENK[80])).max(2) < 14; kara = (no_ > 0) & ~su_; kara = gaussian_filter(kara.astype(np.float32), .8)[..., None]
sn_ = ((no_ != np.roll(no_, 1, 0)) | (no_ != np.roll(no_, 1, 1))) & (no_ > 0) & ~su_; sn_ = np.clip(gaussian_filter(sn_.astype(np.float32), .9) * 2.2, 0, 1)[..., None]
golge_ = gaussian_filter(kara[..., 0], 7)[..., None] * .16
im = np.array([207, 222, 231]) * (1 - golge_) * (1 - kara) + im * kara; im = im * (1 - .75 * sn_) + np.array([88, 80, 66]) * .75 * sn_
Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(f'{S}/z/genel.jpg', quality=84, optimize=True, progressive=True)
os.makedirs(f'{S}/b', exist_ok=True); lonlat = [np.column_stack(ters(p[:, 0], p[:, 1])) for p in NOKTA[K.index]]; kn = {}
for (_, r), q in zip(K.iterrows(), lonlat):
    a_ = f'{math.floor(r.giris_enlem * 2)}_{math.floor(r.giris_boylam * 2)}'; kn.setdefault(a_, dict(n=[], g=[]))
    kn[a_]['n'].append(np.round(q[:, ::-1] * 1e5).astype(int))
    kn[a_]['g'].append([round(r.giris_enlem * 1e5), round(r.giris_boylam * 1e5), int(r.kisi), int(r.bina)] + ([] if pd.isna(r.baglanti_m) else [round(v * 1e5) for v in (r.b1_enlem, r.b1_boylam, r.b2_enlem, r.b2_boylam)]))
for a_, v in kn.items():
    P = np.vstack(v['n']); P = P[np.lexsort((P[:, 1], P[:, 0] // 300))]; P[1:] -= P[:-1].copy(); json.dump(dict(n=P.ravel().tolist(), g=v['g']), open(f'{S}/b/{a_}.json', 'w'), separators=(',', ':'))
for (la, lo), v in karo.items():
    ad = f'{la}_{lo}'
    json.dump(v, open(f'{S}/k/{ad}.json', 'w'), separators=(',', ':'))
    zemin(lo / 2, la / 2, (lo + 1) / 2, (la + 1) / 2, 2300, f'{S}/z/{ad}.jpg', 74, .7, .9)
ozet = dict(karo=sorted(f'{a}_{b}' for a, b in karo), bina=sorted(kn), il=[dict(il=m['il'], kod=m['kod'], yapi=m['yapi']) for m in meta],
            toplam=dict(yer=len(Y), yapi=int(Y.yapi.sum()), kisi=int(Y.kisi.sum()), dolu=int(Y.dolu.sum()), yok=int(Y.ikinci_yok_kisi.sum()), cep=int(Y.cep.sum()), tum_yapi=int(sum(m['yapi'] for m in meta))))
json.dump(ozet, open(f'{S}/ozet.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print(json.dumps(ozet['toplam'], ensure_ascii=False))
print(O.to_string(index=False))
print(T.head(10)[['İl', 'İlçe', 'En yakın yerleşim', 'Mahsur kalabilecek yapı', 'Kişi (TÜİK 2025 nüfusuna göre)']].to_string(index=False))
print(T.sort_values('En kısa yolla en çok kişi sırası').head(10)[['İl', 'İlçe', 'En yakın yerleşim', 'En verimli bağlantı (m, kuş uçuşu)', 'O bağlantının kurtardığı kişi']].to_string(index=False))
print('büyük küme', len(BUYUK)); print(BUYUK.head(8)[['il','ilce','yerlesim','bina','kisi','yol']].to_string(index=False))
print('30 m altı küme', int((K.baglanti_m < 30).sum()), 'kişi', int(K[K.baglanti_m < 30].kisi.sum()))
I = Y[Y.il == 'İzmir'].reset_index(drop=True); print(I.head(8)[['yerlesim','ilce','yapi','kisi','puan']].to_string()); print(I[I.yerlesim == 'Yıldızlar'][['ilce','cep','yapi','kisi','oncelik_sira']].to_string())
print('karo', len(karo), 'site MB', round(sum(os.path.getsize(p) for p in glob.glob(f'{S}/**/*', recursive=True) if os.path.isfile(p)) / 1e6, 1))
