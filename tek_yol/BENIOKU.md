# Tek yola bağlı yerleşim tarama aracı

Soru: Hangi kırsal yerleşimde kaç bina tek yola bağlı ve en yakın ikinci çıkış nerede olabilir?

## Ege: 8 il, tek tık ekran ve otomatik rapor

| Dosya | Ne yapar? |
|---|---|
| `ege_indir.py` | Yol, yapı, yer adı, dere, yükseklik ve arazi örtüsü verisini indirir |
| `nufus.py` | TÜİK mahalle ve köy nüfusunu yapılara dağıtır |
| `pg_dogrula.py` | Taramayı 8 ilde PostGIS/pgRouting ile yeniden sayar |
| `yanan_ege.py` | 2024-2026 yanan alanları Sentinel-2'den çıkarır (`yanan_alan.py` ile) |
| `ege_tara.py` | İl il tarar, sonuç `sonuc_<il kodu>.pkl` |
| `paket.py` | Excel ve CSV listelerini ve harita ekranının verisini üretir |
| `bina_bicim.py`, `karo_bicim.py` | Yapıların gerçek taban biçimlerini indirir, dereler ile birlikte ekran karolarına yazar |
| `altlik_karo.py`, `altlik.js` | Ekranın altlığı: arazi örtüsü ve yükseklik; tarayıcıda her ölçekte keskin çizilir |
| `altlik_ciz.py` | Aynı altlığı paftalar için çizer |
| `ekran.html` | Yola tıkla ekranı; `paket.py` çıktısındaki `site/` klasörüne `index.html` adıyla konur |
| `otomatik.py` | Form verisi geldikçe 2 sayfa özet ve A3 paftayı yeniler |
| `toplu.py` | Listedeki yerler için 2 sayfa ve A3 paftayı toplu üretir (il, ilk N ya da hepsi) |
| `dogrula.py` | Aynı hesabı pgRouting ve OSMnx ile tekrarlar |

```
pip install geopandas networkx rasterio scipy shapely pyproj pandas pyarrow matplotlib reportlab openpyxl pillow
python ege_indir.py ege yer alan yol su raster bina
python yanan_ege.py ege
python ege_tara.py ege 35 45 09 20 48 03 43 64
python paket.py ege urun
python bina_bicim.py ege
python karo_bicim.py ege urun/site
python altlik_karo.py ege urun/site
cp ekran.html urun/site/index.html
cp altlik.js urun/site/
python -m http.server -d urun/site 8000        # ekran: http://localhost:8000
python toplu.py --veri ege --liste urun/Ege_oncelik_listesi.csv --il-basina 10 --cikti paftalar_ege
python otomatik.py --veri ege --yer Yıldızlar --ilce Buca --gelen gelen_formlar --cikti raporlar
```

`--parsel` ve `--durak` ile TKGM notları ve buluşma yerleri rapora eklenir (örnekler `ornek_yildizlar/` içinde). `dogrula.py` ve `yanan_ege.py` seçenekleri dosyaların başında yazılıdır. İzmir'de önceki 921 kırsal mahalle listesini korumak için `izmir_tara.py` çıktısı `ege` klasörünün yanındaki `izmir/sonuc.pkl` olmalıdır; yoksa İzmir de diğer illerin kuralıyla taranır.

Nüfus dosyaları: TÜİK MEDAS (biruni.tuik.gov.tr/medas), Adrese Dayalı Nüfus, "Belediye, köy ve mahalle nüfusları". Mahalle ve köy raporunu CSV indirip `ege/nufus/mahalle2025.csv` ve `ege/nufus/koy2025.csv` adıyla koy. Mahalle nüfusu, o mahalledeki konut boyutunda yapılara eşit bölünür; toplam TÜİK nüfusunu geçmez.

İkinci bağlantı su, bina ya da otoyol üstünden geçirilmez. Küçük dere kesilirse "köprü ister" diye işaretlenir.

Parselleri tek tek bakıp `ege/parsel_kontrol.csv` dosyasına yazabilirsin (b1_enlem, b1_boylam, arazi). TKGM Parsel Sorgu'nun arkasındaki servisten otomatik veri çekmek kullanım koşullarına aykırıdır.

Kobo: `python form_uret.py raporlar/Yıldızlar/cepler.csv` formu rapordaki numaralarla üretir. Formu Kobo'ya yükle, kayıtları CSV ("Question & choice names") olarak dışa aktar, `gelen_formlar` klasörüne koy; `otomatik.py` 2 sayfa ve A3 paftayı yeniler. Bu yol 30 Aralık 2026'da gerçek hesapla denendi. Anahtarla (`kobo.json`) doğrudan çekme denenmedi; anahtar yalnız kendi bilgisayarında durmalı.

## Yardımcı dosyalar

| Dosya | Ne yapar? |
|---|---|
| `tarama.py` | Tek yola bağlı yerleri bulan çekirdek kod; bir `.osm.pbf` dosyasıyla tek başına da çalışır |
| `tarama_postgis.sql` | Aynı taramanın PostGIS ve pgRouting sürümü |
| `rapor.py` | 2 sayfa özet ve A3 paftayı çizer (`otomatik.py` çağırır) |
| `form_uret.py`, `Yildizlar_Kobo_Formu.xlsx` | KoboToolbox saha formu |
| `ornek_yildizlar/` | 30 Aralık 2026 sonucu: özet, A3, küme listesi |

## Ne doğrulandı?

- Kapanınca ağı bölen 191.164 yol parçası, 8 ilde PostGIS/pgRouting ile birebir aynı çıktı. Küme sayısı 65.328'e karşı 65.322.
- Yıldızlar'da 394 yapı, 479 kişi tek yola bağlı. Karar ekranı, liste, rapor ve form aynı sayıları kullanır.
- Kobo akışı gerçek hesapla uçtan uca denendi.

Bunlar hesabı sınar, sahayla uyumu sınamaz.

## Öncelik puanı

`yapı × (1 + ormana 100 m içindeki yapı oranı) × (1 + 0,5 × poyraz ya da lodos yönündeki orman payı) × (1 + orman yokuş aşağıdaysa eğim/30)`

Katsayılar seçimdir, ölçüm değildir. 100 metre eşiği Avustralya BAL (AS 3959) yönteminden alındı.

## Bilinen eksikler

- Kişi sayısı kayıtlı nüfusun yapılara eşit bölünmesidir; hane sayımı değildir.
- Yol genişliği ve parsel sahibi açık veride yok. TKGM yalnız parselin niteliğini gösterir.
- Yapıların bir kısmı uydudan yapay zekâ ile çıkarılmış, hatalı olabilir. Eksik çizilmiş yol sonucu değiştirir.
- Orman zemini 2021 tarihlidir; sonradan yanan yerler ayrı katmandır ve puana girmez.
