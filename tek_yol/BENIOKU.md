# Tek yola bağlı yerleşim tarama aracı

Soru: Hangi kırsal yerleşimde kaç bina tek yola bağlı ve en yakın ikinci çıkış nerede olabilir?

| Dosya | Ne yapar? |
|---|---|
| `tarama.py` | OpenStreetMap dosyasını okur, tek yola bağlı yerleri bulur ve sıraya koyar |
| `tarama_postgis.sql` | Aynı taramanın PostGIS ve pgRouting sürümü |
| `rapor.py` | Tarama sonucundan 2 sayfa özet ve A3 pafta üretir, saha formunu ekler |
| `Yildizlar_Kobo_Formu.xlsx` | KoboToolbox saha formu, telefonda internetsiz çalışır |
| `form_uret.py` | Formu yeniden üretir (nokta listesi dosyanın başında) |
| `ornek_dort_mahalle/` | Yıldızlar, Kaynaklar, Zafer ve Yakaköy için gerçek sonuç |
| `overture_indir.py` | Overture Maps'ten yapıları indirir (haritada yapısı eksik mahalleler için) |
| `yanan_alan.py` | Sentinel-2'den yanan alan maskesi çıkarır |
| `izmir_tara.py`, `izmir_excel.py` | İzmir taramasını ve Excel listesini üretir (dosya yolları bu çalışmaya göre yazılı) |
| `altlik.py`, `harita_veri.py`, `izmir_harita/index.html` | Tıklanabilir haritayı üretir |

## Çalıştırma

```
pip install osmium geopandas networkx rasterio scipy shapely pyproj pandas matplotlib reportlab openpyxl
python tarama.py turkey-latest.osm.pbf --alan 26.1 37.8 28.6 39.4 --cikti izmir --dem dem.tif --orman worldcover.tif --yanan effis.geojson
python rapor.py izmir --yerlesim Yakaköy --nufus 1606 --toplam-bina 1562 --kobo kobo_export.csv
```

`--alan` sırası: batı, güney, doğu, kuzey. İl sınırı değil dikdörtgendir, komşu illerden yer de girer.

İki süzgeç kurum verisi gelince kullanılır: `--mulkiyet parsel.geojson` (`malik` alanı olan parsel dosyası; boşluğun kimin arazisinden geçtiğini yazar) ve `--arac-eni` (itfaiye aracının istediği en, metre; değeri belediyeden alınır). Açık veride ikisi de yok.

İzmir 28 Aralık 2026'da Overture yapılarıyla çalıştırıldı: 921 kırsal mahallenin 902'sinde veri yeterliydi, 610.143 yapının 141.283'ü tek yola bağlı çıktı. Sonuç `Izmir_Kirsal_Oncelik_Listesi.xlsx` dosyasında.

## Saha formu

KoboToolbox'ta yeni proje açarken "Upload an XLSForm" seçilip `Yildizlar_Kobo_Formu.xlsx` yüklenir. Veri indirirken CSV ve "XML values and headers" seçilir.

## Ne doğrulandı?

- Overture yapılarıyla İzmir çalıştırmasında Yıldızlar'ın en kalabalık iki yeri A ve B bağlantılarıyla aynı yerde çıktı (76 m ve 26 m). Mahallede pay %52 (756 yapının 394'ü), çünkü ahır ve depo da sayılıyor.
- Yıldızlar'da ilk on giriş, Python ve PostGIS sürümlerinde aynı yerlerde bulundu.
- İzmir sonucunda rastgele 60 yerin girişi kesildi, hepsinde yapılar dış yoldan koptu.
- Bütün binalar sayılınca pay Kaynaklar'da %21, Yakaköy'de %38 (önceki hesapla aynı), Zafer'de %19 (önce %17), Yıldızlar'da %74 (önce %77). Varsayılan ayar 5 binadan küçük yerleri ve yola 300 metreden uzak binaları saymaz, bu yüzden daha düşük çıkar.

## Öncelik puanı

`bina × (1 + ormana 100 m içindeki bina oranı) × (1 + 0,5 × poyraz ya da lodos yönündeki orman payı) × (1 + orman yokuş aşağıdaysa eğim/30)`

Katsayılar seçimdir, ölçüm değildir. 100 metre eşiği Avustralya BAL (AS 3959) yönteminden alındı.

## Bilinen eksikler

- Kişi ya da konut değil yapı sayar; ahır ve depo da girer.
- İzmir'de 6.631 yerin hiçbirinde giriş yolunun genişliği haritada yazılı değil; itfaiye süzgeci belediye verisi ister.
- Arazinin şahıs mı hazine mi olduğu açık veride yok.
- Yapıların bir kısmı uydudan yapay zekâ ile çıkarılmış, hatalı olabilir. Eksik çizilmiş yol sonucu değiştirir.
- 2025 yanan alan maskesi EFFIS Buca yangın sınırının %79'uyla örtüştü; 5 hektardan küçük yangınlar görünmez.
- Ege'nin İzmir dışındaki illeri henüz taranmadı.
- 15 metreden kısa boşluk çoğu zaman çizim kopukluğu olabilir.
