# Görev: İzmir WUI Tahliye Projesi, Aşama 2 (Veri Toplama ve Ağ Hazırlığı)

Bu belge, projenin **ilk istemi (talimatı)** olarak kullanılır. Proje: "Orman–Kent Arayüzünde (WUI) Yangın Tahliye ve Darboğaz Analizi", İzmir.
Pilot alanlar: **Buca (Zafer, Yıldızlar, Kaynaklar çeperi)** ana pilot, **Bornova Yakaköy** karşılaştırma alanı.
Amaç: ağ analizi, tahliye simülasyonu ve 3B görselleştirme için **temiz, belgelenmiş, tekrarlanabilir** bir coğrafi veri tabanı kurmak. Bu aşamada simülasyon veya yangın modeli YOK.

## Çalışma kuralları (zorunlu)
1. **Veri uydurma yok.** Her sayı bir betik çıktısından gelmeli. Bulamadığın veriyi "bulunamadı" diye işaretle ve bana sor; tahmini değeri sessizce kullanma.
2. **Her varsayımı** `config.yaml` içinde `# VARSAYIM` etiketiyle tut ve `docs/DATA_LOG.md` içine yaz. Literatürden doğrulanması gerekenleri `TODO-LITERATUR` ile işaretle.
3. **Her veri kaynağı** için `docs/DATA_LOG.md` satırı: veri adı, kaynak/URL, indirme tarihi, lisans, çözünürlük/ölçek, işlenme biçimi. (OSM için ODbL atfı: © OpenStreetMap contributors.)
4. **Aşama aşama ilerle.** Her aşama sonunda dur, çıktıları özetle, hataları ve belirsizlikleri açıkça yaz, onayımı bekle.
5. Tüm betikler tekrar çalıştırılabilir olsun (`scripts/` altında numaralı: `01_...py`, `02_...py`; hepsini sırayla çalıştıran `run_all.py`). Rastgelelik varsa seed sabit.
6. Ortak koordinat sistemi: **EPSG:5253 (TUREF/TM27)**; görselleştirme için gerekirse EPSG:4326. Mesafe ve alan hesapları EPSG:5253'te yapılır.
7. Kişisel veri toplama. Yalnızca mahalle düzeyinde açık veri kullan.
8. Ağ erişimi veya lisans/hesap gerektiren bir kaynakta takılırsan (ör. Google Earth Engine) alternatifi dene, olmazsa bana bildir.

## Aşama 2.0: Kurulum
- `environment.yml` ile conda ortamı kur (`wui-izmir`). Kurulamayan paket varsa nedenini yaz.
- `config.yaml` dosyasını oku; parametreleri koda gömme, hep config'ten oku.

## Aşama 2.1: Çalışma alanı sınırları
- OSM'den (Overpass veya Geofabrik `turkey-latest`) **mahalle sınırları** (admin_level 9/10) al: Buca'dan Zafer, Yıldızlar, Kaynaklar; Bornova'dan Yakaköy. İsimleri Türkçe karakter ve yazım farklarına karşı kontrol et; bulunamazsa aday isimleri listele.
- OSM'den **orman/ağaçlık** alanları (`landuse=forest`, `natural=wood`) al.
- **WUI çeper bandı:** yerleşim alanı ile orman arasındaki mesafe ≤ `wui_buffer_m` (config) olan bina ve yol parçalarını işaretle. Çalışma alanı = seçili mahalleler ∪ WUI bandı içindeki alan.
- Çıktı: `data/processed/study_areas.gpkg` (katmanlar: mahalleler, orman, wui_bandi, calisma_alani), `outputs/maps/01_calisma_alani_*.png`.
- **Dur ve onay bekle.**

## Aşama 2.2: Yol ağı
- Her çalışma alanı için `osmnx` ile sürüş ağı al. **Tahliye çıkışları için sınırın dışına** `network_buffer_m` (config) kadar genişlet (ana yollar, otoyol bağlantıları görünsün).
- Kenar özellikleri: `highway`, `lanes`, `maxspeed`, `width`, `oneway`, `length`, eğim (2.4'ten sonra). Eksikleri config'teki varsayılanlarla doldur ve **hangi değerin tahmini olduğunu** `*_imputed` sütunuyla işaretle.
- Göstergeler (alan başına, `outputs/tables/yol_agi_ozet.csv`): düğüm/kenar sayısı, toplam yol km, yol sınıfı dağılımı, **çıkmaz sokak sayısı ve oranı** (derece 1 düğümler), **tek çıkışlı bölge** tespiti (çalışma alanı dışına çıkış sayısı), eksik genişlik/şerit oranı.
- **Köprü kenarlar ve eklem noktaları** (bir kenar/düğüm kapanınca ağ parçalanıyor mu?) hesapla ve haritala.
- Çıktı: `data/processed/roads_*.gpkg`, GraphML, haritalar.
- **Dur ve onay bekle.**

## Aşama 2.3: Bina ve nüfus
- OSM bina ayak izlerini al. `building:levels` eksikse mahalle medyanı ile doldur ve işaretle.
- TÜİK ADNKS mahalle nüfusunu bul (Zafer, Yıldızlar, Kaynaklar, Yakaköy; en güncel yıl). **Bulamazsan** `data/raw/nufus_giris.csv` şablonunu oluştur ve bana sor, değer uydurma.
- Nüfusu **bina taban alanı × kat sayısı** ile binalara dağıt (dasimetrik). Dağıtım yöntemini ve sınırlılığını belgele. Konut dışı binaları (OSM etiketine göre) ayır.
- Çıktı: `data/processed/buildings_*.gpkg` (tahmini nüfus sütunlu), alan başına özet tablo.
- **Dur ve onay bekle.**

## Aşama 2.4: Arazi ve yakıt
- **Copernicus GLO-30 DEM** (açık veri, örn. AWS Open Data) ile çalışma alanı + tampon için DEM indir. Eğim ve bakı üret. Yol kenarlarına **eğim (%)** ekle (düğüm yükseltilerinden).
- **Arazi örtüsü:** ESA WorldCover (10 m) birincil; CORINE alternatif. Orman/çalılık/tarım/yerleşim sınıfları.
- **2025 yanmış alan:** EFFIS yanmış alan poligonları veya Sentinel-2 dNBR ile Temmuz 2025 Buca ve Haziran 2025 Bornova yangın izlerini çıkar. Başaramazsan nedenini yaz.
- Çıktı: raster/vektör katmanlar `data/processed/`, haritalar.
- **Dur ve onay bekle.**

## Aşama 2.5: Doğrulama olay verisi
- `data/validation/events_2025.csv` şablonu hazır. Her olay için: tarih, tahliye edilen mahalle/ev sayısı, kapanan yollar, kaynak URL'si. Kaynaklarda bilgi yoksa **boş bırak**.
- Yeni kaynak bulursan ekle, mevcut satırları değiştirme (ben ekledim).

## Aşama 2.6: Kapanış raporu
- `docs/ASAMA2_RAPOR.md`: yapılanlar, çıktı dosyaları, **tüm varsayımlar**, bulunamayan veriler, hata/uyarılar, Aşama 3 için önerilen ilk adım.
- `docs/DATA_LOG.md` eksiksiz olmalı.

## Çıktı klasör yapısı
```
data/raw, data/processed, data/validation
scripts/01_...py ... , run_all.py
outputs/maps, outputs/tables
docs/DATA_LOG.md, docs/ASAMA2_RAPOR.md, docs/LIMITATIONS.md
config.yaml, environment.yml
```
