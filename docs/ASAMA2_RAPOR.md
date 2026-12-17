# İzmir WUI Tahliye Projesi — Aşama 2 Kapanış Raporu

## 1. Yapılanlar
- **Aşama 2.0 (Kurulum):** `wui-izmir/.venv` (Python 3.12) kuruldu, `environment.yml` paketleri `pip` ile yüklendi ve sürümler `requirements.lock.txt` dosyasına kaydedildi. Tüm parametreler `config.yaml` üzerinden okunmaktadır.
- **Aşama 2.1 (Çalışma Alanı Sınırları):** OSM `admin_level` 9/10 (Türkiye'de `admin_level=8`) sınırları ile Buca (`Zafer`, `Yıldızlar`, `Kaynaklar Merkez` — toplam 8314.7 ha) ve Bornova (`Yakaköy` — 3352.7 ha) alanları, orman poligonları (`landuse=forest` 86 poligon / 16414.82 ha; `natural=wood` 22 poligon / 92.66 ha) ve 200 m `wui_aday_bandi` üretildi. (Not: Yıldızlar'da `landuse=residential` oranı %23.6 çıksa da bina bazlı `Tree cover ≤200 m` oranı %90.70 olduğundan WUI kapsamındadır.)
- **Aşama 2.2 (Yol Ağı):** Her iki alan için 3000 m tamponlu OSM sürüş ağı (`EPSG:5253`) indirildi; eksik `maxspeed` ve `lanes` değerleri `config.yaml` varsayılanlarıyla doldurulup `*_imputed` işaretlendi. `retain_all=True` bileşen analizi, WUI+500 m alt ağı, anlamlı köprü (`min >= 5` düğüm) ve sınır geçen yollar çıkarıldı. Yakaköy için Kemalpaşa hariç hizmet alt ağı (167 düğüm, %34.73 çıkmaz, 16 anlamlı köprü) ayrıca hesaplandı; 58 çıkmazın 24'ü konut sokağı (`residential`: 20, `living_street`: 4 — **%14.37**), 34'ü `unclassified`dır.
- **Aşama 2.3 (Bina ve Nüfus):** OSM bina ayak izleri (`buca`: 3015 bina, `bornova_yakakoy`: 1566 bina) çekildi, konut/konut-dışı ayrımı yapıldı. TÜİK ADNKS nüfusu `data/raw/nufus_giris.csv` şablonunda kullanıcı girişini beklemektedir.
- **Aşama 2.4 (Arazi ve Yakıt):** Copernicus GLO-30 DEM (30 m) ve ESA WorldCover 10 m (2021 v200) indirildi; eğim/bakı rasterları, temiz uzunluk-ağırlıklı yol eğimleri (`<60 m`, `bridge=yes`, `tunnel=yes` hariç) ve `Tree cover >= 1 ha` yamalarına göre 100/200/500 m bina WUI tablosu üretildi.
- **Aşama 2.5 (Doğrulama Olay Verisi):** 27 Haziran 2025 Yakaköy ve 3-4 Temmuz 2025 Buca yangınları özetlenerek `outputs/tables/olaylar.csv` oluşturuldu.

## 2. Başlıca Çıktı Dosyaları
- **Vektör & Ağ:** `data/processed/study_areas.gpkg`, `roads_buca.gpkg/.graphml`, `roads_bornova_yakakoy.gpkg/.graphml`, `buildings_buca.gpkg`, `buildings_bornova_yakakoy.gpkg`
- **Raster:** `data/processed/dem_*.tif`, `slope_deg_*.tif`, `aspect_deg_*.tif`, `landcover_*.tif`
- **Tablolar:** `outputs/tables/yol_agi_ozet.csv`, `sinir_gecen_yollar.csv`, `bina_ozet.csv`, `arazi_ve_yol_egim_ozet.csv`, `arazi_ortusu_ozet.csv`, `wui_bina_karsilastirma.csv`, `wui_bina_treecover_1ha.csv`, `yol_egimi_temiz_ozet.csv`, `olaylar.csv`
- **Haritalar:** `outputs/maps/01_calisma_alani_*.png`, `02_yol_agi_*.png`, `02d_yakakoy_sokak_dokusu.png`, `02e_yakakoy_inceleme.png`, `04_arazi_*.png`
- **Betikler:** `scripts/01_calisma_alani.py` … `04b_ek_analizler.py` ve `scripts/run_all.py`

## 3. Tüm Varsayımlar (`# VARSAYIM`)
- `wui_buffer_m = 200 m`, `network_buffer_m = 3000 m`
- Eksik yol hızları (`default_speed_kmh`), şerit sayıları (`default_lanes`) ve şerit kapasiteleri (`lane_capacity_vph`) — `config.yaml` içinde `TODO-LITERATUR`
- Eksik bina kat sayıları: mahalle medyanı (hiç veri yoksa 1 kat)
- "Konut" tanımı: `building=yes` dahil ≥30 m² yapılar (etiketlerin %98.6–99.4'ü `building=yes`).
- Arazi/yol eğimi: GLO-30 bir DSM'dir ve 30 m çözünürlük <60 m kısa yol kenarlarında gürültü yaratır.

## 4. Bulunamayan / Tamamlanamayan Veriler ve Hatalar
- **TÜİK ADNKS mahalle nüfusu:** `data/raw/nufus_giris.csv` kullanıcı tarafından doldurulacak.
- **EFFIS 2025 yanmış alan:** Copernicus EFFIS WFS `502 Bad Gateway` hatası verdi (sonra tekrar denenecek).
- **Yakaköy dışı 833 binanın Kemalpaşa dağılımı:** `overpass-api.de` zaman aşımı (`ConnectTimeoutError`) nedeniyle tamamlanamadı.
- **Buca yangını kesin tahliye hane/kişi sayısı:** Açık kaynaklarda net sayı bulunamadı.

## 5. Aşama 3 İçin Önerilen İlk Adım
`data/raw/nufus_giris.csv` doldurulduktan sonra `03_bina_nufus.py` tekrar çalıştırılarak dasimetrik bina nüfusları üretilmeli, ardından `roads_*.graphml` üzerinde kapasite/hız/eğim ağırlıklı en kısa yol ve darboğaz (köprü kenar kapatma) tahliye simülasyonuna geçilmelidir.
