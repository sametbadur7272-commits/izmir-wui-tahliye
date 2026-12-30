# Yangında yol kapanırsa kim çıkamaz?

Bir yerleşimin tek yolu yangında kapanırsa kaç kişi araçla dışarı çıkamaz ve ikinci çıkış nerede açılabilir? Bu depo soruyu iki ölçekte yanıtlar: Ege'nin 8 ilinde tarama, İzmir'de dört mahallede ayrıntılı yangın ve tahliye çalışması.

- **Ege karar ekranı (canlı):** https://claude.ai/artifact/J5WBR4CBqiUM2B3nsbJs9d
- **Proje sayfası ve video:** https://sametbadur.vercel.app/projeler/yangin-tahliye/
- **Dijital ikiz (canlı):** https://sametbadur.vercel.app/dijital-ikiz/

**Durum:** Ön tarama. Sahada doğrulanmadı, resmî tahliye planı değildir.

## Ege taraması (30 Aralık 2026)

| İl | Kırsal yerleşim | Tek yola bağlı yapı | Kişi (tahmin) |
|---|---:|---:|---:|
| İzmir | 859 | 142.951 | 278.798 |
| Muğla | 700 | 112.827 | 181.763 |
| Aydın | 706 | 82.402 | 133.024 |
| Manisa | 988 | 78.525 | 129.178 |
| Afyonkarahisar | 558 | 66.712 | 95.492 |
| Denizli | 597 | 52.475 | 71.516 |
| Kütahya | 685 | 64.270 | 66.088 |
| Uşak | 338 | 23.182 | 29.486 |
| **Toplam** | **5.431** | **623.344** | **985.345** |

Kişi sayısı, TÜİK 2025 mahalle ve köy nüfusunun yapılara eşit bölünmesidir. Yazlıkçılar dahil bütün evler doluysa toplam en çok 1,55 milyon olur.

Her yerleşim için iki sayfalık özet ve A3 pafta otomatik üretilir. Her ilin ilk 10 yeri [`paftalar_ege/`](paftalar_ege/) klasöründedir. Araç ve kullanımı: [`tek_yol/`](tek_yol/BENIOKU.md).

## Öne çıkan bulgular

- Buca Yıldızlar'da 873 kişinin yaklaşık 479'u arabayla yalnızca tek yoldan çıkabiliyor (%55).
- 76 metrelik bir bağlantı orada 128 kişiye ikinci çıkış olabilir. Dereyi geçer, köprü ister.
- Ağı bölen 191.164 yol parçası, 8 ilde PostGIS/pgRouting ile birebir aynı bulundu.
- Kaynaklar'daki en kötü denemede 45. dakikada çıkılınca 756 aracın 98'i çıkamıyor, 15. dakikada çıkılınca hepsi çıkıyor.

## İçerik

| Klasör | Ne var |
|---|---|
| `dijital_ikiz/` | Dört mahallenin tarayıcıda çalışan 3B yangın ve tahliye simülasyonu |
| `paftalar/` | Yıldızlar açıklama ve harita paftası (PDF ve görsel) |
| `scripts/` | Numaralı analiz adımları (01–59). `57`: karar paketi, `58b` ve `58i`: simülasyon paketleri, `59`: pafta bulgusunun kontrolü |
| `tek_yol/` | Ege tarama aracı, karar ekranının kodu, otomatik rapor ve Yıldızlar örneği |
| `paftalar_ege/` | 80 yer için otomatik üretilmiş 2 sayfa özet ve A3 pafta |
| `karar_paketi/` | Mahalle özeti, uyarı süresi eşikleri, darboğaz yollar (CSV ve GeoJSON) |
| `src/` | Rothermel, MTT ve rüzgâr azaltma modülleri |
| `tests/` | 22 birim testi |
| `docs/` | Veri günlüğü, sınırlılıklar, rapor |

## Çalıştırma

```bash
# Dijital ikiz
cd dijital_ikiz && python -m http.server 8000   # tarayıcıda http://localhost:8000

# Testler
pip install numpy scipy numba pytest
python -m pytest -q tests
```

Bütün analiz ortamı için `environment.yml` ya da `requirements.lock.txt` kullanılır. Ham veriler (OSM, ERA5, FIRMS, Sentinel-2) kendi lisanslarına tabi olduğu için depoda yok; hangi verinin nereden alındığı `docs/DATA_LOG.md` dosyasında yazılı.

## Sınırlılıklar

- Modeli 2025 Buca ve Menderes–Seferihisar yangınlarıyla sınadım: yanan alanın biçimi kısmen tuttu, **zamanlama doğrulanamadı**.
- Sahada kontrol edilmedi. Resmî tahliye planı değildir, acil durumda kullanılamaz.
- Yol genişliği, şerit ve hız bilgisi OSM'de eksik olan yerlerde varsayıma dayanır.
- Yol genişliği ve arazinin sahibi açık veride yoktur. İkinci çıkış çizgileri kuş uçuşudur, yol önerisi değildir.
- Nüfus yapılara eşit dağıtılır; ahır ve depo ayrılamaz. `scripts/59_yildizlar_tek_yol_kontrolu.py` önceki nüfus dağıtımıyla yazılmıştı, bu yüzden Yıldızlar payını %76–80 verir; güncel pay %55'tir.

## Kaynaklar ve lisans

Kod: MIT. Yol ve bina: © OpenStreetMap katkıcıları (ODbL); İzmir taramasında yapılar Overture Maps (ODbL). Arazi örtüsü: ESA WorldCover (CC BY 4.0). Yükselti: Copernicus DEM. İkizde three.js (MIT) kullanılır. Kod yapay zekâ desteğiyle yazıldı.

**In English:** If a settlement's only road closes in a wildfire, how many people cannot drive out, and where could a second way out go? A screening of 5,431 rural settlements in 8 Aegean provinces of Türkiye, with an interactive decision screen and automatic two-page briefs and A3 sheets, plus a detailed fire and evacuation study of four İzmir neighbourhoods. Draft; not verified in the field.
