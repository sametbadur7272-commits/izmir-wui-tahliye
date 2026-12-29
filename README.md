# İzmir orman kenarı mahallelerinde yangın tahliyesi

Orman yangınında yol kapanırsa kim çıkamaz? Yol ağı, yangın yayılımı (Rothermel/MTT), hava verisi (ERA5) ve araçla tahliye (SUMO) aynı çalışmada.

- **Dijital ikiz (canlı):** https://sametbadur.vercel.app/dijital-ikiz/
- **Proje sayfası:** https://sametbadur.vercel.app/projeler/yangin-tahliye/
- **Ana çıktı:** [Buca Yıldızlar için iki pafta](paftalar/) (açıklama ve harita)

**Durum:** Taslak. Sırada saha kontrolü ve kurum görüşmeleri var. Çalışılan yerler: Buca (Yıldızlar, Kaynaklar, Zafer) ve karşılaştırma için Bornova Yakaköy.

## İzmir geneli (28 Aralık 2026)

- **Harita (canlı):** https://sametbadur.vercel.app/izmir-tek-yol/
- 921 kırsal mahallenin 902'sinde veri yeterliydi; 610.143 yapının 141.283'ü (yaklaşık %23) tek yola bağlı çıktı. Sayılan şey kişi değil yapıdır; sahada doğrulanmadı.
- Tarama aracı: [`tek_yol/`](tek_yol/) (Python ve PostGIS, saha formu). Haritanın dosyaları: [`izmir_harita/`](izmir_harita/).

## Yıldızlar kapanan yol haritası

Bir yola dokununca kimin mahsur kaldığını gösteren harita: [`yildizlar_harita/`](yildizlar_harita/) · canlı: https://claude.ai/artifact/Xa6kLy4jf54Q6prtwBnhUp

## Öne çıkan bulgular

- Yıldızlar'da 873 kişinin tahminen 540–670'i arabayla yalnızca tek yoldan çıkabiliyor.
- 256 kısa yol bağlantısı denendi; 26 m ve 78 m'lik iki yer öncelikli önerildi.
- Kaynaklar'daki en kötü denemede 45. dakikada çıkılınca 756 aracın 98'i çıkamıyor, 15. dakikada çıkılınca hepsi çıkıyor.

## İçerik

| Klasör | Ne var |
|---|---|
| `dijital_ikiz/` | Dört mahallenin tarayıcıda çalışan 3B yangın ve tahliye simülasyonu |
| `paftalar/` | Yıldızlar açıklama ve harita paftası (PDF ve görsel) |
| `scripts/` | Numaralı analiz adımları (01–59). `57`: karar paketi, `58b` ve `58i`: simülasyon paketleri, `59`: pafta bulgusunun kontrolü |
| `tek_yol/` | Tek yola bağlı yerleşim tarama aracı ve dört mahallelik örnek |
| `izmir_harita/` | İzmir geneli tıklanabilir harita |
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
- İki paftayı çizen ve 256 kısa yol bağlantısını sıralayan özgün betikler elde yok. Ana bulguyu `scripts/59_yildizlar_tek_yol_kontrolu.py` ham yol verisinden yeniden hesaplar: Yıldızlar'da tek yola bağlı pay %76–80 (paftada %77), Kaynaklar %22–23 (%21), Yakaköy %37–39 (%38), Zafer %9–17 (%17). Aralık, nüfusun binalara nasıl dağıtıldığından gelir. Kısa yol sıralaması yeniden hesaplanmadı.

## Kaynaklar ve lisans

Kod: MIT. Yol ve bina: © OpenStreetMap katkıcıları (ODbL); İzmir taramasında yapılar Overture Maps (ODbL). Arazi örtüsü: ESA WorldCover (CC BY 4.0). Yükselti: Copernicus DEM. İkizde three.js (MIT) kullanılır. Kod yapay zekâ desteğiyle yazıldı.

**In English:** Which homes in İzmir's forest-edge neighbourhoods cannot get out by car if a road closes in a wildfire? Road network, fire spread, weather and evacuation simulation, with a 3D digital twin. Draft; timing not validated.
