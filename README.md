# İzmir WUI Tahliye

İzmir'de orman-kent arayüzünde (WUI) orman yangını sırasında tahliye analizi. Yol ağı topolojisi ve kırılganlık, Rothermel/MTT yangın yayılımı, ERA5 hava verisi ve SUMO tahliye simülasyonu.

**Durum:** çalışma devam ediyor, sonuçlar nihai değil. Pilot alan Buca (Zafer, Yıldızlar, Kaynaklar), karşılaştırma alanı Bornova Yakaköy. Dijital ikiz planlanan sonraki adımdır.

- scripts/: numaralı analiz adımları (un_all.py ile başlangıç)
- src/: Rothermel, MTT, WAF modülleri
- 	ests/: birim testleri
- docs/: veri günlüğü, sınırlılıklar, rapor
- Kurulum: environment.yml veya equirements.lock.txt

Veriler (OSM, ERA5, FIRMS, Sentinel-2) kendi lisanslarına tabidir ve depoya dahil değildir.

Lisans: MIT (kod).
