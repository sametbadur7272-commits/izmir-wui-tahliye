# İzmir WUI Tahliye Karar Paketi (GÖREV 57)

Tüm coğrafi dosyalar **WGS84 (EPSG:4326)** koordinat sistemindedir.
Gizlilik ilkesi gereği bina veya hane düzeyinde nüfus verisi **bulunmamaktadır**; yalnızca mahalle toplamları verilmiştir.

## Dosyalar ve Sütunlar

### 1. `mahalle_sinirlari.geojson`
- `name`: Resmî mahalle adı.
- `mahalle`: Kısa mahalle adı (`Yakaköy`, `Zafer`, `Kaynaklar`, `Yıldızlar`).
- `toplam_nufus`: Mahalle toplam tahmini nüfusu (kişi; bina/hane detayı yoktur).
- `toplam_arac_ppv25`: 2,5 kişi/araç varsayımıyla toplam araç sayısı.

### 2. `yol_agi_sadelestirilmis.geojson`
- `u`, `v`: OSM başlangıç ve bitiş düğüm kimlikleri.
- `name`: Yol adı (eksikse `isimsiz`).
- `highway`: OSM yol sınıfı.
- `length`: Kenar uzunluğu (m).
- `area`: Çalışma bölgesi (`bornova_yakakoy`, `buca`).

### 3. `cikis_noktalari.geojson`
- `sink_node_id`: Güvenli çıkış (sink) düğüm kimliği.
- `area`: Çalışma bölgesi.

### 4. `dayanikli_darbogazlar_18.geojson`
Üç çıkış atama kuralının (`K0`, `K1`, `K2`) tamamında ilk 10'a giren **18 dayanıklı darboğaz kenarı**:
- `mahalle`, `eid`, `yol_adi`, `uzunluk_m`: Kimlik, yol adı ve uzunluk (m).
- `maks_kuyruk_arac_medyan`: Medyan maksimum kuyruk uzunluğu (araç, K0 H4 koşuları).
- `kuyruk_arac_dk_medyan`: Medyan kuyrukta geçen süre (araç-dk, K0 H4 koşuları).
- `lon`, `lat`: Kenar orta nokta koordinatları (WGS84).

### 5. `karar_ozet_mahalle_v3.csv`
Yalnızca rastgele (S5E hariç) 3 km tampon içindeki 500 noktadan üretilen tehdit eden yangın (`t0=90` dk'da `A+B>0`) eşik özeti:
- `mahalle`, `k`, `ruzgar`, `n_tehdit_rastgele`
- `kosullu_esik_t0_5pct`: `P90 ≤ %5` sağlayan en büyük `t0` (dk); sağdan sansürlü değerlerde `≥90` işareti korunur.
- `ci90_ga_dk`: 1000 bootstrap tekrarıyla %90 güven aralığı (dk).
- `yangın başlangıcından uyarıya en fazla süre (algılama dahil) [t_haz=10 dk / 15 dk]`: `eşik − hazırlık` (dk); 0 veya altı için `"uyarıyla tahliye için süre kalmıyor"`.
- `hazirlik_kaynagi`: Siam ve ark. (ort. 8,3 dk, %83 ≤ 15 dk).
- `algilama_gecikmesi_kaynagi`: `kaynak yok`.
- `t45_kosullu_p90_ab_pct`: `t0=45` dk'da koşullu P90 çıkamayan nüfus %.
- `sumo_fark_*`: `AB > 0` olan H4 koşularında `SUMO − 4.8` fark istatistikleri (yüzde puan).

### 6. `karar_k2_rastgele_vs_s5e.csv`
S5E dahil (500 nokta) vs yalnızca rastgele nokta karşılaştırması.

### 7. `karar_k3_mesafe_bandi_esik.csv`
Yalnızca rastgele noktalarda en yakın nüfuslu binaya uzaklık bandına (`0-500 m`, `500-1500 m`, `1500-3000 m`) göre eşikler (`n_tehdit < 30` ise `yetersiz örnek`).

### 8. `karar_t0_egrileri.csv`
Tehdit eden rastgele yangınlarda `t0 ∈ {0, 5, ..., 90}` dk için `A+B %` medyan, `P75` ve `P90` değerleri.
