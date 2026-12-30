-- Tek yola bağlı yerleşim taraması: PostGIS + pgRouting sürümü (tarama.py ile aynı mantık)
-- Beklenen tablolar:
--   yol (id bigserial, kaynak bigint, hedef bigint, ad text, sinif text, geom geometry(LineString, <metre CRS>))
--   bina(id bigserial, geom geometry(Point, <aynı CRS>))
--   cikis(dugum bigint)          -- alan sınırından dışarı çıkan yolların uç düğümleri
-- Aynı iki düğüm arasında birden çok yol varsa ayrı satır olarak kalmalı; pgr_bridges bunları köprü saymaz.
CREATE EXTENSION IF NOT EXISTS postgis; CREATE EXTENSION IF NOT EXISTS pgrouting;
SET work_mem = '512MB';
CREATE INDEX IF NOT EXISTS yol_g ON yol USING gist(geom); ANALYZE yol; ANALYZE bina;

-- Dışarıyı tek düğüm (-1) say: çıkış düğümleri çift hatla bağlanır, böylece kendileri köprü olmaz.
DROP TABLE IF EXISTS kenar;
CREATE TABLE kenar AS
  SELECT id, kaynak AS source, hedef AS target, 1.0::float8 AS cost, 1.0::float8 AS reverse_cost FROM yol WHERE kaynak <> hedef
  UNION ALL SELECT -2*row_number() OVER ()-1, dugum, -1, 1, 1 FROM cikis
  UNION ALL SELECT -2*row_number() OVER ()-2, dugum, -1, 1, 1 FROM cikis;

-- 1) Kapanınca ağı ikiye bölen yollar
DROP TABLE IF EXISTS kopru; CREATE TABLE kopru AS SELECT edge AS id FROM pgr_bridges('SELECT id, source, target, cost, reverse_cost FROM kenar');
-- 2) Köprüler çıkınca "dışarı"yla bağı süren güvenli ağ
DROP TABLE IF EXISTS guvenli;
CREATE TABLE guvenli AS WITH p AS (SELECT node, component FROM pgr_connectedComponents('SELECT id, source, target, cost, reverse_cost FROM kenar WHERE id NOT IN (SELECT id FROM kopru)'))
  SELECT node FROM p WHERE component = (SELECT component FROM p WHERE node = -1);
-- 3) Güvenli ağa değen köprüler = cep girişleri
DROP TABLE IF EXISTS giris;
CREATE TABLE giris AS SELECT k.id, CASE WHEN k.source IN (SELECT node FROM guvenli) THEN k.target ELSE k.source END AS ic
  FROM kenar k JOIN kopru USING (id) WHERE (k.source IN (SELECT node FROM guvenli)) <> (k.target IN (SELECT node FROM guvenli));
-- 4) Girişler çıkınca her cep ayrı bir parça olur
DROP TABLE IF EXISTS parca; CREATE TABLE parca AS SELECT node, component FROM pgr_connectedComponents('SELECT id, source, target, cost, reverse_cost FROM kenar WHERE id NOT IN (SELECT id FROM giris)');
-- 5) Her binayı en yakın yola bağla (en çok 300 m), cebe göre say. Büyük illerde de hızlı: iki düz birleştirme.
DROP TABLE IF EXISTS bagli;
CREATE TABLE bagli AS SELECT b.id AS bina, y.id AS yol, y.kaynak FROM bina b CROSS JOIN LATERAL
  (SELECT id, kaynak, geom FROM yol WHERE kaynak <> hedef ORDER BY yol.geom <-> b.geom LIMIT 1) y WHERE ST_DWithin(y.geom, b.geom, 300);
ANALYZE giris; ANALYZE parca; ANALYZE bagli;
DROP TABLE IF EXISTS cep;
CREATE TABLE cep AS
WITH ice AS (SELECT g.id AS giris, p.component FROM giris g LEFT JOIN parca p ON p.node = g.ic),
     say AS (
       SELECT giris, sum(n)::int AS bina FROM (
         SELECT b.yol AS giris, count(*) AS n FROM bagli b JOIN giris g ON g.id = b.yol GROUP BY 1          -- giriş yolunun üstündekiler
         UNION ALL
         SELECT i.giris, count(*) FROM bagli b JOIN parca p ON p.node = b.kaynak JOIN ice i ON i.component = p.component
          WHERE NOT EXISTS (SELECT 1 FROM giris g WHERE g.id = b.yol) GROUP BY 1) t
       GROUP BY 1)
SELECT s.giris, s.bina, y.ad, y.sinif, y.geom FROM say s JOIN yol y ON y.id = s.giris WHERE s.bina >= 5;
SELECT giris, bina, coalesce(nullif(ad,''),'(adsız)') AS yol, sinif FROM cep ORDER BY bina DESC LIMIT 20;
