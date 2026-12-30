# pgRouting ile bağımsız doğrulama (il il). Kullanım: python pg_dogrula.py <veri_klasörü> <il_kodu> [...]
# Aynı yol ağı ve binalar PostGIS'e yüklenir, tarama_postgis.sql çalıştırılır; köprüler networkx ile,
# cepler Python taramasının sonucu (sonuc_<kod>.pkl) ile karşılaştırılır.
import sys, os, io, pickle, time, glob, json
import numpy as np, pandas as pd, networkx as nx, shapely, pyarrow.parquet as pq, psycopg2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import tarama, ege_tara as E

DSN = os.environ.get('PG_DSN', 'dbname=dogrula user=cs password=yerel host=localhost')
SQL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tarama_postgis.sql')

def il(D, kod):
    t0 = time.time()
    al = E.alanlar(D); pol = shapely.union_all(al[(al.region == f'TR-{kod}') & (al.subtype == 'region')].geo.values)
    w, s, e, n = pol.bounds; w, s, e, n = w - .12, s - .1, e + .12, n + .1
    G, XY = tarama.ag_kur(E.yollar_oku(D, w, s, e, n), E.tr, (w, s, e, n))
    bx, _ = E.binalar_oku(D, w, s, e, n)
    no = {u: i + 1 for i, u in enumerate(G.nodes)}
    es = [e for e in G.edges if 'geom' in G.edges[e]]
    cikis = set()
    if 'DIS' in G:                                   # alan dışına çıkan yolların uçları
        for r in G['DIS']: cikis.add(no[r])
    c = psycopg2.connect(DSN); c.autocommit = True; k = c.cursor()
    k.execute('DROP TABLE IF EXISTS yol, bina, cikis, kenar CASCADE;'
              'CREATE TABLE yol(id bigint primary key, kaynak bigint, hedef bigint, ad text, sinif text, geom geometry(LineString,32635));'
              'CREATE TABLE bina(id bigserial primary key, geom geometry(Point,32635)); CREATE TABLE cikis(dugum bigint);')
    geo = [G.edges[e]['geom'] for e in es]; hx = shapely.to_wkb(shapely.set_srid(np.array(geo, object), 32635), hex=True, include_srid=True)
    f = io.StringIO()
    for i, ((u, v), h) in enumerate(zip(es, hx)): f.write(f'{i+1}\t{no[u]}\t{no[v]}\t\\N\t\\N\t{h}\n')
    f.seek(0); k.copy_from(f, 'yol')
    f = io.StringIO()
    for h in shapely.to_wkb(shapely.set_srid(shapely.points(bx), 32635), hex=True, include_srid=True): f.write(h + '\n')
    f.seek(0); k.copy_from(f, 'bina', columns=('geom',))
    f = io.StringIO(''.join(f'{d}\n' for d in cikis)); k.copy_from(f, 'cikis')
    k.execute(open(SQL).read())
    k.execute('SELECT id FROM kopru WHERE id > 0'); pg = {r[0] for r in k.fetchall()}
    br = {frozenset(e) for e in nx.bridges(G)}
    px = {i + 1 for i, e in enumerate(es) if frozenset(e) in br}
    k.execute('SELECT count(*), coalesce(sum(bina),0) FROM cep'); nc, nb = k.fetchone()
    R = pickle.load(open(f'{D}/sonuc_{kod}.pkl', 'rb'))[0]
    r = dict(il=E.ILLER[kod], yol_parcasi=len(es), bina=len(bx), kopru_pgrouting=len(pg), kopru_networkx=len(px),
             kopru_ortak=len(pg & px), cep_postgis=int(nc), cep_python=int(len(R)), bina_postgis=int(nb), bina_python=int(R.bina.sum()),
             saniye=round(time.time() - t0))
    print(json.dumps(r, ensure_ascii=False), flush=True); return r

if __name__ == '__main__':
    D = sys.argv[1]; out = [il(D, x) for x in sys.argv[2:]]
    pd.DataFrame(out).to_csv(f'{D}/pg_dogrulama_{"_".join(sys.argv[2:])}.csv', index=False)
