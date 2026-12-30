# Ege Bölgesi için girdi indirme: python ege_indir.py <klasör> bina|yol|yer|su|alan|raster
# Yapı ve yol: Overture Maps. Ağaçlık: ESA WorldCover 2021. Yükseklik: Copernicus DEM 30 m.
import os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyarrow.fs as pafs, pyarrow.compute as pc, shapely

X0, Y0, X1, Y1 = 26.0, 36.25, 31.65, 39.95
REL = '2026-12-16.0'; B = 'overturemaps-us-west-2'
CA = '/root/.ccr/ca-bundle.crt'

def fs():
    return pafs.S3FileSystem(anonymous=True, region='us-west-2', proxy_options=os.environ.get('HTTPS_PROXY'),
                             tls_ca_file_path=CA, request_timeout=180, connect_timeout=30)

def dene(f, n=5):
    for d in range(n):
        try: return f()
        except Exception as e:
            err = e; time.sleep(3 * (d + 1))
    raise err

def parcalar(tema):
    pre = f'release/{REL}/{tema}/'; keys, tok = [], ''
    while True:
        t = dene(lambda: urllib.request.urlopen(f'https://{B}.s3.us-west-2.amazonaws.com/?list-type=2&prefix={pre}{tok}', timeout=60).read().decode())
        keys += re.findall(r'<Key>(.*?)</Key>', t); m = re.search(r'<NextContinuationToken>(.*?)</NextContinuationToken>', t)
        if not m: break
        tok = '&continuation-token=' + urllib.parse.quote(m.group(1), safe='')
    F = fs()
    def uygun(k):
        def g():
            with F.open_input_file(f'{B}/{k}') as f: md = pq.ParquetFile(f).metadata
            col = {md.row_group(0).column(i).path_in_schema: i for i in range(md.num_columns)}; out = []
            for j in range(md.num_row_groups):
                r = md.row_group(j); s = lambda c: r.column(col[c]).statistics
                if s('bbox.xmin').min <= X1 and s('bbox.xmax').max >= X0 and s('bbox.ymin').min <= Y1 and s('bbox.ymax').max >= Y0: out.append(j)
            return k, out
        return dene(g)
    with ThreadPoolExecutor(16) as ex: return [a for a in ex.map(uygun, keys) if a[1]]

def kutuda(t):
    bb = t['bbox'].combine_chunks(); x0, x1, y0, y1 = [bb.field(n) for n in ('xmin', 'xmax', 'ymin', 'ymax')]
    return t.filter(pc.and_(pc.and_(pc.less_equal(x0, X1), pc.greater_equal(x1, X0)), pc.and_(pc.less_equal(y0, Y1), pc.greater_equal(y1, Y0))))

def bina(D):
    S = parcalar('theme=buildings/type=building'); print(len(S), 'dosya', sum(len(a[1]) for a in S), 'parça', flush=True)
    F = fs()
    def oku(a):
        k, gs = a; hedef = f'{D}/bina/{os.path.basename(k)[:40]}.npz'
        if os.path.exists(hedef): return
        parca = []
        for i in range(0, len(gs), 4):
            def g():
                with F.open_input_file(f'{B}/{k}') as f:
                    return pq.ParquetFile(f, pre_buffer=True).read_row_groups(gs[i:i+4], columns=['bbox', 'geometry'], use_threads=False)
            t = kutuda(dene(g))
            geo = shapely.from_wkb(t['geometry'].to_numpy(zero_copy_only=False))
            c = shapely.get_coordinates(shapely.centroid(geo))
            alan = shapely.area(geo) * 111320 ** 2 * np.cos(np.radians(c[:, 1]))
            parca.append(np.column_stack([c, alan]))
        np.savez_compressed(hedef + '.tmp.npz', v=np.vstack(parca)); os.replace(hedef + '.tmp.npz', hedef)
        print(os.path.basename(hedef)[:12], sum(len(p) for p in parca), flush=True)
    os.makedirs(f'{D}/bina', exist_ok=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(oku, S))

def su(D):
    """Dere, nehir, göl, kanal: ikinci bağlantı bunları kesiyorsa köprü ya da menfez gerekir."""
    S = parcalar('theme=base/type=water'); print(len(S), 'dosya', flush=True); F = fs()
    def oku(a):
        def g():
            with F.open_input_file(f'{B}/{a[0]}') as f: return pq.ParquetFile(f, pre_buffer=True).read_row_groups(a[1], columns=['bbox', 'geometry', 'subtype', 'class'], use_threads=False)
        return kutuda(dene(g))
    with ThreadPoolExecutor(3) as ex: T = pa.concat_tables(list(ex.map(oku, S)))
    pq.write_table(T, f'{D}/su.parquet'); print(T.num_rows, flush=True)

def yol(D):
    S = parcalar('theme=transportation/type=segment'); print(len(S), 'dosya', flush=True); F = fs()
    def oku(a):
        k, gs = a; hedef = f'{D}/yol/{os.path.basename(k)[:40]}.parquet'
        if os.path.exists(hedef): return
        def g():
            with F.open_input_file(f'{B}/{k}') as f:
                return pq.ParquetFile(f, pre_buffer=True).read_row_groups(gs, columns=['bbox', 'geometry', 'subtype', 'class', 'names', 'width_rules', 'access_restrictions', 'road_surface'], use_threads=False)
        t = kutuda(dene(g)); t = t.filter(pc.equal(t['subtype'], 'road')); pq.write_table(t, hedef + '.tmp'); os.replace(hedef + '.tmp', hedef)
        print(os.path.basename(hedef)[:12], t.num_rows, flush=True)
    os.makedirs(f'{D}/yol', exist_ok=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(oku, S))

def yer(D):
    S = parcalar('theme=divisions/type=division'); F = fs(); T = []
    for k, gs in S:
        with F.open_input_file(f'{B}/{k}') as f:
            T.append(kutuda(pq.ParquetFile(f).read_row_groups(gs, columns=['bbox', 'names', 'subtype', 'country'])))
    t = pa.concat_tables(T); t = t.filter(pc.equal(t['country'], 'TR')); pq.write_table(t, f'{D}/yer.parquet'); print(t.num_rows, 'yer')

def alan(D):
    """İl ve ilçe sınırları (alanlar.pkl)."""
    S = parcalar('theme=divisions/type=division_area'); F = fs(); T = []
    for k, gs in S:
        with F.open_input_file(f'{B}/{k}') as f:
            T.append(kutuda(pq.ParquetFile(f).read_row_groups(gs, columns=['id', 'bbox', 'names', 'subtype', 'class', 'admin_level', 'region', 'division_id', 'geometry', 'country'])))
    t = pa.concat_tables(T); t = t.filter(pc.equal(t['country'], 'TR')).to_pandas()
    t['ad'] = [v['primary'] if v else '?' for v in t.names]
    t.drop(columns=['bbox', 'country']).to_pickle(f'{D}/alanlar.pkl'); print(len(t), 'sınır')

def raster(D):
    L = []
    for la in range(36, 40):
        for lo in range(26, 32):
            n = f'Copernicus_DSM_COG_10_N{la:02d}_00_E{lo:03d}_00_DEM'
            L.append((f'https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif', f'{D}/dem_{la}0{lo}.tif'))
    for la in (36, 39):
        for lo in (24, 27, 30):
            L.append((f'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N{la}E{lo:03d}_Map.tif', f'{D}/wc_N{la}E{lo:03d}.tif'))
    def al(a):
        u, h = a
        if os.path.exists(h): return
        try:
            with urllib.request.urlopen(u, timeout=600) as r, open(h + '.tmp', 'wb') as f:
                while b := r.read(1 << 20): f.write(b)
            os.replace(h + '.tmp', h); print(os.path.basename(h), os.path.getsize(h) >> 20, 'MB', flush=True)
        except urllib.error.HTTPError as e:
            print(os.path.basename(h), e.code, '(deniz karosu olabilir)', flush=True)
    with ThreadPoolExecutor(6) as ex: list(ex.map(al, L))

if __name__ == '__main__':
    D = sys.argv[1]; os.makedirs(D, exist_ok=True); t = time.time()
    for ne in sys.argv[2:]: {'bina': bina, 'yol': yol, 'yer': yer, 'su': su, 'alan': alan, 'raster': raster}[ne](D); print(ne, 'bitti', round(time.time() - t), 'sn', flush=True)
