"""Mahsur kalabilecek yapıların ve yakın çevresindeki yapıların taban biçimlerini çıkarır (Overture Maps).
python bina_bicim.py ege  ->  ege/bicim/*.npz : c (merkez), t (1 mahsur, 0 komşu), p (köşeler), o (başlangıçlar)"""
import glob, os, pickle, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pyarrow.parquet as pq, shapely
from scipy.spatial import cKDTree
import ege_indir as I, ege_tara as E
D = sys.argv[1]; os.makedirs(f'{D}/bicim', exist_ok=True); M = []
for f in sorted(glob.glob(f'{D}/sonuc_*.pkl')):
    R = pickle.load(open(f, 'rb'))[0]; R = R[R.il_icinde & R.kirsal & (R.bina <= 1500)]; M.append(np.vstack(R.noktalar.values))
M = np.unique(np.round(np.vstack(M), 2), axis=0); T = cKDTree(M); print('mahsur', len(M), flush=True)
S = I.parcalar('theme=buildings/type=building'); F = I.fs(); print(len(S), 'dosya', flush=True)
def oku(q):
    k, g = q; h = f'{D}/bicim/{os.path.basename(k)[:16]}_{g}.npz'
    if os.path.exists(h): return
    def al():
        with F.open_input_file(f'{I.B}/{k}') as f: return pq.ParquetFile(f, pre_buffer=True).read_row_groups([g], columns=['bbox', 'geometry'], use_threads=False)
    t = I.kutuda(I.dene(al)); geo = shapely.from_wkb(t['geometry'].to_numpy(zero_copy_only=False)); del t
    c = shapely.get_coordinates(shapely.centroid(geo)); x, y = E.tr(c[:, 0], c[:, 1]); d = T.query(np.column_stack([x, y]), distance_upper_bound=120)[0]
    ok = np.isfinite(d); geo, c, d = geo[ok], c[ok], d[ok]
    if not len(geo): np.savez_compressed(h, c=np.zeros((0, 2))); return
    buyuk = shapely.get_type_id(geo) == 6; geo[buyuk] = [max(shapely.get_parts(z), key=lambda v: v.area) for z in geo[buyuk]]
    ext = shapely.simplify(shapely.polygons(shapely.get_exterior_ring(geo)), 1.2e-5); n = shapely.get_num_coordinates(ext) - 1; p, i = shapely.get_coordinates(ext, return_index=True)
    son = np.r_[np.where(np.diff(i))[0], len(i) - 1]; p = np.delete(p, son, axis=0)
    np.savez_compressed(h, c=c.astype(np.float64), t=(d < .05).astype(np.uint8), p=p, n=n.astype(np.int32)); print(h[-26:], len(c), int((d < .05).sum()), flush=True)
with ThreadPoolExecutor(3) as ex: list(ex.map(oku, [(k, g) for k, gs in S for g in gs]))
