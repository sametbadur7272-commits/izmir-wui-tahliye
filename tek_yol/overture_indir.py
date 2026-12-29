# Overture bina verisinden verilen kutuya dusen binalari indirir: python overture_indir.py cikti.parquet
import os,re,sys,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.fs as pafs, pyarrow.compute as pc
X0,Y0,X1,Y1=26.1,37.8,28.6,39.4; REL='2026-12-16.0'
B='overturemaps-us-west-2'; pre=f'release/{REL}/theme=buildings/type=building/'
keys=[]; tok=''
while True:
    t=urllib.request.urlopen(f'https://{B}.s3.us-west-2.amazonaws.com/?list-type=2&prefix={pre}{tok}',timeout=60).read().decode()
    keys+=re.findall(r'<Key>(.*?)</Key>',t)
    m=re.search(r'<NextContinuationToken>(.*?)</NextContinuationToken>',t)
    if not m: break
    tok='&continuation-token='+urllib.parse.quote(m.group(1),safe='')
fs=pafs.S3FileSystem(anonymous=True,region='us-west-2',proxy_options=os.environ.get('HTTPS_PROXY'),tls_ca_file_path='/root/.ccr/ca-bundle.crt',request_timeout=120,connect_timeout=30)
def uygun(k):
    for d in range(4):
        try:
            with fs.open_input_file(f'{B}/{k}') as f:
                md=pq.ParquetFile(f).metadata
            col={md.row_group(0).column(i).path_in_schema:i for i in range(md.num_columns)}
            out=[]
            for g in range(md.num_row_groups):
                r=md.row_group(g); s=lambda c:r.column(col[c]).statistics
                if s('bbox.xmin').min<=X1 and s('bbox.xmax').max>=X0 and s('bbox.ymin').min<=Y1 and s('bbox.ymax').max>=Y0: out.append(g)
            return k,out
        except Exception as e:
            err=e; time.sleep(3*(d+1))
    raise err
def oku(a):
    k,gs=a
    for d in range(4):
        try:
            with fs.open_input_file(f'{B}/{k}') as f:
                t=pq.ParquetFile(f,pre_buffer=True).read_row_groups(gs,columns=['bbox','geometry','sources'])
            bb=t['bbox'].combine_chunks()
            xmin,xmax,ymin,ymax=[bb.field(n) for n in ('xmin','xmax','ymin','ymax')]
            m=pc.and_(pc.and_(pc.less_equal(xmin,X1),pc.greater_equal(xmax,X0)),pc.and_(pc.less_equal(ymin,Y1),pc.greater_equal(ymax,Y0)))
            t=t.filter(m)
            ds=pa.array([(x[0]['dataset'] if x else '') for x in t['sources'].to_pylist()])
            return pa.table({'geometry':t['geometry'],'kaynak':ds})
        except Exception as e:
            err=e; time.sleep(3*(d+1))
    raise err
if __name__=='__main__':
    t0=time.time(); print(len(keys),'dosya',flush=True)
    with ThreadPoolExecutor(16) as ex: sec=[a for a in ex.map(uygun,keys) if a[1]]
    print(len(sec),'dosyada',sum(len(a[1]) for a in sec),'parca',round(time.time()-t0),'sn',flush=True)
    with ThreadPoolExecutor(6) as ex: T=list(ex.map(oku,sec))
    T=pa.concat_tables(T); pq.write_table(T,sys.argv[1])
    print(T.num_rows,'bina',pc.value_counts(T['kaynak']).to_pylist(),round(time.time()-t0),'sn')
