#!/usr/bin/env python3
"""Bir listedeki her yerleşim için 2 sayfa özet + A3 pafta üretir.

Örnek: python toplu.py --veri ege --liste urun/Ege_oncelik_listesi.csv --il-basina 10 --cikti paftalar --is 2
       python toplu.py --veri ege --liste urun/Ege_oncelik_listesi.csv --il İzmir --il-basina 0        (0 = hepsi)
"""
import argparse, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
B = Path(__file__).resolve().parent
def uret(q):
    n, r, s = q; il, ilce, yer = r['İl'], r['İlçe'], r['En yakın yerleşim']; t = time.time()
    gecici = Path(s.cikti) / '.gecici' / f"{r['Bölge kodu']}"; hedef = Path(s.cikti) / il; hedef.mkdir(parents=True, exist_ok=True)
    k = [sys.executable, str(B / 'otomatik.py'), '--veri', s.veri, '--yer', yer, '--ilce', ilce, '--gelen', str(gecici / 'form'), '--cikti', str(gecici), '--bir-kez']
    c = subprocess.run(k, capture_output=True, text=True); ad = re.sub(r'[^\w -]', '', f"{r['Bölge kodu']} {ilce} {yer}"); tamam = 0
    for f in (gecici / yer).glob('*.pdf'): shutil.move(f, hedef / f"{ad} {'A3 pafta' if 'pafta' in f.name else '2 sayfa'}.pdf"); tamam += 1
    shutil.rmtree(gecici, ignore_errors=True); print(f"{'TAMAM' if tamam == 2 else 'OLMADI'} {ad} {time.time() - t:.0f} s", '' if tamam == 2 else c.stderr[-300:], flush=True); return tamam == 2
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--veri', required=True); a.add_argument('--liste', required=True); a.add_argument('--il'); a.add_argument('--il-basina', type=int, default=10); a.add_argument('--cikti', default='paftalar'); a.add_argument('--is', type=int, default=2, dest='sayi'); s = a.parse_args()
    d = pd.read_csv(s.liste).sort_values('Risk sırası'); d = d[d['İl'].eq(s.il)] if s.il else d; d = d.groupby('İl').head(s.il_basina) if s.il_basina else d
    with ThreadPoolExecutor(s.sayi) as h: o = list(h.map(uret, [(i, r, s) for i, r in d.iterrows()]))
    print(f'{sum(o)} / {len(o)} yer tamam'); shutil.rmtree(Path(s.cikti) / '.gecici', ignore_errors=True)
