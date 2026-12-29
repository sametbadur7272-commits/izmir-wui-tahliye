# Tarama sonucunu (sonuc2.pkl) sinar ve Excel listesine yazar
import pickle, shutil, networkx as nx, numpy as np, pandas as pd, pyproj
D,M,ilc,bx,yn,G,XY=pickle.load(open('/home/claude/izmir/sonuc2.pkl','rb'))
P=D.dropna(subset=['mid']).copy(); P=P[P.mid.isin(M[M.yeterli].id)]
XYi={(round(v[0],3),round(v[1],3)):k for k,v in XY.items()}; kot=0
for _,r in P.sample(60,random_state=3).iterrows():
    a,b=r.giris_hat[0],r.giris_hat[-1]; u,v=XYi[(round(a[0],3),round(a[1],3))],XYi[(round(b[0],3),round(b[1],3))]
    d=dict(G[u][v]); G.remove_edge(u,v); kot+='DIS' in nx.node_connected_component(G,next(iter(r.ic_dugum))); G.add_edge(u,v,**d)
print('sinanan 60, kopmayan',kot)
bk=pyproj.Transformer.from_crs(32635,4326,always_xy=True).transform
R=P.groupby('mid').agg(tek=('bina','sum'),yer=('bina','size'),puan=('oncelik','sum'),en_buyuk=('bina','max'))
R['yok']=P[P.baglanti_m.isna()].groupby('mid').bina.sum(); R=R.fillna(0).sort_values('puan',ascending=False).join(M.set_index('id')[['ad','ilce','bina','uydu_pay']]).reset_index()
A=pd.DataFrame({'Sıra':range(1,len(R)+1),'İlçe':R.ilce,'Mahalle':R.ad,'Haritadaki yapı':R.bina,'Tek yola bağlı yapı':R.tek.astype(int),'Pay (%)':(100*R.tek/R.bina).round().astype(int),'Tek girişli yer':R.yer,'İkinci çıkışı görünmeyen yapı':R.yok.astype(int),'En büyük yer (yapı)':R.en_buyuk,'Uydudan çıkarılan yapı payı (%)':(100*R.uydu_pay).round().astype(int),'Öncelik puanı':R.puan.round()})
B=P.sort_values('oncelik',ascending=False).reset_index(drop=True); lo,la=bk(B.x.values,B.y.values); ad=M.set_index('id')
B2=pd.DataFrame({'Sıra':range(1,len(B)+1),'İlçe':ad.loc[B.mid.astype(int),'ilce'].values,'Mahalle':ad.loc[B.mid.astype(int),'ad'].values,'Yapı':B.bina,'Girişin konumu':[f'{y:.5f}, {x:.5f}' for x,y in zip(lo,la)],'Giriş yolu sınıfı':B.yol_sinifi,'Haritadaki yol eni (m)':B.yol_eni_m,'En kısa boşluk (m)':B.baglanti_m,'İkinci çıkış':np.where(B.baglanti_m.isna(),'450 m içinde yok',np.where(B.baglanti_m<15,'Haritada neredeyse birleşik, çizimi kontrol et','Sahada bakılacak boşluk')),'Ağaca 100 m içinde yapı (%)':(100*B.orman_100m_bina_orani).round(),'Ağaçlık yokuş aşağıysa eğim (%)':B.orman_asagida_egim_yuzde,'Yanık izine uzaklık (m)':B.yanan_alana_m,'Öncelik puanı':B.oncelik})
E=M[M.kirsal&~M.yeterli][['ilce','ad','bina']].rename(columns={'ilce':'İlçe','ad':'Mahalle','bina':'Haritadaki yapı'})
N=pd.DataFrame({'Not':['Taslak. Sahada doğrulanmadı. Yapı sayar (ev, ahır, depo ayrılmaz), kişi saymaz.',f'Kırsal mahalle {int(M.kirsal.sum())}, değerlendirilen {int(M.yeterli.sum())}. Kırsal: OpenStreetMap yapı yoğunluğu km2 başına 150 altı.','Yollar: OpenStreetMap. Yapılar: Overture Maps 2026-12-16 (OpenStreetMap + Microsoft). Ağaçlık: ESA WorldCover 2021. Eğim: Copernicus DEM 30 m.','Yanık izi: Sentinel-2, 2024-2026, ardışık yılların Eylül-Ekim görüntüleri (dNBR>0,27, en az 5 ha, yalnız ağaçlık ve çalılık). 2025 için EFFIS Buca yangın sınırının %79 ile örtüştü.','Öncelik puanı katsayıları seçimdir, ölçüm değil.']})
F='/home/claude/results/Izmir_Kirsal_Oncelik_Listesi.xlsx'
with pd.ExcelWriter(F,engine='openpyxl') as w:
    for n_,t in (('Oku',N),('Mahalleler',A),('Yerler',B2),('Verisi eksik',E)):
        t.to_excel(w,sheet_name=n_,index=False); ws=w.sheets[n_]; ws.freeze_panes='A2'
        for i,c in enumerate(t.columns): ws.column_dimensions[chr(65+i)].width=110 if n_=='Oku' else max(10,min(30,len(c)+3))
        for row in ws.iter_rows():
            for c in row:
                if isinstance(c.value,str) and c.value.startswith('='): c.data_type='s'
        if n_!='Oku': ws.auto_filter.ref=ws.dimensions
shutil.copy(F,'/home/claude/arac/')
print(len(A),len(B2),len(E)); print(A.head(5)[['Sıra','İlçe','Mahalle','Tek yola bağlı yapı','Pay (%)']].to_string(index=False)); print('genişliği bilinen giriş',int(B.yol_eni_m.notna().sum()),'/',len(B),'ikinci çıkışsız yer',int(B.baglanti_m.isna().sum()),'<15 m',int((B.baglanti_m<15).sum()))
