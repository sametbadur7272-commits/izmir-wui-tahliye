"""KoboToolbox / ODK için saha formu (XLSForm) üretir. Kaynak: noktalar listesi. Kullanım: python form_uret.py"""
import openpyxl
from openpyxl.styles import Font
NOK=[('B','B geçidi, 3 ile 9 arası','38.31658, 27.23442','İki sokak birleşiyor mu, araba geçer mi?'),
('A','A hattı, 1 ile 8 arası','38.30919, 27.23381','Dere ne kadar geniş, köprü var mı?'),
('1','1 numara (70 bina)','38.30643, 27.22985','Dere geçişi sağlam mı?'),('1T','1 numaranın toprak yolu','38.30718, 27.23712','Arabayla geçilir mi, nereye çıkar?'),
('2','2 numara (55 bina)','38.31878, 27.23916','Tek yol mu, en dar yeri kaç metre?'),('2T','2 numaranın toprak yolu','38.31763, 27.23967','Arabayla geçilir mi, nereye çıkar?')]
NOK+=[(str(n),f'{n} numara ({b} bina)',k,'Tek yol mu, en dar yeri kaç metre?') for n,b,k in ((3,54,'38.31579, 27.23673'),(4,24,'38.31292, 27.23330'),(5,24,'38.31304, 27.23450'),(6,17,'38.31792, 27.23838'),(7,14,'38.30241, 27.22777'),(8,14,'38.31033, 27.23214'),(9,14,'38.31506, 27.23627'),(10,13,'38.31251, 27.26996'),(11,11,'38.33262, 27.26432'),(12,9,'38.31209, 27.23226'))]
NOK+=[('BM1','1. buluşma yeri, cami','38.31488, 27.23614','Kaç kişi ve kaç araç sığar?'),('BM2','2. buluşma yeri, okula yakın köşe','38.31062, 27.23233','Kaç kişi ve kaç araç sığar?'),('BM3','3. buluşma yeri, 2 numaranın yol başı','38.31902, 27.23939','Kaç kişi ve kaç araç sığar?'),('YENI','Listede olmayan yer','','Ne buldun?')]
S=[['type','name','label','hint','required','relevant','constraint','constraint_message','appearance','calculation','parameters']]
def r(t,n,l='',h='',req='',rel='',con='',cm='',app='',cal='',par=''): S.append([t,n,l,h,req,rel,con,cm,app,cal,par])
r('start','baslangic');r('today','tarih')
r('note','uyari','Tek başına gitme. Orman içine ve dereye girme. Evleri ve insanları izinsiz çekme. İsim ve sağlık bilgisi yazma.')
r('select_one tur','tur','Ne kaydediyorsun?',req='yes')
r('begin_group','yer_g','Yol ya da yer',rel="${tur}='yer'")
r('select_one yer','yer','Hangi yer?',req='yes',app='minimal')
r('calculate','yer_konum',cal="jr:choice-name(${yer},'${yer}')")
for k,_,ko,s in NOK: r('note','bak_'+k.lower(),s+(f' Konum: {ko}' if ko else ''),rel=f"${{yer}}='{k}'")
r('geopoint','konum','Bulunduğun nokta','Telefonun konumu bulmasını bekle, 10 metrenin altı yeter.',req='yes')
Y="not(starts-with(${yer},'BM'))"
r('select_one gecis','gecis','Araba geçer mi?',req='yes',rel=Y)
r('decimal','genislik','En dar yerin genişliği (metre)','Adımla ya da şerit metreyle ölç.',rel=Y,con='.>0 and .<=30',cm='0 ile 30 metre arasında olmalı')
r('select_one evethayir','itfaiye_geciyor','Buradan itfaiye aracı geçtiğini gören var mı?',rel=Y)
r('select_multiple engel','engel','Yolda ne var?',rel=Y)
r('select_one bag','baglanti','Yolun öbür ucu nereye çıkıyor?',rel=Y)
r('integer','kapasite','Kaç kişi rahat bekleyebilir?',rel="starts-with(${yer},'BM')",con='.>=0 and .<=5000',cm='0 ile 5000 arasında olmalı')
r('image','foto1','Fotoğraf 1','Yolu boydan boya göster.',par='max-pixels=1600');r('image','foto2','Fotoğraf 2',par='max-pixels=1600')
r('select_one uyum','uyum','Harita doğru mu?',req='yes');r('text','not_yer','Notun','Haritayla uyuşmayan her şeyi yaz, asıl bulgu o.',app='multiline');r('end_group','')
r('begin_group','muhtar_g','Muhtar görüşmesi',rel="${tur}='muhtar'")
r('integer','hane','Mahallede kaç hane var?',con='.>=0 and .<=5000',cm='0 ile 5000 arasında olmalı');r('integer','hane_yil','Kaçında yıl boyu oturuluyor?',con='.>=0 and (string-length(${hane})=0 or .<=${hane})',cm='Toplam haneden çok olamaz')
r('integer','arabasiz','Arabası olmayan kaç hane var?',con='.>=0 and (string-length(${hane})=0 or .<=${hane})',cm='Toplam haneden çok olamaz');r('integer','yardim','Yardımsız çıkamayacak kaç hane var?','Yalnızca sayı yaz.',con='.>=0 and .<=5000',cm='0 ile 5000 arasında olmalı')
r('select_multiple cepno','arabasiz_yer','Bu haneler en çok hangi numaralarda?');r('select_one evethayir','b_gecer','3 ile 9 arasından araba geçiyor mu?')
r('text','toprak_yol',"1 ve 2'nin toprak yolları nereye çıkıyor?",app='multiline');r('text','eski_yangin','2025 ve Temmuz 2026 yangınlarında kim, hangi yoldan çıktı?',app='multiline');r('select_one evethayir','guney_kapandi','Güney çıkışı kapandı mı?')
r('integer','besi','Kaç besi çiftliği var?',con='.>=0 and .<=500',cm='0 ile 500 arasında olmalı');r('text','hayvan','Hayvanlar yangında nasıl çıkarılıyor?',app='multiline');r('end_group','')
r('begin_group','kurum_g','Kurum görüşmesi',rel="${tur}='kurum'");r('select_one kurum','kurum','Hangi kurum?',req='yes')
r('decimal','itf_genislik','Aracınız için en az kaç metre yol gerekir?',rel="${kurum}='itfaiye'",con='.>0 and .<=15',cm='0 ile 15 metre arasında olmalı');r('text','itf_yol','Hangi yol sizi en çok zorluyor? Halk çıkarken siz nereden giriyorsunuz?',rel="${kurum}='itfaiye'",app='multiline')
r('select_one evethayir','plan_var','Bu mahalle için tahliye planı var mı?',rel="${kurum}='kaymakamlik' or ${kurum}='afad'");r('integer','duyuru_dk','Duyuru ile herkesin yola çıkması arasında kaç dakika geçiyor?',rel="${kurum}='kaymakamlik' or ${kurum}='afad'",con='.>=0 and .<=600',cm='0 ile 600 dakika arasında olmalı')
r('text','eksik','Bu iki sayfa hangi kararınızda işe yarar, neyi eksik?',app='multiline');r('select_one malik','malik_a','A hattındaki arazi kimin?',rel="${kurum}='belediye'");r('select_one evethayir','imar_yolu','A hattında imar yolu var mı?',rel="${kurum}='belediye'")
r('text','izin','Dere geçişi ya da yol için hangi izin gerekir, kim verir?',rel="${kurum}='belediye' or ${kurum}='dsi' or ${kurum}='izsu' or ${kurum}='ogm'",app='multiline');r('text','not_kurum','Notun',app='multiline');r('end_group','')
C=[['list_name','name','label']]
def c(l,*x): C.extend([l,a,b] for a,b in x)
c('tur',('yer','Yol ya da yer'),('muhtar','Muhtar görüşmesi'),('kurum','Kurum görüşmesi'));c('yer',*[(k,f'{k}: {a}' if k not in('YENI',) and not k.startswith('BM') and not k.isdigit() else a) for k,a,_,_ in NOK])
c('gecis',('evet','Evet, rahat'),('zor','Zor geçer'),('hayir','Hayır'));c('evethayir',('evet','Evet'),('hayir','Hayır'),('bilinmiyor','Bilinmiyor'))
c('engel',('yok','Engel yok'),('park','Park etmiş araç'),('kapi','Kapı ya da çit'),('dere','Dere, köprü yok'),('kopru','Köprü ya da menfez'),('cukur','Çukur, bozuk yüzey'),('dik','Dik yokuş'),('agac','Ağaç, dal'),('diger','Başka'))
c('bag',('cadde','Şehit Er Zeki Toker Caddesi'),('orman','Orman yolu'),('baska_mah','Başka mahalle'),('cikmaz','Çıkmaz'),('bilinmiyor','Bilinmiyor'));c('uyum',('dogru','Doğru'),('kismen','Kısmen'),('yanlis','Yanlış'))
c('cepno',*[(str(i),f'{i} numara') for i in range(1,13)]);c('kurum',('itfaiye','İtfaiye'),('kaymakamlik','Kaymakamlık'),('afad','AFAD'),('belediye','Belediye'),('dsi','DSİ'),('izsu','İZSU'),('ogm','Orman İşletme'));c('malik',('sahis','Şahıs'),('hazine','Hazine'),('belediye','Belediye'),('karma','Birden çok'),('bilinmiyor','Bilinmiyor'))
wb=openpyxl.Workbook();w=wb.active;w.title='survey'
def yaz(w,R):
    for i,x in enumerate(R):
        for j,v in enumerate(x): z=w.cell(i+1,j+1,v or None);z.font=Font(name='Arial',bold=i==0)
yaz(w,S);yaz(wb.create_sheet('choices'),C);yaz(wb.create_sheet('settings'),[['form_title','form_id','version','default_language'],['Yıldızlar saha formu','yildizlar_saha','20261228','Türkçe (tr)']])
for w in wb: 
    for col in 'ABCDEF': w.column_dimensions[col].width=26
wb['settings']['D1']=None;wb['settings']['D2']=None
wb.save('Yildizlar_Kobo_Formu.xlsx')
