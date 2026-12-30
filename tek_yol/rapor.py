#!/usr/bin/env python3
"""Taramanın sonucundan ve saha formundan otomatik çıktı üretir: 2 sayfa özet + A3 pafta.

Örnek : python rapor.py tarama --yerlesim Yakaköy --nufus 1606 --toplam-bina 1562 --kobo kobo_export.csv
--kobo : KoboToolbox > Data > Downloads, biçim CSV, "XML values and headers" seçilerek indirilen dosya (isteğe bağlı)
Kurulum: pip install geopandas matplotlib reportlab pandas
"""
import argparse, io
from datetime import date
from pathlib import Path
import geopandas as gpd, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib import font_manager as fm
from reportlab.lib.pagesizes import A3, A4, landscape
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
KIR, YES = '#C62828', '#00753A'
fd = Path(matplotlib.get_data_path())/'fonts/ttf'
pdfmetrics.registerFont(TTFont('N', str(fd/'DejaVuSans.ttf'))); pdfmetrics.registerFont(TTFont('K', str(fd/'DejaVuSans-Bold.ttf'))); pdfmetrics.registerFontFamily('N', normal='N', bold='K')
st = lambda **k: ParagraphStyle('s', **{**dict(fontName='N', fontSize=10.5, leading=15, spaceAfter=5), **k})
H1, H2, G, KU = st(fontName='K', fontSize=17, leading=21, spaceAfter=3), st(fontName='K', fontSize=12.5, leading=16, spaceBefore=8), st(), st(fontSize=9, leading=12, spaceAfter=0)
sayi = lambda v, b='': '-' if pd.isna(v) else f'{v:.0f}{b}'.replace('.', ',')

def kobo_oku(f):
    d = pd.read_csv(f, sep=None, engine='python', dtype=str); d.columns = [c.split('/')[-1] for c in d.columns]
    return d.loc[:, ~d.columns.duplicated()]

def harita(S, alt, en, boy, etiket=12):
    """Cepler ve ikinci çıkış aralıkları; en, boy santimetre. (resim, ölçek paydası) döner."""
    yol, bina = gpd.read_file(alt, layer='yol'), gpd.read_file(alt, layer='bina'); P = S.to_crs(yol.crs); K_ = Path(alt).parent
    gx, gy = P.geometry.x, P.geometry.y; ag = P.bina/P.bina.sum(); mx_, my_ = (gx*ag).sum(), (gy*ag).sum(); uz = np.hypot(gx-mx_, gy-my_); cek = P[uz <= max(1500, 2.2*np.median(uz))]
    kat = {a for a, *_ in __import__('pyogrio').list_layers(alt)}; mah = gpd.read_file(alt, layer='mahsur') if 'mahsur' in kat else None
    if mah is None: x0, y0, x1, y1 = cek.total_bounds
    else:      # evlerin %96'sı sığsın; uçtaki tek tük evler ölçeği bozmasın
        m_ = mah[mah.no.isin(cek.index+1)].geometry; x0, x1 = np.percentile(m_.x, (2, 98)); y0, y1 = np.percentile(m_.y, (2, 98))
        if len(m_) < 600 or (m_.x.max()-m_.x.min() < 1.35*(x1-x0) and m_.y.max()-m_.y.min() < 1.35*(y1-y0)): x0, y0, x1, y1 = m_.total_bounds
        g3 = P.geometry.iloc[:3]; x0, x1 = min(x0, g3.x.min()), max(x1, g3.x.max()); y0, y1 = min(y0, g3.y.min()), max(y1, g3.y.max())      # ilk üç giriş hep görünsün
    cx, cy = (x0+x1)/2, (y0+y1)/2; w = max(x1-x0+500, (y1-y0+500)*en/boy); w = np.ceil(w/(en/100)/500)*500*en/100; h = w*boy/en   # ölçek 500'ün katı
    f = plt.figure(figsize=(en/2.54, boy/2.54)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(cx-w/2, cx+w/2); ax.set_ylim(cy-h/2, cy+h/2); ax.set_facecolor('#F4F2E8'); ax.set_xticks([]); ax.set_yticks([])
    if (K_/'zemin.npz').exists():
        import altlik_ciz; W_ = int(en/2.54*200); ax.imshow(altlik_ciz.ciz(K_/'zemin.npz', cx-w/2, cx+w/2, cy-h/2, cy+h/2, W_, round(W_*boy/en)), extent=(cx-w/2, cx+w/2, cy-h/2, cy+h/2), zorder=0, interpolation='lanczos', aspect='auto')
    if 'su' in kat:
        su_ = gpd.read_file(alt, layer='su').cx[cx-w/2:cx+w/2, cy-h/2:cy+h/2]
        if len(su_): su_.plot(ax=ax, color='#4F97BD', lw=np.where(su_.nehir == 1, 1.7, 1.0), aspect=None, zorder=.4)
    harita.yanan = 'yanan' in kat
    if harita.yanan:
        yn = gpd.read_file(alt, layer='yanan'); yn.plot(ax=ax, color='#7D3B4F', alpha=.24, aspect=None, zorder=.5); yn.boundary.plot(ax=ax, color='#5B2A86', lw=1.1, ls=(0, (4, 2.5)), aspect=None, zorder=.6)
    Y = yol.cx[cx-w/2:cx+w/2, cy-h/2:cy+h/2]; an = Y.sinif.str.split('_').str[0].isin(['motorway', 'trunk', 'primary', 'secondary', 'tertiary'])
    for k, r, l in ((~an, '#77716A', 2.0), (~an, 'white', 1.2), (an, '#77716A', 3.4), (an, '#FFD766', 2.4)):
        if k.any(): Y[k].plot(ax=ax, color=r, lw=l, aspect=None)
    ince = w/en < 160 and 'bicim' in kat      # ölçek 1:16.000'den büyükse yapıların kendi biçimi, değilse nokta
    if ince:
        bi = gpd.read_file(alt, layer='bicim').cx[cx-w/2:cx+w/2, cy-h/2:cy+h/2]; bi[bi.no == 0].plot(ax=ax, color='#B9B0A4', edgecolor='#857B6F', lw=.3, aspect=None, zorder=3); bi[bi.no > 0].plot(ax=ax, color='#D0392F', edgecolor='#8F1A13', lw=.35, aspect=None, zorder=4)
    else: bina.cx[cx-w/2:cx+w/2, cy-h/2:cy+h/2].plot(ax=ax, color='#6E6259', markersize=1.6, marker='s', aspect=None)
    if mah is not None and not ince: mah.plot(ax=ax, color=KIR, markersize=5, marker='s', aspect=None, zorder=4)
    yazili = []
    for a_, g_ in sorted(((a, g) for a, g in zip(Y.ad, Y.geometry) if isinstance(a, str) and a not in ('', '(adsız)')), key=lambda q: -q[1].length):      # yol adları, her ad bir kez
        g_ = g_.intersection(__import__('shapely').box(cx-w/2*.9, cy-h/2*.9, cx+w/2*.9, cy+h/2*.9))
        if a_ in yazili or g_.is_empty or g_.geom_type != 'LineString' or g_.length < w*.05*en/17 or len(yazili) >= 14: continue
        m_ = g_.interpolate(.5, normalized=True); n_ = g_.interpolate(min(g_.length, g_.length*.5+15)); ac = np.degrees(np.arctan2(n_.y-m_.y, n_.x-m_.x)); ac = ac-180 if ac > 90 else ac+180 if ac < -90 else ac
        ax.text(m_.x, m_.y, a_, rotation=ac, ha='center', va='center', fontsize=6.5, color='#3A3530', zorder=5, path_effects=[pe.withStroke(linewidth=2.2, foreground='w')]); yazili.append(a_)
    import pyproj; t = pyproj.Transformer.from_crs(4326, yol.crs, always_xy=True).transform; dolu = []
    for i, r in enumerate(P.itertuples()):
        if not (cx-w/2 < r.geometry.x < cx+w/2 and cy-h/2 < r.geometry.y < cy+h/2): continue
        if i < etiket and not pd.isna(r.baglanti_m):
            a, b = t(r.b1_boylam, r.b1_enlem), t(r.b2_boylam, r.b2_enlem); ax.plot([a[0], b[0]], [a[1], b[1]], color=YES, lw=2.4, ls=(0, (2.2, 1.2)), zorder=6)
        ax.scatter(r.geometry.x, r.geometry.y, s=20+2.2*r.bina, color=KIR, alpha=.35, zorder=5, lw=0); ax.scatter(r.geometry.x, r.geometry.y, s=12, color=KIR, zorder=7)
        if i < etiket:
            for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1), (2, 0), (-2, 0), (0, 2), (0, -2)):   # boş yöne koy
                q = (r.geometry.x+dx*w/en*.45, r.geometry.y+dy*w/en*.45)
                if all(np.hypot(q[0]-o[0], q[1]-o[1]) > w/en*.75 for o in dolu): break
            dolu.append(q); ax.text(*q, str(i+1), ha='center', va='center', fontsize=10, fontweight='bold', color='white', zorder=9, bbox=dict(boxstyle='round,pad=.22', fc=KIR, ec='white', lw=1))
    for ad_, la_, lo_ in getattr(harita, 'durak', []):      # tahliye buluşma yerleri
        dx_, dy_ = t(lo_, la_); ax.scatter(dx_, dy_, s=95, marker='o', color='#0B4F9E', edgecolor='white', linewidth=1.5, zorder=11)
        ax.annotate(ad_, (dx_, dy_), (-13, 0), textcoords='offset points', ha='right', va='center', fontsize=9, fontweight='bold', color='white', zorder=11, bbox=dict(boxstyle='round,pad=.25', fc='#0B4F9E', ec='white', lw=1))
    L = min((50, 100, 200, 250, 500, 1000, 2000), key=lambda v: abs(v-w*.18)); u, v = cx-w/2+w*.03, cy-h/2+h*.03
    ax.plot([u, u+L], [v, v], color='#222', lw=3, zorder=10, solid_capstyle='butt'); ax.text(u, v+h*.012, f'{L} m', fontsize=9, zorder=10, path_effects=[pe.withStroke(linewidth=3, foreground='w')])
    ax.annotate('K', (cx+w/2-w*.035, cy+h/2-h*.02), (cx+w/2-w*.035, cy+h/2-h*.085), ha='center', fontsize=11, fontweight='bold', arrowprops=dict(arrowstyle='-|>', color='#222', lw=1.6), zorder=10)
    b = io.BytesIO(); f.savefig(b, dpi=200, format='jpg', pil_kwargs={'quality': 86, 'optimize': True}); plt.close(f); b.seek(0); dis_ = [str(i+1) for i, g in enumerate(P.geometry) if not (cx-w/2 < g.x < cx+w/2 and cy-h/2 < g.y < cy+h/2)]; harita.dis = f' {", ".join(dis_)} numara harita dışında.' if dis_ else ''; return b, round(w/(en/100)/500)*500

def main():
    a = argparse.ArgumentParser(description='2 sayfa özet ve A3 pafta üretir'); a.add_argument('klasor'); a.add_argument('--yerlesim', required=True); a.add_argument('--nufus', type=float); a.add_argument('--parsel', help='CSV: yerlesim, no, arazi (TKGM Parsel Sorgu notu)'); a.add_argument('--durak', help='CSV: ad, enlem, boylam (tahliye buluşma yerleri)'); a.add_argument('--toplam-bina', type=int); a.add_argument('--kobo'); a.add_argument('--ad', default=''); s = a.parse_args()
    K = Path(s.klasor); T = gpd.read_file(K/'cepler.geojson'); S = T[T.yerlesim == s.yerlesim].sort_values('oncelik', ascending=False).reset_index(drop=True)
    harita.durak = list(pd.read_csv(s.durak)[['ad', 'enlem', 'boylam']].itertuples(index=False, name=None)) if s.durak else []
    if S.empty: raise SystemExit(f"'{s.yerlesim}' bulunamadı. Olanlar: {', '.join(sorted(T.yerlesim.dropna().unique()))}")
    ko = kobo_oku(s.kobo) if s.kobo else None; tb = int(S.bina.sum()); kp = s.nufus/s.toplam_bina if s.nufus and s.toplam_bina else None; kk_ = 'kisi' in S and S.kisi.notna().all(); kp = kp or (True if kk_ else None)
    ki = lambda b, k=None: '-' if not kp else (f'{round(k)}' if k is not None else f'{5*round(b*kp/5)}'); topk = lambda: ki(tb, S.kisi.round().sum()) if kk_ else ki(tb)
    tar = date.today().strftime('%d.%m.%Y'); en = S.iloc[0]
    cz = lambda g: Paragraph(str(g), KU)
    def tablo(n, gen):
        R = [[cz(f'<b>{x}</b>') for x in ('No', 'Bina', 'Kişi*', 'Ormana 100 m içinde', 'En kısa boşluk', 'Girişin konumu')]]
        for i, r in S.head(n).iterrows(): R.append([cz(x) for x in (i+1, r.bina, ki(r.bina, r.kisi if kk_ else None), '%'+sayi(100*r.orman_100m_bina_orani) if 'orman_100m_bina_orani' in S else '-', sayi(r.baglanti_m, ' m') if not pd.isna(r.baglanti_m) else 'yok', f'{r.giris_enlem:.5f}, {r.giris_boylam:.5f}')])
        t = Table(R, colWidths=[g*cm for g in gen], repeatRows=1); t.setStyle(TableStyle([('LINEBELOW', (0, 0), (-1, -1), .4, colors.HexColor('#C9C6BC')), ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#EFEDE3')), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)])); return t
    arazi = []
    if s.parsel:
        pr = pd.read_csv(s.parsel); pr = pr[pr.yerlesim == s.yerlesim]
        if len(pr): arazi = [Paragraph('Arazi ve itfaiye aracı', H2)] + [Paragraph((f'• <b>{r.no} numara:</b> ' if str(r.no).isdigit() else '') + r.arazi, KU) for r in pr.itertuples()]
    F = [Paragraph(f'{s.yerlesim}: yol kapanırsa kim çıkamaz?', H1), Paragraph(f'Otomatik taslak, {tar}. ' + ('Saha formu işlendi.' if ko is not None else 'Sahada kontrol edilmedi.'), G),
         Paragraph('Sorun', H2), Paragraph(f'<b>{tb} bina</b>' + (f' ({s.toplam_bina} binanın %{100*tb/s.toplam_bina:.0f} kadarı)' if s.toplam_bina else '') + (f', yaklaşık <b>{topk()} kişi</b>,' if kp else '') + f' arabayla yalnızca tek yoldan çıkabiliyor. Bunlar {len(S)} ayrı girişe bağlı.', G),
         Paragraph('İlk bakılacak yer', H2), Paragraph(f'1 numara: {en.bina} bina tek girişe bağlı. ' + (f'Başka bir yola en kısa boşluk {en.baglanti_m:.0f} metre.' if not pd.isna(en.baglanti_m) else '450 metre içinde ikinci çıkış için uygun boşluk yok, uyarı buraya erken gitmeli.'), G),
         Paragraph('Neden bu sıra? Bina sayısı; ormana yakınlık, poyraz ya da lodos yönünde orman bulunması ve ormanın yokuş aşağıda kalmasıyla çarpılarak artırıldı. Katsayılar bizim seçimimiz.', G), Paragraph('Öncelik sırası', H2), tablo(8, (1, 1.4, 1.6, 3.2, 3, 5.6)), Spacer(1, 5),
         Paragraph('* TÜİK 2025 mahalle nüfusu evlere eşit bölündü; yazlıkçılar dahil değildir. En az 5 binalık ve yola 300 metreden yakın yerler sayıldı. "En kısa boşluk" kuş uçuşu, yol önerisi değil: arazi, dere ve mülkiyet sahada ve belediyede bakılmalı.' if kp else '"En kısa boşluk" kuş uçuşu, yol önerisi değil. Kişi sayısı için nüfus ve toplam bina girilmeli.', KU), *arazi, PageBreak(), Paragraph(f'{s.yerlesim}: harita ve saha bulguları', H1)]
    b, ol = harita(S, K/'altlik.gpkg', 17, 13.5); F += [Image(b, 17*cm, 13.5*cm), Paragraph(f'Ölçek 1:{ol:,}'.replace(',', '.') + '. Kırmızı daire: tek yola bağlı yerin girişi. Kırmızı yapılar: yol kapanırsa mahsur kalan binalar. Yeşil kesik çizgi: ikinci çıkış için en kısa boşluk. Yollar: OpenStreetMap. Binalar: OpenStreetMap ve uydudan çıkarım (Overture Maps). Zemin: ESA WorldCover ve Copernicus DEM.' + (' Mor kesik çizgi: 2024-2026 arasında yanan alan (Sentinel-2 uydusu); yeşil zemin 2021 tarihlidir.' if harita.yanan else '') + (' Mavi: tahliye buluşma yeri.' if harita.durak else '') + harita.dis, KU), Paragraph('Sahadan gelenler', H2)]
    if ko is None: F.append(Paragraph('Saha formu verisi henüz yok. Form doldurulunca bu bölüm kendiliğinden dolar.', G))
    else:
        g = lambda k: ko[k] if k in ko else pd.Series(index=ko.index, dtype=str)
        AD = dict(evet='geçiliyor', zor='zor geçiliyor', hayir='geçilmiyor'); n = 0
        for i in ko.index[g('tur') == 'yer']:
            v = lambda k: '' if pd.isna(g(k)[i]) else str(g(k)[i]).strip()
            p = [AD.get(v('gecis'), ''), f"en dar yeri {v('genislik').replace('.', ',')} m" + (' (itfaiye için 4 m gerekir)' if float(v('genislik')) < 4 else '') if v('genislik') else '', f"{v('kapasite')} kişi sığar" if v('kapasite') else '', v('not_yer').replace('<', '').replace('&', 've')[:140]]
            if n < 8: F.append(Paragraph(f"• <b>{v('yer')}</b>: " + '; '.join(x for x in p if x), KU)); n += 1
        for i in ko.index[g('tur') == 'muhtar']:
            F.append(Paragraph('• <b>Muhtar</b>: ' + ', '.join(f'{v} {t}' for k, t in (('hane', 'hane'), ('hane_yil', 'hanede yıl boyu oturuluyor'), ('arabasiz', 'hanenin arabası yok'), ('yardim', 'hane yardımsız çıkamaz'), ('besi', 'besi çiftliği')) if not pd.isna(v := g(k)[i])), KU))
    alt = lambda c, d: (c.setFont('N', 8), c.setFillColor(colors.HexColor('#666666')), c.drawString(2*cm, 1.1*cm, f'{s.yerlesim} | {tar} | Taslak' + (f' | {s.ad}' if s.ad else '')), c.drawRightString(d.pagesize[0]-2*cm, 1.1*cm, f'Sayfa {d.page}'))
    o1 = K/f'{s.yerlesim}_ozet.pdf'; SimpleDocTemplate(str(o1), pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=1.7*cm, bottomMargin=1.9*cm, title=f'{s.yerlesim} özet').build(F, onFirstPage=alt, onLaterPages=alt)
    b, ol = harita(S, K/'altlik.gpkg', 26, 24.2, 20); from reportlab.pdfgen import canvas
    o2 = K/f'{s.yerlesim}_pafta_A3.pdf'; W, H = landscape(A3); c = canvas.Canvas(str(o2), pagesize=(W, H)); c.setTitle(f'{s.yerlesim} pafta'); from reportlab.lib.utils import ImageReader
    c.setFont('K', 21); c.drawString(1.5*cm, H-2*cm, f'{s.yerlesim}: tek yola bağlı yerler ve ikinci çıkış için en kısa boşluklar'); c.setFont('N', 11); c.drawString(1.5*cm, H-2.75*cm, f'{tb} bina' + (f', yaklaşık {topk()} kişi' if kp else '') + f' tek yola bağlı. Ölçek 1:' + f'{ol:,}'.replace(',', '.') + f'. {tar}, taslak.')
    c.drawImage(ImageReader(b), 1.5*cm, 1.5*cm, 26*cm, 24.2*cm); c.rect(1.5*cm, 1.5*cm, 26*cm, 24.2*cm)
    t = tablo(20, (1.2, 1.4, 1.5, 2.1, 1.9, 3.9)); t.wrapOn(c, 12*cm, 22*cm); t.drawOn(c, 28.3*cm, H-3.9*cm-t._height)
    yy = H-3.9*cm-t._height-1.1*cm; c.setFont('K', 11.5); c.setFillColor(colors.black); c.drawString(28.3*cm, yy, 'Haritayı okuma'); yy -= .75*cm; c.setFont('N', 9.5)
    for tur_, ac_ in (('daire', 'Tek giriş. Kapanırsa arkası mahsur kalır'), ('kare', 'Mahsur kalan bina'), ('gri', 'Başka çıkışı olan bina'), ('hat', 'İkinci çıkış için bakılacak boşluk'), *((('durak', 'Tahliye buluşma yeri'),) if harita.durak else ()), ('orman', 'Orman, ağaçlık'), ('acik', 'Tarla, otlak, açık alan'), ('dere', 'Dere'), *((('yanan', 'Yanan alan, 2024-2026 (uydu)'),) if harita.yanan else ())):
        q = 28.7*cm; c.setLineWidth(.5); c.setStrokeColor(colors.HexColor('#888888'))
        if tur_ == 'daire': c.setFillColor(colors.HexColor('#E8A9A9')); c.circle(q, yy+3, 6, 0, 1); c.setFillColor(colors.HexColor(KIR)); c.circle(q, yy+3, 2.4, 0, 1)
        elif tur_ in ('kare', 'gri'): c.setFillColor(colors.HexColor('#D0392F' if tur_ == 'kare' else '#B9B0A4')); c.rect(q-3, yy, 6, 6, 0, 1)
        elif tur_ == 'dere': c.setStrokeColor(colors.HexColor('#4F97BD')); c.setLineWidth(1.6); c.line(q-9, yy+3, q+9, yy+3)
        elif tur_ == 'durak': c.setFillColor(colors.HexColor('#0B4F9E')); c.circle(q, yy+3, 4.5, 0, 1)
        elif tur_ == 'hat': c.setStrokeColor(colors.HexColor(YES)); c.setLineWidth(2); c.setDash(4, 2); c.line(q-9, yy+3, q+9, yy+3); c.setDash()
        else: c.setFillColor(colors.HexColor({'orman': '#BCD6A8', 'yanan': '#ABA38C'}.get(tur_, '#F7F2E2'))); c.rect(q-9, yy-1, 18, 9, 1, 1)
        c.setFillColor(colors.black); c.drawString(29.4*cm, yy, ac_); yy -= .62*cm
    if arazi:
        for z in arazi:
            wz, hz = z.wrap(11.8*cm, 20*cm); yy -= hz+3
            if yy < 5*cm: break
            z.drawOn(c, 28.3*cm, yy)
    p = Paragraph('Kırmızı daire: girişin yeri. Kırmızı yapılar: yol kapanırsa mahsur kalan binalar. Yeşil kesik çizgi: kuş uçuşu en kısa boşluk, yol önerisi değil. Yollar: OpenStreetMap. Binalar: OpenStreetMap ve uydudan çıkarım (Overture Maps). Zemin: ESA WorldCover (2021) ve Copernicus DEM.' + harita.dis + (' * TÜİK 2025 nüfusu evlere eşit bölündü.' if kp else ''), KU); p.wrapOn(c, 12*cm, 4*cm); p.drawOn(c, 28.3*cm, 1.6*cm); c.save(); print(o1, o2)
if __name__ == '__main__': main()
