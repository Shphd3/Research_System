#!/usr/bin/env python3
"""Create editable inline-vector diagrams from verified implementation details.
Run audit.py first. No network. The font subset is embedded for consistent layout.
"""
from pathlib import Path
import base64, copy, io, json, math, csv, html
from xml.sax.saxutils import escape,quoteattr
from fontTools.ttLib import TTFont
from fontTools import subset
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.pens.cu2quPen import Cu2QuPen
import matplotlib
import logging
logging.getLogger('fontTools.subset').setLevel(logging.ERROR)
DIR=Path(__file__).resolve().parent
audit=json.loads((DIR/'forward-audit.json').read_text())
assert audit['parameters']==6558464 and audit['max_abs']<1e-10
fontdir=Path(matplotlib.get_data_path())/'fonts/ttf'
zhfont=Path('/data/250010109/tools/markdown-pdf/fonts/NotoSansCJKsc-Regular.otf')
W,H=1600,1090
MM=178
INK,GRAY,LINE,PALE,WHITE='#132d45','#425c72','#526c81','#eff3f7','#ffffff'
BORDER='#a2b4c3'
F,FS,FB='#924411','#fae8d4','#c3631c'
G,GS,GB='#134f87','#e2effa','#2270b3'
E,ES,EB='#006559','#dcf3ee','#148073'
FCLR=(F,FS,FB)
GCLR=(G,GS,GB)
ECLR=(E,ES,EB)
NCLR=(INK,PALE,LINE)
MCLR=(INK,WHITE,BORDER)
def bold_outline(glyph,strength=30):
    """Use FreeType's native outline emboldening on quadratic contours, before subsetting."""
    from PIL import _imagingft
    from ctypes import (CDLL,Structure,c_short,c_long,c_char,c_int,POINTER,byref)
    class Vec(Structure):
        _fields_=[('x',c_long),('y',c_long)]
    class Outline(Structure):
        _fields_=[('contours_count',c_short),('points_count',c_short),
            ('points',POINTER(Vec)),('tags',POINTER(c_char)),('contours',POINTER(c_short)),('flags',c_int)]
    n=glyph.numberOfContours
    if n==0:return
    p=len(glyph.coordinates)
    vertices=(Vec*p)(*(Vec(x,y) for x,y in glyph.coordinates))
    flags=(c_char*p)(*[int(v&1) for v in glyph.flags])
    ends=(c_short*n)(*glyph.endPtsOfContours)
    outline=Outline(n,p,vertices,flags,ends,0)
    fn=CDLL(_imagingft.__file__).FT_Outline_EmboldenXY
    fn.argtypes=[POINTER(Outline),c_long,c_long]
    fn.restype=c_int
    assert fn(byref(outline),strength,strength)==0
    for j,pt in enumerate(vertices):glyph.coordinates[j]=(pt.x-strength//2,pt.y-strength//2)

def font_subset(font_path,chars,zh=False,weight=400):
    font=TTFont(font_path,recalcTimestamp=False)
    valid=sorted({ord(c) for c in chars} & set(font.getBestCmap()))
    if not valid:return ''
    if zh:
        # Convert just the Chinese subset from cubic outlines to quadratic sfnt.
        # This keeps Chromium PDF text searchable and avoids Type 3 fonts.
        gl=font.getGlyphSet()
        names=['.notdef']+list(dict.fromkeys(font.getBestCmap()[v] for v in valid))
        metrics={n:font['hmtx'][n] for n in names}
        shapes={}
        for n in names:
            pen=TTGlyphPen(None)
            gl[n].draw(Cu2QuPen(pen,1,reverse_direction=True))
            shapes[n]=pen.glyph()
            if weight==700:
                bold_outline(shapes[n])
                shapes[n].recalcBounds(None)
                metrics[n]=(metrics[n][0],shapes[n].xMin)
        fb=FontBuilder(font['head'].unitsPerEm,isTTF=True)
        fb.setupGlyphOrder(names)
        fb.setupCharacterMap({v:font.getBestCmap()[v] for v in valid})
        fb.setupGlyf(shapes)
        fb.setupHorizontalMetrics(metrics)
        fb.setupHorizontalHeader(ascent=880,descent=-120)
        style='Bold' if weight==700 else 'Regular'
        fb.setupNameTable({'familyName':'Figure Han','styleName':style,
          'uniqueFontIdentifier':'FigureHan-'+style,'fullName':'Figure Han '+style,
          'psName':'FigureHan-'+style,'version':'Version 1.0',
          'copyright':font['name'].getDebugName(0) or '',
          'licenseDescription':font['name'].getDebugName(13) or '',
          'licenseInfoURL':font['name'].getDebugName(14) or ''})
        fb.setupOS2(sTypoAscender=880,sTypoDescender=-120,usWinAscent=880,usWinDescent=120,usWeightClass=weight,fsSelection=32 if weight==700 else 64,fsType=0)
        fb.setupPost()
        font=fb.font
        font['head'].macStyle=1 if weight==700 else 0
        font.recalcTimestamp=False
        font['head'].created=font['head'].modified=3800000000
    else:
        opts=subset.Options()
        opts.recalc_timestamp=False
        opts.name_IDs=['*']
        opts.name_languages=['*']
        sub=subset.Subsetter(options=opts)
        sub.populate(unicodes=valid)
        sub.subset(font)
    out=io.BytesIO();font.flavor='woff';font.save(out)
    return base64.b64encode(out.getvalue()).decode('ascii')
def fonts(chars):
    sources=[fontdir/'DejaVuSans.ttf',fontdir/'DejaVuSans-Bold.ttf',zhfont]
    maps=[set(TTFont(s).getBestCmap()) for s in sources]
    latin=set(chars)&{chr(v) for v in (maps[0]&maps[1])}
    han=set(chars)-latin
    missing={c for c in han if ord(c) not in maps[2] and c not in '\n\t'}
    if missing:raise ValueError(('missing characters',missing))
    css=''
    for i,(face,bold,src) in enumerate([('FigureLatin',400,sources[0]),('FigureLatin',700,sources[1]),('FigureHan',400,sources[2]),('FigureHan',700,sources[2])]):
        val=font_subset(src,latin if i<2 else han,i>=2,bold)
        if val: css+=f"""@font-face{{font-family:{face};font-weight:{bold};font-style:normal;src:url('data:font/woff;base64,{val}') format('woff')}}"""
    return css
def point(a,b):return f'{a:g} {b:g}'
class Diagram:
    def __init__(self,lang):
        self.lang=lang
        self.zh=lang=='zh'
        self.path=[]
        self.chars=set()
        self.serial=0
        self.tally=[]
    def t(self,en,zh):return zh if self.zh else en
    def emit(self,s):self.path.append(s)
    def rect(self,x,y,w,h,fill=WHITE,stroke='none',sw=2.6,r=8,css=''):
        self.emit(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {css}/>')
    def circle(self,x,y,r,fill=WHITE,stroke='none',sw=2.6):
        self.emit(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    def text(self,x,y,s,n=24,b=False,color=INK,anchor='middle',mw=None,custom=''):
        t=str(s);self.chars.update(t)
        n=max(n,22.4)
        self.serial+=1
        self.tally.append((self.serial,t,n,x,y))
        # Vertical alignment uses the optical center of Latin and Han capitals.
        y2=y+n*(.362 if not any(ord(c)>=0x3000 for c in t) else .355)
        attr=f'data-max="{mw}"' if mw else ''
        self.emit(f'<text data-n="{self.serial}" x="{x}" y="{y2:.2f}" text-anchor="{anchor}" fill="{color}" font-size="{n}" font-weight="{700 if b else 400}" {attr} {custom}>{escape(t)}</text>')
    def line(self,points,c=LINE,w=3,arr=True,rounds=False):
        pts=list(points)
        head=''
        if arr:
            (x0,y0),(x,y)=pts[-2:]
            dx=x-x0;dy=y-y0;length=(dx*dx+dy*dy)**.5
            dx/=length;dy/=length
            back=min(12.5,length*.78)
            side=back*.47
            xb=x-back*dx;yb=y-back*dy
            pts[-1]=(xb+dx*1.2,yb+dy*1.2)
            head=f'<path d="M{point(x,y)} L{point(xb-dy*side,yb+dx*side)} L{point(xb+dy*side,yb-dx*side)} Z" fill="{c}"/>'
        d='M'+point(*pts[0])+' '+ ' '.join('L'+point(*p) for p in pts[1:])
        self.emit(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round"/>'+head)
    def plus(self,x,y,r=14):
        self.circle(x,y,r,WHITE,INK,2.7)
        self.line([(x-7,y),(x+7,y)],INK,2.6,False)
        self.line([(x,y-7),(x,y+7)],INK,2.6,False)
    def state(self,x,y,name,palette,r=24):
        c,fill,stroke=palette
        self.circle(x,y,r,fill,stroke,2.8)
        self.text(x,y,name,27,True,c,mw=2*r-6)
    def arrow(self,x1,y1,x2,y2,c=LINE,w=3):
        self.line([(x1,y1),(x2,y2)],c,w)
    def tag(self,x,y,letter,label):
        self.text(x,y,letter,35,True,INK,anchor='start')
        self.text(x+46,y,label,29,True,INK,anchor='start')
    def mask(self,x,y,local=False,unit=6):
        # Continuous geometry with 16/256 band width. One guide every 32 positions.
        edge=unit*12
        w=edge/16
        self.rect(x,y,edge,edge,'#e0e7ee',r=.1)
        closed=f'L{x+edge-w} {y+edge} L{x} {y+w}' if local else f'L{x} {y+edge}'
        self.emit(f'<path d="M{x} {y} L{x+edge} {y+edge} {closed} Z" fill="{FB if local else GB}"/>')
        for j in range(1,8):
            step=j*edge/8
            self.line([(x+step,y),(x+step,y+edge)],WHITE,.9,False)
            self.line([(x,y+step),(x+edge,y+step)],WHITE,.9,False)
    def group(self,name):
        self.emit(f'<g id="{self.lang}-{name}">')
    def done(self):self.emit('</g>')
    def svg(self):
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{MM}mm" height="{MM*H/W:.5f}mm" role="img" aria-labelledby="{self.lang}-title {self.lang}-desc" lang="{self.lang}">
<title id="{self.lang}-title">{self.t('Three-layer causal MoE with a two-source query in each final-layer head','三层因果 MoE 与末层每头的双来源查询')}</title>
<desc id="{self.lang}-desc">{self.t('Layer one attends to at most 16 tokens. Layer two uses the full prefix. The last layer joins 32 local and 32 prefix query coordinates within each head. Keys use the prefix and values use token embeddings. Each layer adds attention and MoE outputs through separate residual connections.','第一层读最近 16 个词元，第二层读完整前缀。末层每头拼接 32 维局部查询和 32 维前缀查询。键取自第二层，值来自输入嵌入。每层分别加回注意力和专家输出。')}</desc>
<defs><style>{fonts(self.chars)} text{{font-family:FigureLatin,FigureHan,'DejaVu Sans','Noto Sans CJK SC',sans-serif;font-kerning:normal}}</style></defs>
{chr(10).join(self.path)}
</svg>"""


def trunk(d):
    tr=d.t
    d.group('backbone')
    d.tag(16,26,'a',tr('Causal MoE Transformer','全长因果 MoE Transformer'))
    d.text(1582,28,tr('All layers preserve 256 positions  ·  256 channels','三层均保留 256 个位置，每个位置 256 维'),24,False,GRAY,'end')
    # Reused E and F activations. Final-layer keys and the remaining query rows take G.
    d.group('reuse')
    d.line([(34,196),(34,70),(1180,70),(1180,172)],E,3.6)
    d.line([(502,196),(502,111),(1084,111),(1084,172)],F,3.6)
    d.rect(386,49,448,39,WHITE,r=0)
    d.text(610,68,tr('E   Input embeddings for V','E   从输入嵌入取值 V'),25,True,E,mw=427)
    d.rect(593,91,411,38,WHITE,r=0)
    d.text(798,109,tr('F   Local half of Q','F   提供查询的局部一半'),24,True,F,mw=388)
    d.done()
    for i in range(3):
        x=i*468
        d.group('layer'+str(i+1))
        d.arrow(x+58,220,x+93,220)
        d.line([(x+76,220),(x+76,293),(x+299,293),(x+299,234)])
        d.circle(x+76,220,4.6,LINE)
        d.rect(x+93,173,176,94,'#fff8ee' if not i else '#f4f8fc',FB if not i else GB,2.4,9)
        d.mask(x+103,190,not i,unit=5.05)
        d.text(x+215,191,f'L{i+1}'+(' (b)' if i==2 else ''),23,True,F if not i else G,mw=104)
        label=[tr('Local 16','局部 16'),tr('Prefix','全前缀'),tr('Prefix','全前缀')][i]
        d.text(x+215,220,label,22,False,INK,mw=104)
        d.text(x+215,248,'4 RoPE' if i!=2 else '2 + 2',22,False,INK,mw=104)
        d.arrow(x+269,220,x+285,220)
        d.plus(x+299,220)
        d.arrow(x+313,220,x+331,220)
        d.rect(x+331,184,94,72,WHITE,LINE,2.5,8)
        d.text(x+378,205,'MoE',24,True,mw=85)
        d.text(x+378,235,tr('2 of 4','4 选 2'),22,False,GRAY,mw=85)
        d.arrow(x+425,220,x+438,220)
        d.plus(x+452,220)
        d.line([(x+299,206),(x+299,151),(x+452,151),(x+452,206)])
        d.arrow(x+466,220,x+478 if i<2 else x+490,220)
        d.done()
    d.state(34,220,'E',ECLR)
    d.state(502,220,'F',FCLR)
    d.state(970,220,'G',GCLR)
    d.rect(1426,156,158,127,PALE,BORDER,2.2,9)
    d.text(1505,179,'RMSNorm',23,True,mw=151)
    d.arrow(1505,197,1505,219,GRAY,2.5)
    d.text(1505,234,tr('LM head','词表投影'),24,True,mw=147)
    d.text(1505,264,tr('8,192 logits','8,192 维'),22,False,GRAY,mw=148)
    d.text(1122,316,tr('G   Prefix keys and the other half of Q','G   提供键 K 和查询 Q 的另一半'),23,True,G,mw=567)
    # The last attention skip runs below the final layer. The legend is placed beneath all skips.
    d.done()

def attention(d):
    tr=d.t
    d.group('layer3-attention')
    d.tag(16,373,'b',tr('How each final head reads the prefix','末层的每个头如何读取前缀'))
    d.text(19,415,tr('Query at t and candidate j ≤ t. Q, K and V inputs share one RMSNorm.','查询位于 t，候选位置 j ≤ t。Q、K、V 的输入使用同一个 RMSNorm。'),23,False,GRAY,'start',mw=964)
    for x,letter,colors in [(118,'Fₜ',FCLR),(322,'Gₜ',GCLR),(603,'Gⱼ',GCLR),(876,'Eⱼ',ECLR)]:
        d.state(x,477,letter,colors,r=29)
        d.arrow(x,506,x,548,colors[0],3.2)
    # A split projection is concatenated inside each 64-D head.
    d.rect(16,548,408,76,GS,GB,2.5,9)
    d.emit(f'<path d="M220 548 H25 Q16 548 16 557 V615 Q16 624 25 624 H220 Z" fill="{FS}" stroke="{FB}" stroke-width="2.5"/>')
    d.text(118,570,tr('Local Q','局部查询'),25,True,F,mw=185)
    d.text(322,570,tr('Prefix Q','前缀查询'),25,True,G,mw=185)
    d.text(118,603,'256 → 32',23,False,F,mw=188)
    d.text(322,603,'256 → 32',23,False,G,mw=188)
    for x,label,p in [(603,tr('Key Kⱼ','键 Kⱼ'),GCLR),(876,tr('Value Vⱼ','值 Vⱼ'),ECLR)]:
        c,fill,stroke=p
        d.rect(x-109,548,218,76,fill,stroke,2.5,9)
        d.text(x,570,label,25,True,c,mw=207)
        d.text(x,603,'256 → 64',23,False,c,mw=204)
    d.line([(17,635),(17,646),(423,646),(423,635)],INK,2.5,False)
    d.arrow(220,646,220,712,INK,2.9)
    d.text(240,676,tr('Qₜ   Concatenate to 64','拼接得到 64 维 Qₜ'),24,True,INK,'start',mw=339)
    d.arrow(603,624,603,712,G,3)
    d.rect(16,712,696,99,WHITE,BORDER,2.5,9)
    d.text(364,736,tr('Position transform on both Qₜ and Kⱼ','对 Qₜ 和 Kⱼ 同时应用位置变换'),24,True,INK,mw=665)
    for x,text,cc,fill in [(191,tr('Heads 1–2   RoPE','头 1、2   旋转'),G,GS),(537,tr('Heads 3–4   Identity','头 3、4   保持原坐标'),INK,PALE)]:
        d.rect(x-165,760,330,41,fill,r=5)
        d.text(x,780,text,23,True,cc,mw=315)
    d.arrow(364,811,364,851)
    d.rect(16,851,696,92,'#f1f6fb',GB,2.5,9)
    d.text(364,877,tr('One dot product per candidate, scaled by 1/8','同一候选位置做一次 64 维点积，再除以 8'),24,True,G,mw=673)
    d.text(364,916,tr('One softmax over j ≤ t for each head and query','每头对每个查询只在 j ≤ t 上做一次 softmax'),23,False,INK,mw=672)
    d.arrow(712,897,767,897,G,3.1)
    d.text(739,869,'α',25,True,G)
    d.arrow(876,624,876,851,E,3.1)
    d.rect(767,851,218,92,ES,EB,2.5,9)
    d.text(876,878,tr('Read values','加权读取'),24,True,E,mw=203)
    d.text(876,915,'Σⱼ αₜⱼ Vⱼ',26,False,E,mw=203)
    d.arrow(876,943,876,993)
    d.rect(16,993,969,77,PALE,BORDER,2.3,9)
    d.text(500,1015,tr('Join four 64-D outputs  →  project to 256  →  add Gₜ','合并四个 64 维输出   →   投影到 256 维   →   加回 Gₜ'),24,True,INK,mw=949)
    d.text(500,1050,tr('The resulting state Rₜ enters the last MoE.','得到残差状态 Rₜ，进入末层 MoE。'),23,False,GRAY,mw=945)
    d.done()


def experts(d):
    tr=d.t
    d.group('experts')
    d.tag(1029,373,'c',tr('MoE at each position','每个位置如何选专家'))
    d.text(1031,415,tr('Each layer has its own router and experts.','三层各有独立路由器和专家。'),23,False,GRAY,'start',mw=553)
    d.rect(1060,450,452,54,PALE,BORDER,2.4,8)
    d.text(1286,477,tr('Rₜ   After the attention residual','Rₜ   加回注意力后的状态'),23,True,INK,mw=432)
    d.line([(1512,477),(1562,477),(1562,1001),(1302,1001)],LINE,3.1)
    d.arrow(1286,504,1286,540)
    d.rect(1107,540,358,55,WHITE,LINE,2.4,8)
    d.text(1286,567,'Xₜ = RMSNorm(Rₜ)',24,True,mw=343)
    d.line([(1286,595),(1286,619)],LINE,3,False)
    d.circle(1286,619,4.6,LINE)
    for x in (1152,1419):d.line([(1286,619),(x,619),(x,646)])
    d.rect(1031,646,242,85,WHITE,BORDER,2.5,8)
    d.text(1152,671,tr('4 expert FFNs','4 个专家 FFN'),24,True,mw=225)
    d.text(1152,707,'256 → 256 → 256',22,False,GRAY,mw=225)
    d.rect(1298,646,242,85,WHITE,BORDER,2.5,8)
    d.text(1419,671,tr('Router  256 → 4','路由器  256 → 4'),23,True,mw=225)
    d.text(1419,707,tr('Top-2, softmax','前两名做 softmax'),22,False,GRAY,mw=224)
    for x in (1152,1419):d.arrow(x,731,x,763)
    for x,texts in ((1031,['f₁','f₂','f₃','f₄']),(1298,['w₁','0','w₃','0'])):
        for index,txt in enumerate(texts):
            left=x+62*index
            d.rect(left,763,56,48,GS if index in (0,2) else PALE,GB if index in (0,2) else BORDER,2.0,6)
            d.text(left+28,787,txt,25,True,G if index in (0,2) else GRAY,mw=47)
    d.arrow(1152,811,1152,864)
    d.arrow(1419,811,1419,864)
    d.rect(1031,864,509,94,GS,GB,2.5,8)
    d.text(1286,890,tr('Example selection   1 & 3','示例   选中专家 1 和 3'),24,True,G,mw=486)
    d.text(1286,928,'w₁ f₁ + w₃ f₃    (w₁ + w₃ = 1)',24,False,G,mw=490)
    d.arrow(1286,958,1286,985)
    d.plus(1286,1001,16)
    d.arrow(1286,1017,1286,1043)
    d.text(1286,1060,tr('Layer output   ·   256 channels','该层输出   ·   256 维'),24,True,INK,mw=504)
    d.done()

def draw(lang):
    d=Diagram(lang)
    d.rect(0,0,W,H,r=0)
    trunk(d)
    d.line([(16,336),(1584,336)],BORDER,2,False)
    d.line([(1007,352),(1007,1071)],BORDER,2,False)
    attention(d)
    experts(d)
    return d
if __name__=='__main__':
    for lang in ['en','zh']:
        output=draw(lang)
        (DIR/f'{lang}.svg').write_text(output.svg())
        print(lang,len(output.tally),'labels')

