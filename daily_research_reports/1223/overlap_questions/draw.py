"""Regenerate three SVGs and the offline reader from the existing run and physics_draws.csv."""
from pathlib import Path
import csv,statistics as st
from html import escape as esc
out=Path(__file__).resolve().parent
raw=out.parent/'kv_overlap/data'
def tab(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
dr=tab(out/'physics_draws.csv')
reads=tab(raw/'reads.csv')
tv=tab(raw/'matched_tv.csv')
panels=['m32','m24']; layers=[0,1,2,4,7]
def avg(panel,k,key):
    a=[float(r[key])*100 for r in dr if r['panel']==panel and int(r['writer'])==k]
    assert len(a)==5
    return st.mean(a)
def val(panel,m):
    row,=[r for r in reads if r['layer']=='9' and r['pair']=='hi-lo' and r['group']=='all' and r['metric']==m and r['panel']==panel]
    return [float(row[k])*(1 if m=='delta' else 100) for k in ['first','second','difference','lo','hi']]
ink='#14283F'; slate='#455C74'; grid='#D7E1EC';blue='#3657B5';teal='#00796F';rust='#9A4814'
def begin(h,title,desc):
    global g
    g=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{h}" viewBox="0 0 1080 {h}" role="img"><title>{title}</title><desc>{desc}</desc><rect width="1080" height="{h}" fill="white"/>']
    txt(29,38,title,27,ink,700)
def txt(x,y,s,size=20,c=ink,b=500,a='start'):
    g.append(f'<text x="{x}" y="{y}" fill="{c}" font-family="Arial, Liberation Sans, sans-serif" font-size="{size}" font-weight="{b}" text-anchor="{a}" style="font-variant-numeric:tabular-nums">{esc(str(s))}</text>')
def line(x,y,u,v,c=grid,w=1,dash=''):
    g.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
def mark(x,y,c,style=0):
    if style==0:g.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{c}" stroke="white" stroke-width="1.5"/>')
    elif style==1:g.append(f'<rect x="{x-5.2}" y="{y-5.2}" width="10.4" height="10.4" fill="white" stroke="{c}" stroke-width="3"/>')
    else:g.append(f'<path d="M{x} {y-7}l7 7 -7 7 -7 -7Z" fill="{c}" stroke="white" stroke-width="1.5"/>')
def end(name):
    svg='\n'.join(g)+'</svg>'
    (out/(name+'.svg')).write_text(svg,encoding='utf-8')
    return svg
def bar(x,y,w,h,c):
    g.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{c}"/>')
begin(347,'Same questions, two K writes','Overlap for single-subject and mixed sets of eight questions. The dots show the gap in percentage points for two samples.')
txt(29,70,'Each set contains eight questions. The same set is measured at both writes.',20,slate)
line(28,87,1050,87)
for x,t in [(102,'K writes'),(272,'One subject'),(417,'Mixed'),(623,'Difference (pp)')]:
    txt(x,116,t,19,slate,700,'middle')
for x,c,t,sty in [(827,blue,'512 questions',0),(965,teal,'256 questions',1)]:
    mark(x-60,109,c,sty);txt(x-45,116,t,17,c,700)
for a in [-1,0,1]:
    x=623+111*a
    line(x,129,x,294,slate if not a else grid,1.6 if not a else 1)
    txt(x,320,str(a).replace('-','−') if a<=0 else '+1',18,slate,500,'middle')
for i,(j,k) in enumerate(zip(layers,layers[1:])):
    y=149+i*42
    txt(102,y+7,f'K{j} / K{k}',21,ink,700,'middle')
    for h,p in enumerate(panels):
        u,v=[avg(p,k,'same_bag_'+z) for z in ('all_subjects','mixed_reference_mean')]
        if h==0:
            for x,t in [(272,u),(417,v)]:txt(x,y+7,f'{t:.2f}%',21,ink,500,'middle')
        c=[blue,teal][h]
        m=u-v
        x=623+m*111
        if h==0:xp=x
        if h==1:line(xp,y-5,x,y+5,slate,1.4);mark(xp,y-5,blue,0);mark(x,y+5,teal,1)
        txt([835,980][h],y+7,f'{m:+.2f}'.replace('-','−'),21,c,700,'middle')
    if i!=3:line(28,y+21,1050,y+21,grid,.8)
txt(28,321,'Overlap in the 512-question sample',18,slate)
txt(1049,321,'One subject minus mixed',18,slate,500,'end')
fig1=end('01_cross_writes')
begin(432,'Different questions, one K write','Physics is compared with different physics questions, other STEM subjects, and subjects outside STEM. Each panel uses separate questions.')
for i,(x,t,c) in enumerate([(34,'Physics vs. physics',blue),(334,'Physics vs. related subjects',teal),(753,'Physics vs. other fields',rust)]):
    line(x,73,x+35,73,c,3,['','8 5','3 4'][i]);mark(x+17,73,c,i);txt(x+46,80,t,19,c,600)
line(540,103,540,403,grid)
for h,p in enumerate(panels):
    x0=78+h*533
    txt(x0-44,122,['A    32 physics questions','B    16 new physics questions'][h],21,ink,700)
    txt(x0+423,122,'Overlap (%)',18,slate,500,'end')
    Y=lambda v: 361-(v-50)*5.05
    for v in [50,60,70,80,90]:
        line(x0-5,Y(v),x0+417,Y(v))
        txt(x0-16,Y(v)+6,v,18,slate,500,'end')
    for i,key in enumerate(['subject','broad','mixed']):
        points=[(x0+t*103,avg(p,k,'physics_'+key)) for t,k in enumerate(layers)]
        c=[blue,teal,rust][i]
        for (x,a),(u,b) in zip(points,points[1:]):line(x,Y(a),u,Y(b),c,3.4,['','8 5','3 4'][i])
        for k,(x,a) in zip(layers,points):
            mark(x,Y(a),c,i)
            if not i:
                txt(x,Y(a)-14,f'{a:.1f}',19,c,700,'middle')
                txt(x,401,'K'+str(k),20,ink,700,'middle')
fig2=end('02_physics')
begin(345,'Q9 reading K7','Each direction group has four dimensions. Query energy, attention shift and prediction loss measure different effects on two sets of web documents.')
txt(29,71,'K7 directions grouped by alignment with K4',20,slate)
for x,c,t in [(520,blue,'Higher alignment'),(795,teal,'Lower alignment')]:
    bar(x,54,26,18,c);txt(x+36,71,t,20,c,700)
line(29,91,1050,91)
for i,(label,key,mx,unit) in enumerate([('Query energy','q',10,'%'),('Attention shift','tv',25,'%'),('Loss increase','delta',.035,'nat / token')]):
    x=128+i*316
    txt(x+140,124,label,21,ink,700,'middle')
    txt(x+140,149,['% of total','TV (%)','nat / token'][i],17,slate,500,'middle')
    for j,p in enumerate(['main','hold']):
        y=168+85*j
        if not i:
            txt(28,y+19,['384','256'][j],22,ink,700)
            txt(28,y+42,'docs',18,slate)
        line(x,y-4,x,y+51,slate,1.2)
        for h,v in enumerate(val(p,key)[:2]):
            c=[blue,teal][h]
            w=183*v/mx
            bar(x,y+h*27,w,19,c)
            txt(x+w+7,y+16+h*27,(f'{v:.2f}' if i<2 else f'{v:.5f}'),19,c,700)
    if i<2:line(x+288,104,x+288,312)
line(29,234,1050,234)
txt(29,331,'Bars start at zero. The two interventions match the size of the equivalent change in centered K.',17,slate)
fig3=end('03_query')
def data_table(cols,rows):
    return '<div class="scroll" tabindex="0"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(a)+'</td>' for a in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def pho(p):
    rows=[]
    for k in layers:
        u,v,w=[avg(p,k,'physics_'+z) for z in ('subject','broad','mixed')]
        rows.append([f'K{k}']+[f'{a:.2f}%' for a in (u,v,w)]+[f'{v-w:+.2f}'])
    return data_table(['写入点','物理对物理','物理对数化生','物理对其他三类','后两列差值（百分点）'],rows)
def readtab():
    rows=[]
    for p,t in zip(('main','hold'),('384 篇','256 篇')):
        for m,k in [('q','Q 能量占比（百分点）'),('tv','注意力移动量（百分点）'),('delta','预测增损（nat/词元）')]:
            _,_,d,l,h=val(p,m)
            prec=2 if m!='delta' else 5
            rows.append([t,k,f'{d:+.{prec}f}',f'[{l:+.{prec}f}, {h:+.{prec}f}]'])
        a,=[r for r in tv if r['panel']==p and r['layer']=='9']
        d,l,h=[float(a[z]) for z in ('difference','lo','hi')]
        rows.append([t,'等注意力移动后的增损差',f'{d:+.5f}',f'[{l:+.5f}, {h:+.5f}]'])
    return data_table(['材料','较齐减较不齐','差值','逐篇配对 95% 区间'],rows)
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>K 的重合能否解释 Query 的选择？</title>
<style>
*{box-sizing:border-box}html{background:#f4f7fb;color:#14283f;font:18px/1.75 system-ui,"Noto Sans CJK SC",sans-serif}body{max-width:1140px;margin:0 auto;padding:32px 18px}header,section{background:white;padding:26px 32px;margin-bottom:18px;border:1px solid #dfe6f0;border-radius:12px}h1,h2{line-height:1.42;margin:0 0 14px}h1{font-size:1.8rem}h2{font-size:1.32rem}p{margin:10px 0}small,figcaption,details{font-size:.89rem;color:#455c74}small{font-weight:700;color:#3657b5}strong{color:#174a83}figure{margin:16px 0}svg{display:block;width:100%;height:auto;min-width:710px}.scroll{overflow:auto}details{margin-top:16px;border-top:1px solid #e3e8ef;padding-top:12px}summary{cursor:pointer;color:#3657b5;font-weight:650}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{white-space:nowrap;text-align:right;padding:6px 10px;border-bottom:1px solid #e1e8ef}td:first-child,th:first-child{text-align:left}th{color:#14283f}figcaption{margin:6px 0}aside{border-left:4px solid #00796f;padding:9px 15px;background:#edf8f6;margin:15px 0 0}code{overflow-wrap:anywhere}a{color:#204a9e;margin-right:20px} @media(max-width:720px){body{padding:10px}section,header{padding:16px}html{font-size:16px}h1{font-size:1.52rem}figure:after{content:'可左右滑动查看全图';font-size:13px;color:#455c74}}@media print{body{padding:0}html{background:white;font-size:14px}svg{min-width:0}figure{break-inside:avoid}details{display:block}nav{display:none}}
</style><body>
<header><small>V7-Base · d384 · 第 61,036 步 · 冻结权重</small><h1>K 的重合能否解释 Query 的选择？</h1>
<p>同科题在同一层更像。把同一批题从上一层跟到下一层，同科组却没有稳定优势。最值得追问的是，哪些方向真的帮模型选对了事实？</p>
<nav><a href="#one">① 跨层看同一组</a><a href="#two">② 同层换物理题</a><a href="#three">③ 改 Query 看预测</a></nav></header>
<section id="one"><h2>1　学长的三个问题，我们都做了第一轮</h2>
<p>睿钧在会前 04:54、05:43 提议看题目构成如何影响跨层重合，重合与共同方向、长尾学习有什么关系，以及 Q 怎么读。09:08 他还在核对自己的读取实验。现有记录无法确认他之后完成了哪些部分。</p>
<p>我们独立实现了分组测量、主方向和词频分析、Q 干预。原屏幕的代码和逐题清单缺失。主线另做了整份 KV 换读，测替换后预测损伤从哪里来。H20 要再区分语言结构、共享投影和两轮共同检索三个解释。E20 仍是方案。</p>
<p><strong>先固定题。</strong>同一组八道题分别取两次写出的 K，比一次重合率。然后把全部材料重新分成混合题组，再做一次。每次都用到相同的全部题目。</p>
<figure><div class="scroll" tabindex="0">'''+fig1+'''</div><figcaption>看中间的零线。蓝点与绿框分别为 512 题与另 256 题。正值表示同科组跨层更像。两批、四对写入点的差都不到 1 个百分点，方向有正有负。前两列为第一批绝对值。</figcaption></figure>
<p>K1 和 K2 在同一阶段共用投影，跨阶段会换投影。不能把 73% 到 5% 的变化直接解释成语义变化。L8、L9 都读取 K7，只有 K0、K1、K2、K4、K7 属于新写入。</p>
<details><summary>重合、共同方向和长尾学习，证据分别到哪一步</summary>
<p>对每个 KV 头，把独立前向的八题各取前 20 个位置，拼成 160 × 128 的 K 矩阵。用 U 和 V 表示两个矩阵各自前八个右奇异向量组成的基。重合率是 ‖UᵀV‖²<sub>F</sub>/8，表示一个空间的八个单位方向投到另一个空间后，平均留下多少平方长度。这里的 V 是数学记号，两个矩阵都取自 Key。它不等于共同语义的比例。</p>
<p>K2 对齐度较高和较低的四维，在另一批题的去均值主空间中分别重合 85.12% 和 88.76%，在第一批网页里为 32.96% 和 29.75%。排序随材料变化。另 512 篇网页中低频和高频目标受干预的差异重现，按绝对差在 35 种四四划分里排第 6，未达到事先要求的前二。没有直接测训练中高频更新会不会损害长尾学习。</p></details></section>
<section id="two"><h2>2　固定层，换一组物理题</h2><p>先取八道高中物理。再取完全不同的八题，分别来自高中物理、同组其他学科或别的大类。在同一写入点比较。蓝线直接检验“不同物理题是否越深越不像”。</p>
<figure><div class="scroll" tabindex="0">'''+fig2+'''</div><figcaption>两批的蓝线都先上升到 K2，之后下降。绿色为另外三个理科学科，棕色为项目其余三大类共 12 科。各线只连接真实写入点，纵轴从 50% 起。</figcaption></figure>
<p>如果粗粒度指“共同理科背景”，更直接的观察量是绿线减棕线。两批都是 K4 最大、K7 缩小。这个量也会受题干词汇、格式和位置影响。</p>
<details><summary>展开两批高中物理的逐层原始统计</summary>
<p>第一批 32 道物理题分四组。每组与另一组不同题比较。</p>'''+pho('m32')+'''<p>第二批 16 道新物理题分两组。</p>'''+pho('m24')+'''
<p>五次重分组、四个头等权平均。重复分组不会增加题数。项目将高中数学、物理、化学、生物归为同一类。差值按未四舍五入的原值计算。物理是从旧 K 事后单列的描述性结果，合回 16 科的 38 项统计与原表一致。</p></details></section>
<section id="three"><h2>3　Query 哪些方向读得多，哪些方向影响预测？</h2>
<p>按 K7 的八个主方向和 K4 对齐的程度分成两组，每组四维。干预时保留 K7 和两个 Value 读取来源，只削弱 Q9 在其中一组的分量，再换另一组。图中先看 Q 自身的能量，再看注意力移动和预测增损。</p>
<figure><div class="scroll" tabindex="0">'''+fig3+'''</div><figcaption>蓝色表示与 K4 较齐的四维。中列为总变差，即注意力被重新分配的比例。右列为相对原模型的下一词负对数似然增量，越大越伤预测。每篇取最后 32 个目标。</figcaption></figure>
<p>两批里，较齐组的 Q 能量更大，削弱后注意力移动更多。削弱另一组对预测伤害更大。进一步配平注意力总移动量后，第二批增损差的区间包括零。结果不足以给两类方向排出普遍的重要性次序。</p>
<aside><strong>还差哪一步？</strong> 把 Alice 和 Bob 的编号对调，先确认模型会跟着改答案。再分别限制 Q1 和 Q2。若模型都更容易看错人、答错编号，而且比只按投影选方向的对照更明显，才支持这两次读取都借助了重合方向。这个检验尚未执行。</aside>
<details><summary>查看区间、配平条件和代码核对</summary>'''+readtab()+'''<p>主测匹配的是等价于修改可见 K 时，去掉位置均值后的扰动范数。第二套才匹配注意力总变差。两批共 384 × 32 和 256 × 32 个计分目标，区间来自逐篇配对重采样，未校正多次比较。</p>
<p>注意口径。旧 H20 §7 中“去位置均值的 K 定方向”有误。<code>extract.py</code> 调用 <code>mat(..., False)</code>，使用 512 题原始 K 的八维方向。复核保存的 <code>maps.npz</code>，四个被读取的写入点逐头都和原始八维空间完全重合。<code>query.py</code> 中的去均值用于匹配扰动。既有的 K1 方向是参照 K0 选的，K2 方向参照 K1。两层并未同时按 K1、K2 这同一对来分组。</p></details>
<details><summary>来源及可复核范围</summary><p>会前对接 02:19、04:54、05:43、07:22、09:08、12:46 至 12:53。12 月 21 日组会首段 03:49、05:55。几何与读取来自 <code>1223_k_overlap/geometry.csv</code>、<code>reads.csv</code>、<code>matched_tv.csv</code> 和已保存的 K。新材料复核来自 <code>1223_write_mechanism/spec_estimates.csv</code>。执行状态见 <code>1223_overlap_design/log.md</code>。全部结果来自同一个冻结模型，未在 V 上做对等的 Query 干预。</p></details></section></body></html>'''
(out/'index.html').write_text(html,encoding='utf-8')
