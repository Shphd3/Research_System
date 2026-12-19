"""Standalone companion with one architecture and two independently controllable examples."""
from pathlib import Path
from math import exp
from build import font_subset,fontdir

HERE=Path(__file__).resolve().parent
en,zh=[(HERE/(k+'.svg')).read_text() for k in ('en','zh')]
def softmax(a):
    x=[exp(q-max(a)) for q in a]
    return [v/sum(x) for v in x]
def attention(beta=1):
    a,b=[8.,-8.,4.],[-8.*beta,8.*beta,4.*beta]
    full=[x+y for x,y in zip(a,b)]
    one=softmax(full)
    other=[(x+y)/2 for x,y in zip(softmax(a),softmax(b))]
    return a,b,full,one,other
def bars(j,method,p):
    return f'<div class="bar"><span id="bar-{method}-{j}" style="width:{p*100:.6f}%"></span><output id="v-{method}-{j}">{p*100:.2f}%</output></div>'
def table():
    a,b,s,one,other=attention()
    return ''.join(f'<tr><th scope="row">{i+1}</th><td>{a[i]:.1f}</td><td id="b-{i}">{b[i]:.1f}</td><td id="s-{i}">{s[i]:.1f}</td><td>{bars(i,"joint",one[i])}</td><td class="vote">{bars(i,"vote",other[i])}</td></tr>' for i in range(3))
def stripe(t=20,narrow=False):
    x0,step,total,px,pre=(68,8.8,355,14,'sm-') if narrow else (128,24,910,17,'')
    mid=(step-1)/2 if narrow else 11
    left=x0+3*step
    label1,label2=('第 1 层','第 2、3 层') if not narrow else ('层 1','层 2、3')
    q=[]
    for i in range(1,33):
        x=x0+(i-1)*step
        for mode,y,active in [('local',36,t-15<=i<=t),('global',75,i<=t)]:
            fill=('#b5510e' if mode=='local' else '#15598f') if active else '#e5ebf0'
            q.append(f'<rect id="{pre}{mode}-{i}" x="{x:.2f}" y="{y}" width="{step-1 if narrow else 22}" height="31" rx="1" fill="{fill}"/>')
        if i in ([1,4,8,12,16,20,24,28,32] if not narrow else [1,4,8,16,24,31]):
            q.append(f'<text x="{x+mid:.2f}" y="130" text-anchor="middle" font-size="{px}" fill="#405268">{i}</text>')
    return f"""<svg viewBox="0 0 {total} 145" width="{total}" height="145" id="{pre}visible" role="img" aria-labelledby="{pre}m_title {pre}m_desc">
    <title id="{pre}m_title">同一查询位置可以直接读取哪些词元</title><desc id="{pre}m_desc">灰色表示不可直接读取。黑框固定圈住位置 4。上排是首层窗口，下排为第二层和第三层。</desc>
    <text x="0" y="57" font-size="{px if narrow else 20}" fill="#924411">{label1}</text>
    <text x="0" y="97" font-size="{px if narrow else 20}" fill="#134f87">{label2}</text>
    {''.join(q)}
    <rect x="{left-(1.0 if narrow else 2)}" y="32" width="{step+1 if narrow else 26}" height="78" rx="4" fill="none" stroke-width="{1.5 if narrow else 2.4}" stroke="#132d45"/>
    <text x="{left+mid:.2f}" y="17" text-anchor="middle" fill="#132d45" font-weight="bold" font-size="{px}">j = 4</text>
    <path id="{pre}cursor" d="M-{4 if narrow else 8} 0 H{4 if narrow else 8} L0 9Z" fill="#132d45" transform="translate({x0+(t-1)*step+mid:.2f} 23)"/>
    </svg>"""
page="""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一个候选位置怎样同时满足两条线索？</title>
<style>
BODYFONT
:root{color-scheme:light;--ink:#132d45;--gray:#425c72;--soft:#e0eaf3;--blue:#134f87;--rust:#924411;--teal:#006559}
*{box-sizing:border-box}
body{margin:0;background:white;color:var(--ink);font:17px/1.8 FigureBody,system-ui,"Noto Sans CJK SC","PingFang SC","Microsoft YaHei",sans-serif;-webkit-font-smoothing:antialiased}
main{max-width:1130px;margin:auto;padding:28px 26px 72px}
header,section{max-width:920px;margin:auto}
h1,h2{line-height:1.36;letter-spacing:.01em;margin:0 0 12px}
h1{font-size:clamp(24px,3.05vw,34px)}
h2{font-size:24px;margin-top:38px}
p{margin:.55em 0}
code,.num,output,.formula,table{font-variant-numeric:tabular-nums}
code{font:93% ui-monospace,Consolas,monospace;white-space:normal;overflow-wrap:anywhere}
small,.small,figcaption{font-size:15px;line-height:1.7;color:var(--gray)}
header>small{display:block;color:var(--blue);margin-bottom:10px;font-weight:550}
b{font-weight:650}
figure{margin:22px 0}
figcaption{max-width:920px;margin:9px auto 16px}
.tools{margin:10px auto 14px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.tools[hidden]{display:none}
button{padding:5px 12px;background:white;border:1px solid #b9cbd8;color:var(--ink);font:inherit;font-size:15px;border-radius:5px;cursor:pointer}
button:hover,button:focus-visible{border-color:var(--blue);background:#f2f6fa}
button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}
label{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
input[type=range]{width:clamp(136px,29vw,335px); accent-color:var(--blue);margin:0}
output{color:var(--ink);font-weight:600}
.scroll{overflow:auto;overscroll-behavior-x:contain;max-width:100%;padding:2px 0 9px;scrollbar-color:#a0b6c9 transparent;scrollbar-width:thin}
.scroll svg{display:block;max-width:unset;height:auto;width:100%}
#model svg{min-width:1020px}
#model.zoom svg{width:1600px}
#model [hidden]{display:none}
#mask svg{min-width:740px}#mask #sm-visible{display:none;min-width:0}#model.q g[id$="-experts"],#model.ff g[id$="-layer3-attention"]{opacity:.26}
.keys{display:flex;gap:20px;flex-wrap:wrap;font-size:16px}
.keys span{display:inline-block;font-weight:600}
aside{padding-left:18px;border-left:3px solid var(--soft);color:var(--gray);margin:19px 0}
b.f,.f{color:var(--rust)}
b.g,.g{color:var(--blue)}
b.e,.e{color:var(--teal)}
.formula{font-family:FigureBody,Georgia,"Times New Roman","DejaVu Serif",serif;line-height:1.7;font-size:19px;margin:12px 0;overflow-wrap:anywhere}
table{width:100%;min-width:706px;border-collapse:collapse;white-space:nowrap;font-size:16px;text-align:right}
th,td{border-bottom:1px solid #d7e2eb;padding:10px 10px;text-align:right}
th{font-weight:600}thead th{font-size:15px}
th:first-child{text-align:center}
td:nth-child(2){color:var(--rust)}
td:nth-child(3){color:var(--blue)}
td:nth-child(5),td:nth-child(6),th:nth-child(5),th:nth-child(6){width:26%;text-align:left}
.bar{display:flex;align-items:center;height:30px;background:#eff4f8;position:relative}
.bar span{position:absolute;left:0;top:0;bottom:0;background:#bad8f4}
.vote .bar span{background:#eec695}
.bar output{z-index:1;margin-left:8px;line-height:1.35}
details{margin:30px 0 0;border-top:1px solid var(--soft);padding:15px 0}
summary{color:var(--blue);cursor:pointer;font-weight:600}
ul{padding-left:1.3em}
@media(max-width:800px){
#mask #visible{display:none}#mask #sm-visible{display:block;width:min(100%,545px);margin:auto}
#scoretable{display:block;min-width:0;width:100%}#scoretable tbody{display:block}
#scoretable thead,#scoretable tbody tr{display:grid;grid-template-columns:19% 23% 35% 23%;align-items:center;width:100%}
#scoretable thead tr{display:contents}#scoretable thead th:nth-child(n+5){display:none}
#scoretable th,#scoretable td{font-size:14px;padding:6px 4px;white-space:nowrap}
#scoretable td:nth-child(n+5){grid-column:span 4;display:grid;grid-template-columns:128px 1fr;width:100%;align-items:center;padding:4px;border:0}
#scoretable td:nth-child(5):before{content:"总分做 softmax"}#scoretable td:nth-child(6):before{content:"分别归一化再平均"}
#scoretable td:nth-child(6){margin-bottom:12px}
}
@media(max-width:630px){main{padding:21px 16px 45px}body{font-size:16px}h2{font-size:21px}label{gap:7px}figure{margin:12px 0}.tools{gap:6px}button{padding:5px 9px}.keys{font-size:15px;gap:5px 14px}}
@media print{.tools{display:none!important}.scroll{overflow:visible}.scroll svg,table{min-width:0!important;width:100%!important}figure,table,.scroll{break-inside:avoid}main{padding:0}body{font-size:11pt}table{font-size:9pt}thead th{font-size:9pt}}
</style>
</head>
<body><main>
<header>
<small>N10e　·　ph_heads　·　结构图解</small>
<h1>同一个候选位置怎样同时满足两条线索？</h1>
<p><b>每个头先拼查询，再对候选位置做一次选择。</b> 第三层从局部状态和完整前缀各取 32 维查询。两部分都与第 <i>j</i> 个位置的键匹配。匹配得分合在一起后，才对前缀做一次 softmax。</p>
</header>
<figure>
<p class="small">从左沿箭头走一遍，再看图 b 中的双色查询。窄屏可左右滑动。</p>
<div class="tools" id="mode" hidden><button type="button" id="zh" aria-pressed="true">中文图</button><button type="button" id="en" aria-pressed="false">English</button><button type="button" id="zoom" aria-pressed="false">放大</button><button type="button" id="q">看双来源查询</button><button type="button" id="ff">看专家</button><button type="button" id="home">复原</button></div>
<div id="model" class="scroll" tabindex="0" aria-label="三层模型图，窄屏可左右滑动"><div id="chinese">ZHFIG</div><div id="english" hidden>ENFIG</div></div>
<figcaption>图 a 从左到右读。小三角形表示可以直接看见的前缀，窄带表示最近 16 个词元。圆圈中的加号表示残差相加。图 b 展开第三层注意力。图 c 用专家 1 和 3 举例，实际选择随输入变化。</figcaption>
</figure>
<section>
<h2>三个来源各管哪一步？</h2>
<p>把输入看成一列 256 个词元。三层都保留完整的 256 个位置。变化的是每个位置能读取多远。下图只显示开头 32 个词元，黑框圈住第 4 个。把查询位置从 20 改为 19，看首层何时能直接读到第 4 个词元。</p>
<div class="tools" id="tcontrol" hidden>
<label for="t">查询位置 <input type="range" min="1" max="32" step="1" value="20" id="t"><output for="t" id="tval">t = 20</output></label>
<button type="button" id="edge">移到 19</button><button type="button" id="treset">复原</button>
</div>
<div id="mask" class="scroll" tabindex="0" aria-label="各层可见的键，窄屏可左右滑动">MASKFIG</div>
<div class="keys"><span class="f" id="localRange">首层直读 5–20，共 16 个</span><span class="g" id="globalRange">第二、三层直读 1–20，共 20 个</span></div>
<p id="when" aria-live="polite">在第 20 位，首层窗口刚好越过第 4 位。第二、三层仍可直接读取它。</p>
<p>以第 20 位的查询和第 4 位的候选为例。<b class="f">F₂₀</b> 编码最近窗口，<b class="g">G₂₀</b> 编码截至第 20 位的完整前缀。两者投影后拼成一个查询。键取自 <b class="g">G₄</b>，值取自输入嵌入 <b class="e">E₄</b>。每层都有自己的归一化和投影参数。第三层对三种输入分别用同一个注意力前 RMSNorm，再做不同投影。</p>
<p>第 1、2 层四个头都对查询和键做 RoPE。末层前两个头继续做 RoPE，后两个头保留投影坐标。后两个头仍可接收前层已经编码的位置信息。</p>
<aside>图中的多尺度指注意力能直接看多远。这个版本没有沿时间下采样。完整前缀状态 G 也来自 F。要判断两层是否各自学成了公共规律和细节，需要独立干预。</aside>

<h2>为什么两个条件要在同一处相遇？</h2>
<p>若候选 1 只符合局部线索，候选 2 只符合前缀线索，候选 3 同时符合两条线索，哪一个应该胜出？下面用三个位置做数学算例。两半都已除以 8，表中的数字是构造值。滑块只改变第二半分数的倍数 λ。λ = 1 对应图 b 的计算规则。</p>
<div class="tools" id="bcontrol" hidden><label for="beta">前缀半分数倍数 <input type="range" min="0" max="1" step="0.01" value="1" id="beta"><output for="beta" id="bval">λ = 1.00</output></label><button type="button" id="zero">只看局部</button><button type="button" id="breset">复原</button></div>
<div class="scroll" tabindex="0" aria-label="分数与注意力权重比较，窄屏可左右滑动">
<table id="scoretable">
<thead><tr><th scope="col">位置 j</th><th scope="col" class="f">局部半</th><th scope="col" class="g">前缀半 × λ</th><th scope="col">总分</th><th scope="col">总分做 softmax</th><th scope="col">两次归一化再平均</th></tr></thead>
<tbody>COLS</tbody></table></div>
<p id="which" aria-live="polite">λ = 1 时，第三个位置在一次竞争中得到 99.93% 的权重。如果两半各做一次 softmax 再平均，它只得到 1.80%。</p>
<p class="small">两种横条均以 100% 为满格。橙色是假想对照。λ = 1 时，第 3 个位置的两半总分是 4 + 4 = 8，其余两处都是 0。若局部条件本身已经指向正确位置，加入错误的前缀线索也可能破坏检索。</p>

<h2>专家怎样接收这次读取？</h2>
<p>四个头各读出 64 维内容。拼接并投影后，加回 G 得到残差状态 R。每层独立的路由器把归一化后的 R 投影成四个分数。只保留最高两项，并在两项之间做 softmax。图 c 选中 1 和 3 时，输出为 R + w₁ f₁ + w₃ f₃。</p>
<p>当前实现计算四个专家的输出，再把另外两项的权重置零。两项参与加权，不代表实际只执行两次专家计算。示意图也没有给专家预先指定语义角色。</p>

<details><summary>计算式、证据与使用范围</summary>
<p>下面省略批次和头编号。N 表示第三层注意力前的同一个 RMSNorm。每个头使用不同的投影行。</p>
<div class="formula">qₜ = [W<sub>F</sub> N(Fₜ) ∥ W<sub>G</sub> N(Gₜ)]<br>kⱼ = W<sub>K</sub> N(Gⱼ)　 vⱼ = W<sub>V</sub> N(Eⱼ)</div>
<p>设带位置变换的查询、键分别为 q′、k′。前两头用 RoPE，后两头用恒等变换。把 64 维向量切成两半。</p>
<div class="formula">sₜⱼ = (⟨q′ₜ[1:32], k′ⱼ[1:32]⟩ + ⟨q′ₜ[33:64], k′ⱼ[33:64]⟩) / 8</div>
<p>这里用从 1 开始的闭区间。键的两半都由同一个 Gⱼ 投影而来。两个贡献在分数层面相加是点积的恒等式。它不要求两半代表统计独立的事件。</p>
<p>图中热色、蓝色、绿色分别标记 F、G、E 的来源。所有 6,558,464 个参数参与训练。每层独立的 FFN 有 256 个隐单元并使用 GELU，训练时加权 0.01 的负载均衡项按层平均。输入嵌入与预测头各用独立参数。批次轴已省略。</p>
<p>实现依据为 N10e 训练发布版 <code>recipes/n10e.json</code> 中的 <code>ph_heads</code>，以及 <code>per_layer.py</code>、<code>joint_query.py</code>、<code>phase_layout.py</code> 和 <code>pyramid.py</code>。独立 CPU 双精度张量计算与冻结实现对照，最大绝对差 7.11 × 10⁻¹⁵。该检查使用新初始化的模型和合成编号，只验证计算路径。表中没有训练测量。</p>
</details>
</section></main>
<script>
const elem=id=>document.getElementById(id)
const model=elem('model')
function pressed(k,v){elem(k).setAttribute('aria-pressed',String(v))}
function setLanguage(k){
 for(const i of ['zh','en'])pressed(i,i===k)
 elem('chinese').hidden=k!=='zh'
 elem('english').hidden=k!=='en'
}
function zoomed(flag){
 model.classList.toggle('zoom',flag)
 pressed('zoom',flag)
 elem('zoom').textContent=flag?'缩小':'放大'
}
for(const k of ['zh','en'])elem(k).onclick=()=>setLanguage(k)
elem('zoom').onclick=()=>zoomed(!model.classList.contains('zoom'))
function focusPanel(id){
 for(const k of ['q','ff']){pressed(k,id===k);model.classList.toggle(k,id===k)}
 model.scrollLeft=id==='ff'?model.scrollWidth:0
}
elem('q').onclick=()=>focusPanel('q')
elem('ff').onclick=()=>focusPanel('ff')
elem('home').onclick=()=>{zoomed(false);setLanguage('zh');focusPanel('all')}
const T=elem('t')
function showT(t){
 T.value=String(t)
 elem('tval').textContent='t = '+t
 for(const pre of ['','sm-'])for(let j=1;j<=32;j++){
   elem(pre+'local-'+j).setAttribute('fill',j<=t && j>=t-15?'#b5510e':'#e5ebf0')
   elem(pre+'global-'+j).setAttribute('fill',j<=t?'#15598f':'#e5ebf0')
 }
 elem('cursor').setAttribute('transform','translate('+(139+(t-1)*24)+' 23)')
 elem('sm-cursor').setAttribute('transform','translate('+(71.9+(t-1)*8.8)+' 23)')
 elem('localRange').textContent='首层直读 '+Math.max(t-15,1)+'–'+t+'，共 '+Math.min(16,t)+' 个'
 elem('globalRange').textContent='第二、三层直读 1–'+t+'，共 '+t+' 个'
 elem('when').textContent=t<4?'第 4 位尚在未来，三层都看不到。':t<=19?'三层都能直接读到第 4 位。':t===20?'在第 20 位，首层窗口刚好越过第 4 位。第二、三层仍可直接读取它。':'第 4 位已在首层窗口外。第二、三层仍可直接读取它。'
}
T.oninput=()=>showT(+T.value)
elem('edge').onclick=()=>showT(19)
elem('treset').onclick=()=>showT(20)
function soft(v){const e=v.map(t=>Math.exp(t-Math.max(...v))),s=e.reduce((a,b)=>a+b);return e.map(x=>x/s)}
function percent(p){return (p*100).toFixed(2)+'%'}
const B=elem('beta')
function showB(beta){
 B.value=String(beta)
 elem('bval').textContent='λ = '+beta.toFixed(2)
 const a=[8,-8,4],b=[-8,8,4].map(x=>x*beta),s=a.map((x,i)=>x+b[i])
 const one=soft(s),other=soft(a).map((x,i)=>(x+soft(b)[i])/2)
 for(let i=0;i<3;i++){
  elem('b-'+i).textContent=b[i].toFixed(2)
  elem('s-'+i).textContent=s[i].toFixed(2)
  for(const [k,z] of [['joint',one],['vote',other]]){
   elem('bar-'+k+'-'+i).style.width=(100*z[i])+'%'
   elem('v-'+k+'-'+i).textContent=percent(z[i])
  }
 }
 const win=one.indexOf(Math.max(...one))+1
 elem('which').textContent='λ = '+beta.toFixed(2)+' 时，第 '+win+' 个位置的总分最高。第 3 个位置在一次竞争中得到 '+percent(one[2])+' 的权重。两半分别归一化再平均时，它得到 '+percent(other[2])+'。'
}
B.oninput=()=>showB(+B.value)
elem('zero').onclick=()=>showB(0)
elem('breset').onclick=()=>showB(1)
showT(20);showB(1)
for(let key of ['mode','tcontrol','bcontrol'])elem(key).hidden=false
</script></body></html>"""
bodychars=set(chr(i) for i in range(32,127))|set("ₜⱼ₀₁₂₃₄₅₆₇₈₉⁻⁰¹²³⁴⁵⁶⁷⁸⁹×λ·≤∥⟨⟩′−→")
faces=''
for name,weight in [('DejaVuSans.ttf',400),('DejaVuSans-Bold.ttf',700)]:
    data=font_subset(fontdir/name,bodychars)
    faces+=f"""@font-face{{font-family:FigureBody;font-weight:{weight};src:url('data:font/woff;base64,{data}') format('woff')}}"""
(HERE/'index.html').write_text(page.replace('BODYFONT',faces).replace('ZHFIG',zh).replace('ENFIG',en).replace('MASKFIG',stripe()+stripe(narrow=True)).replace('COLS',table()))

# Transparent source table for the illustrative example. It contains no model measurements.
import csv
with (HERE/'illustrative_scores.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['kind','lambda','candidate_j','local_contribution','scaled_prefix_contribution','joint_score','joint_softmax_weight','average_two_softmax_weights'])
    for step in range(101):
        a,b,s,one,other=attention(step/100)
        assert abs(sum(one)-1)<1e-12 and abs(sum(other)-1)<1e-12
        for j in range(3):out.writerow(['mathematical_illustration',step/100,j+1,a[j],b[j],s[j],one[j],other[j]])

