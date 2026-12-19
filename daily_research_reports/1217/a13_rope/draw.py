"""Render A0 and A13p using the archived run config and PaperDraw. No training."""
from pathlib import Path
from xml.sax.saxutils import escape
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT.parent / 'MoE_Router/experiments/1217_unet_moe/remote/a13p'
PD = ROOT / '.agents/skills/visual-research-explanation/scripts/paperdraw.py'
train = json.loads((RUN/'results/train/source.json').read_text())['model']
recipe = json.loads((RUN/'release/a13p.json').read_text())
config = train['model']
assert config == recipe['train']['model']
assert train['arm'] == recipe['variant'] == 'paired' and train['window'] == 16
assert [config[k] for k in ('num_hidden_layers','num_attention_heads','num_key_value_heads',
    'head_dim','hidden_size','num_experts','num_experts_per_tok','tie_word_embeddings')] == [8,16,8,128,1024,8,2,True]
for f in ['ph_gqa.py','a0_bridge.py']:
    assert (RUN/'release'/f).read_bytes()==(ROOT/'Projects/small-model-moe/code/1217_unet_moe'/f).read_bytes()

ink='#14283F'
gray='#50637A'
edge='#CBD7E4'
white='#FFFFFF'
light='#F4F7FB'
deep='#3356AE'
local='#00796F'
emb='#A3560A'
on='#373786'
off='#657386'
out=[]
put=out.append
def label(x,y,s,n=17,c=ink,w=400,a='middle',serif=False):
    face='Roboto Serif, Georgia, serif' if serif else 'Lexend, system-ui, sans-serif'
    put(f'<text x="{x}" y="{y}" fill="{c}" font-family="{face}" font-size="{n}" font-weight="{w}" text-anchor="{a}">{escape(str(s))}</text>')
def box(x,y,w,h,c,b='none',r=6,sw=1.4):
    put(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}" stroke="{b}" stroke-width="{sw}"/>')
def path(d,c=gray,w=2,arrow=False):
    marker=f' marker-end="url(#m{c[1:]})"' if arrow else ''
    put(f'<path d="{d}" stroke="{c}" stroke-width="{w}" fill="none" stroke-linejoin="round" stroke-linecap="round"{marker}/>')
def circ(x,y,r,c,b='none'):
    put(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="{b}" stroke-width="2"/>')
def down(x,y,b,c=gray,w=2.3):
    path(f'M{x} {y}V{b-2}',c,w,True)
def causal(x,y,islocal):
    # One row represents four positions. The local band spans four squares.
    for i in range(8):
        for j in range(i+1):
            color=gray if not islocal else (local if i-j<4 else '#C8E3DD')
            box(x+4*j,y+4*i,3.5,3.5,color,r=.5)

def side(n,paired,x):
    put(f'<g transform="translate({x},0)">')
    label(280,94,'Cross-layer MoE' if paired else 'Standard MoE',27,ink,600,serif=True)
    box(102,116,356,40,'#FFF1D9',r=6)
    label(125,142,'E',19,emb,700)
    label(161,142,'Token embeddings',17,emb,600,'start')
    label(440,142,'T × 1,024',15,emb,400,'end')
    down(280,156,176)
    for i in range(1,n):
        y=176+(i-1)*59
        special=paired and i==1
        prefix=local if special else (ink if i==1 else gray)
        box(65,y,430,43,'#E1F5EE' if special else light,'#97CEC1' if special else edge)
        label(90,y+28,'L'+str(i),16,prefix,600)
        causal(117,y+6,special)
        label(161,y+28,'Local (16 tokens)' if special else 'Global attention',16,prefix,600,'start')
        path(f'M318 {y+22}h29',gray,1.9,True)
        label(421,y+28,'Top-2 MoE',16,prefix,600)
        down(280,y+43,y+59)
    delta=(n-5)*59
    put(f'<g transform="translate(0 {delta})">')
    # F is the complete output after the first attention and MoE block.
    if paired:
        path(f'M280 {226-delta}H62Q44 {226-delta} 44 {244-delta}V463Q44 477 58 477H74V495',local,3.4,True)
        circ(280,226-delta,4.4,local)
        box(26,261-delta,36,34,local,r=5)
        label(44,284-delta,'F',18,white,600)
        path(f'M458 {136-delta}H510Q527 {136-delta} 527 {153-delta}V461Q527 477 511 477H450V495',emb,3.4,True)
        circ(458,136-delta,4.5,emb)
    box(138,412,284,38,'#E5EDFF')
    label(280,437,f'G = Layer {n-1} output',17,deep,600)
    # White underlay marks the crossing with the F skip. No connection there.
    bypass='M138 431H36Q20 431 20 447V831Q20 846 35 846H265'
    path(bypass,white,8)
    path(bypass,deep,2.2,True)
    circ(138,431,4,deep)
    qx=206 if paired else 140
    path(f'M280 450V465H{qx}V495',deep,2.8,True)
    if paired:
        path('M206 465H118V495',deep,2.8,True)
        circ(206,465,3.6,deep)
        path('M78 477H157',white,7)
        path('M74 477H162V495',local,2.8,True)
        circ(74,477,3.8,local)
    else:
        path('M280 465H450V495',deep,2.8,True)
    path('M280 465H313V495',deep,2.8,True)
    circ(280,465,4,deep)
    label(80,463,'L'+str(n),17,gray,600)
    if paired:
        for k in range(4):
            t=52+44*k
            box(t,497,43,53,local if k%2==0 else deep,r=4)
            label(t+21.5,518,'F' if k%2==0 else 'G',17,white,600)
            label(t+21.5,541,32,15,white)
    else:
        box(52,497,175,53,deep)
        label(140,530,'G  /  128',18,white,600)
    for mid,s,c in [(313,'G',deep),(450,'E' if paired else 'G',emb if paired else deep)]:
        box(mid-59,497,118,53,c)
        label(mid,530,s+' / 128',17,white,600)
    for mid,title in [(140,'Query'),(313,'Key'),(450,'Value')]:
        down(mid,550,590 if mid!=450 else 765,emb if mid==450 and paired else gray)
        label(mid+10,575,title,15,gray,600,'start')
    # Head counts refer to Q and K before K/V repetition in GQA.
    box(50,590,372,158,'#FAFAFF','#CBCBE5',8)
    label(236,616,'Final-layer RoPE',18,ink,600)
    for k in range(8):
        a=96+k*38+(12 if k>=4 else 0)
        rotate=not paired or k<4
        color=on if rotate else white
        border=on if rotate else off
        for b in (a,a+17):
            box(b,637,13,17,color,border,2.5)
        path(f'M{a+6.5} 656v5h17v-5 M{a+15} 661v6',border,1.4)
        box(a,669,30,14,color,border,2.5)
    label(71,652,'Q',16,gray,600)
    label(71,682,'K',16,gray,600)
    if paired:
        path('M244 632V733','#D4D7E6',1.4)
        for x2,onoff,fg in [(165,'RoPE',on),(325,'No RoPE',off)]:
            label(x2,708,onoff,16,fg,600)
            label(x2,730,'8 Q / 4 K',15,fg)
    else:
        label(243,708,'RoPE on all heads',16,on,600)
        label(243,730,'16 Q / 8 K',15,on)
    down(236,748,765)
    box(50,765,460,47,'#E9EEF7',edge)
    label(280,795,'Causal attention and output projection',17,ink,600)
    down(280,812,834)
    circ(280,846,12,white,gray)
    path('M274 846h12 M280 840v12',gray,2)
    label(62,836,'Residual G',15,deep,600,'start')
    down(280,858,876)
    box(62,876,436,43,'#F3F6FC',edge)
    label(280,904,'RMSNorm → Top-2 of 8 experts → Residual add',16,ink,600)
    down(280,919,936)
    box(100,936,360,40,ink)
    label(280,962,'Final norm and tied LM head',17,white,600)
    put('</g></g>')

def build(n):
    out.clear()
    dy=(n-5)*59
    height=1047+dy
    title='Five-layer schematic' if n==5 else 'Eight-layer training architecture'
    put(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 {height}" width="1160" height="{height}" role="img" xml:lang="en">')
    put(f'<title>{title} of A0 and A13p</title><desc>Compare the first layer and final attention. Filled heads apply RoPE. Each key head serves two queries.</desc><defs>')
    for c in [deep,gray,emb,local]:
        put(f'<marker id="m{c[1:]}" markerWidth="9" markerHeight="9" orient="auto" refX="8" refY="4.5" markerUnits="userSpaceOnUse"><path d="M0 0L9 4.5L0 9L2 4.5Z" fill="{c}"/></marker>')
    put('</defs>')
    box(0,0,1160,height,white,r=0)
    label(38,35,title.upper(),16,deep,600,'start')
    label(1122,35,'A0  vs.  A13p      /      128 dimensions per head',16,gray,400,'end')
    path(f'M38 51H1122 M580 72V{974+dy}',edge,1.25)
    side(n,False,14)
    side(n,True,586)
    path(f'M38 {994+dy}H1122',edge,1.25)
    label(580,1024+dy,'All earlier layers apply RoPE to every Q and K head. Each pair of query heads shares one key head and one value head.',15.5,gray)
    put('</svg>')
    return '\n'.join(out)

def viewer():
    sections=[]
    for n in [5,8]:
        img=build(n).replace('id="m',f'id="v{n}m').replace('url(#m',f'url(#v{n}m')
        cue=('五层示意把真实模型中连续的六个全局注意力层缩为三个。看右侧 L1 和 L5。' if n==5 else
             '八层图按训练配置逐层展开。看右侧 L1 和 L8。L2 至 L7 两边结构对齐。')
        hide=' hidden' if n==8 else ''
        sections.append(f'<section id="depth{n}"{hide}><p>{cue}紫色实心头施加 RoPE，空心头跳过旋转，仍参与注意力。</p><div class="flow" tabindex="0">{img}</div></section>')
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>A13p 末层哪些头保留了 RoPE？</title>
<style>
*{box-sizing:border-box}body{font:17px/1.65 system-ui,sans-serif;color:#14283f;margin:0}
main{max-width:1192px;margin:auto;padding:20px 16px 40px}h1{font-size:clamp(22px,3vw,30px);margin:0 0 10px}
nav{display:flex;gap:8px;flex-wrap:wrap}button{border:1px solid #ccd9ea;border-radius:7px;font:inherit;cursor:pointer;padding:6px 14px;color:#314466;background:white}
button[aria-pressed=true]{background:#3356ae;color:white;border-color:#3356ae}
p{margin:9px 0}section p{color:#4b6179}.flow{overflow:auto}svg{width:100%;min-width:1000px;height:auto;display:block}
summary{color:#3356ae;cursor:pointer}small{display:none}@media(max-width:1040px){small{display:block;color:#50637a}}
[hidden]{display:none}details{margin-top:14px}b{color:#00796f}
</style>
<main><h1>A13p 末层保留了一半的 RoPE 头</h1>
<nav hidden aria-label="选择图示深度"><button aria-pressed="true" aria-controls="depth5">五层示意</button><button aria-pressed="false" aria-controls="depth8">真实八层</button></nav>
<small>左右滑动查看两列。</small>
<div aria-live="polite">SECTIONS</div>
<p><b>看一对查询头。</b>按 1 开始编号，Q1 和 Q2 共用 K1、V1。Q1、Q2 和 K1 都旋转。Q9 和 Q10 共用 K5、V5，这两个 Q 和 K5 都不旋转。所有 V 都不做位置旋转。没有旋转的头仍然受因果掩码限制。</p>
<p><b>再看一个头内部。</b>每个 Q 头的 128 维分为四段，各 32 维。第 1、3 段从首层输出 F 投影，第 2、4 段从倒数第二层输出 G 投影。两类头都采用这种分法。K 来自 G，V 来自词嵌入 E。图中长线传递激活。</p>
<details><summary>模型口径和源码定位</summary>
<p>真实训练任务 A13p 的 arm 为 paired。A0 采用标准因果注意力。两边均有 8 层，每层有独立的路由器和 8 个专家，每个位置选择 2 个。隐藏状态为 T × 1024，省略批次维。首层窗口包括当前词元在内的最近 16 个位置，中间各层和末层可见整个前缀。两列对齐表示模块结构相同，实际激活可以不同。</p>
<p>末层对各来源先做归一化，再分别投影并归一化 Q 和 K。单个 K、V 头为两个 Q 头所用。输入词嵌入与输出投影共享权重。各层参数独立。图示解释计算路径，不据此断言某条路径单独带来收益。</p>
<p>训练记录在 remote/a13p/results/train/source.json。发布代码为 release/a0_bridge.py 的 LayerRead.forward_features、release/ph_gqa.py 的 joint_q 和 last_read，以及 release/native/moe_baseline/model.py 的 Attention.forward。</p></details>
</main><script>
const nav=document.querySelector('nav'),buttons=Array.from(document.querySelectorAll('button')),panels=Array.from(document.querySelectorAll('section'));
buttons.forEach((b,i)=>b.onclick=()=>buttons.forEach((item,j)=>{item.setAttribute('aria-pressed',String(i===j));panels[j].hidden=i!==j}));
nav.hidden=false;
</script></html>"""
    (HERE/'index.html').write_text(html.replace('SECTIONS',''.join(sections)))

if __name__=='__main__':
    for n in (5,8):
        svg=HERE/f'moe_{n}.svg'
        svg.write_text(build(n))
        subprocess.run([sys.executable,'-B',str(PD),'screen',str(svg),'--pixels','1160'],check=True)
    viewer()
