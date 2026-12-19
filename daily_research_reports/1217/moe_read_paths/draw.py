"""Rebuild the N8e flow comparison and its offline layer-by-layer viewer."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CODE = ROOT/'Projects/small-model-moe/code/1217_unet_moe'
SOURCE = ROOT.parent/'MoE_Router/experiments/1217_unet_moe/analysis'
PD = ROOT/'.agents/skills/visual-research-explanation/scripts/paperdraw.py'
names = ['rg_native','rg_shallow','rl_gg','hl_gg','h_stack_fg']
recipe = json.loads((CODE/'recipes/n8e.json').read_text())
assert recipe == json.loads((SOURCE/'n8e/n8e.json').read_text())
conf = {m['label']:{**recipe['base'], **m} for m in recipe['models']}
for i,name in enumerate(names):
    m=conf[name]
    assert [m[x] for x in ['depth','dim','heads','experts','topk','hidden','balance','rotary']] == [3,256,4,4,2,256,'aux',True]
    assert m['lexical']==(i>=1) and m.get('first_window')==(16 if i>=2 else None)
    assert m.get('rotary_layers','rrr')==('rrn' if i>=3 else 'rrr')
    assert (m.get('match','gg'),m.get('coupling'),m.get('condition')) == (('fg','stack','g') if i==4 else ('gg',None,None))

def rows(filename):
    with (SOURCE/'eval_n8'/filename).open() as f:
        return list(csv.DictReader(f))
scores={r['model']:r for r in rows('summary.csv')}
comparisons={(r['plus'],r['minus']):r for r in rows('contrasts.csv') if r['bucket']=='tail_first'}
pairs=[(0,4),(0,1),(1,2),(2,3),(3,4)]
results=[]
for i,j in pairs:
    u,v=names[i],names[j]
    r=comparisons[v,u]
    a,b=scores[u],scores[v]
    assert a['params']==b['params']=='6558464' and r['n']=='338456'
    deltas=[y-x for x,y in zip(json.loads(a['tail_first_seeds']),json.loads(b['tail_first_seeds']))]
    assert len(deltas)==5 and math.isclose(mean(deltas),float(r['delta']),abs_tol=1e-12)
    assert all(math.isclose(x,y,abs_tol=1e-12) for x,y in zip(deltas,json.loads(r['per_root'])))
    results.append(dict(left=u,right=v,left_nll=a['tail_first'],right_nll=b['tail_first'],
                        **{k:r[k] for k in ['delta','lo','hi','n','per_root']}))
with (OUT/'evidence.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)

ink='#152B45'
slate='#4B6179'
grey='#718399'
rule='#CCD8E5'
white='#FFFFFF'
blue='#3156B2'
teal='#007669'
amber='#A25407'
warm='#FFF2DA'
mint='#DCF4ED'
ice='#E7EEFF'
out=[]
add=out.append
def txt(x,y,s,n=17,c=ink,w=400,align='middle',serif=False):
    family='Roboto Serif, Georgia, serif' if serif else 'Lexend, system-ui, sans-serif'
    add(f'<text x="{x}" y="{y}" text-anchor="{align}" font-family="{family}" font-size="{n}" font-weight="{w}" fill="{c}">{escape(str(s))}</text>')
def rect(x,y,w,h,fill,edge='none',r=8,sw=1.4):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{edge}" stroke-width="{sw}"/>')
def dot(x,y,r,c,edge='none',sw=1.8):
    add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="{edge}" stroke-width="{sw}"/>')
def path(d,c=slate,w=2.4,arrow=True):
    marker=f' marker-end="url(#arr{c[1:]})"' if arrow else ''
    add(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round"{marker}/>')
def down(x,y,y2,c=slate,w=2.4):
    path(f'M{x} {y}V{y2-2}',c,w)
def plus(x,y):
    dot(x,y,12,white,slate)
    path(f'M{x-5} {y}h10 M{x} {y-5}v10',slate,2,False)
def mask(x,y,local,c):
    # Scaled mask glyph. One square represents four sequence positions.
    for i in range(9):
        for j in range(i+1):
            rect(x+4*j,y+4*i,3.3,3.3,c if not local or i-j<4 else '#D4E7E5',r=.45)
def layer(y,n,local):
    c=teal if local else ink
    rect(62,y,436,60,'#F0FAF7' if local else '#F6F9FD','#A9DCD1' if local else rule)
    txt(88,y+36,'L'+str(n),17,c,600)
    mask(116,y+12,local,c)
    txt(166,y+26,'Local attention' if local else 'Global attention',17,c,600,'start')
    txt(166,y+47,'16 tokens, RoPE' if local else 'Causal, RoPE',14.5,slate,400,'start')
    path(f'M326 {y+30}h23',slate,2)
    rect(359,y+11,126,38,white,rule,5)
    txt(422,y+36,'Top-2 MoE',16,ink,600)
def state(y,s,text,c,bg):
    rect(108,y,344,40,bg,r=6)
    rect(108,y,42,40,c,r=6)
    txt(129,y+27,s,20,white,600)
    txt(166,y+26,text,17,c,600,'start')
    txt(437,y+26,'T × 256',15,c,400,'end')
def panel(i,offset):
    m=conf[names[i]]
    local=m.get('first_window')==16
    split=m.get('coupling')=='stack'
    lexical=m['lexical']
    rope=m.get('rotary_layers','rrr')[-1]=='r'
    heading=['Standard MoE','Embedding values','Local first layer','Deep query','Cross-layer MoE'][i]
    add(f'<g transform="translate({offset} 0)">')
    txt(28,85,heading,26,ink,600,'start',True)
    txt(531,84,names[i],16,slate,400,'end')
    state(111,'E','Token embeddings',amber,warm)
    down(280,151,173)
    layer(173,1,local)
    down(280,233,255)
    state(255,'F','Layer 1 output',teal,mint)
    down(280,295,317)
    layer(317,2,False)
    down(280,377,399)
    state(399,'G','Layer 2 output',blue,ice)
    # Long skips are activation paths. The residual passes outside the local query branch.
    if lexical:
        path('M452 131 H515 Q531 131 531 147 V486 Q531 502 515 502 H447 V522',amber,3.4)
        dot(452,131,4.2,amber)
    if split:
        path('M108 275 H63 Q47 275 47 291 V487 Q47 502 62 502 H87 V522',teal,3.4)
        dot(108,275,4.2,teal)
    path('M108 419 H36 Q23 419 23 432 V760 Q23 774 37 774 H265',white,8,False)
    path('M108 419 H36 Q23 419 23 432 V760 Q23 774 37 774 H265',blue,2.4)
    dot(108,419,4.2,blue)
    # Mark the layer boundary behind projection fan-out.
    txt(82,478,'L3',16,slate,600,'start')
    txt(363,493,'4 heads',15,slate,400)
    qx=165 if split else 126
    path(f'M280 439 V463 H{qx} V522',blue,2.8)
    if not lexical:path('M280 463 H447 V522',blue,2.8)
    down(280,463,524,blue,2.8)
    dot(280,463,4.4,blue)
    if split:
        rect(49,524,77,52,teal,r=6)
        rect(126,524,77,52,blue,r=6)
        txt(87,543,'F',17,white,600)
        txt(165,543,'G',17,white,600)
        txt(87,568,'32',15,white)
        txt(165,568,'32',15,white)
    else:
        rect(49,524,154,52,blue,r=6)
        txt(126,557,'G   /   64',18,white,600)
    for x,s,c in [(280,'G',blue),(447,'E' if lexical else 'G',amber if lexical else blue)]:
        rect(x-62,524,124,52,c,r=6)
        txt(x,557,s+'   /   64',18,white,600)
    for x,t in [(126,'Query'),(280,'Key'),(447,'Value')]:
        down(x,576,624 if x!=447 else 642,blue if x==280 else (amber if x==447 and lexical else slate))
        txt(x+11,602,t,15,slate,600,'start')
    rect(57,624,292,62,'#F3F6FC',rule)
    txt(203,650,'Causal attention weights',17,ink,600)
    txt(203,673,'RoPE on Q and K' if rope else 'No final RoPE',16,slate if rope else teal,600)
    path('M349 655 H430')
    dot(447,655,14,white,slate)
    txt(447,662,'×',22,ink,600)
    path('M447 669 V715 Q447 729 433 729 H420')
    rect(140,705,278,48,white,rule)
    txt(279,735,'Merge heads and project',17,ink,600)
    down(280,753,762,slate,2)
    plus(280,774)
    txt(63,766,'Residual G',15,blue,600,'start')

    # X fans out to both the scoring function and all expert MLPs.
    path('M280 786 V827 H137 V841')
    path('M280 827 H482',slate,2.2,False)
    rect(217,792,126,28,'#F6F9FD',rule,r=5)
    txt(280,812,'RMSNorm',16,slate,600)
    path('M292 774 H515 Q530 774 530 789 V940 Q530 956 514 956 H295',slate,2.2)
    rect(49,843,176,55,'#F3F6FC',rule)
    txt(137,864,'Top-2 router',17,ink,600)
    txt(137,890,'4 scores',15,slate)
    for j in range(4):
        x=292+55*j
        down(x+25,827,843,slate,1.9)
        rect(x,843,50,44,'#EDF2F8',rule,5)
        txt(x+25,870,'FF'+str(j+1),15,ink,600)
        down(x+25,887,904,slate,1.9)
    rect(291,904,219,26,'#E6ECF5',r=4)
    txt(400,923,'Weighted sum',16,ink,600)
    path('M225 872 H256 V917 H289')
    txt(222,922,'2 weights',15,slate,600,'end')
    path('M400 930 V936 H280 V943',slate,1.9)
    down(280,968,990)
    plus(280,956)
    rect(95,990,370,43,'#172F4B',r=7)
    txt(280,1017,'Norm and LM head     T × 8,192',17,white,600)
    add('</g>')

def figure(i,j):
    out.clear()
    add('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 1094" width="1140" height="1094" role="img" xml:lang="en">')
    add('<title>Attention and expert routing in two three-layer MoE models</title>')
    add('<desc>Read each column from top to bottom. Letters in the final attention head identify the activation source before projection.</desc>')
    add('<defs>')
    for c in [blue,slate,amber,teal]:
        add(f'<marker id="arr{c[1:]}" orient="auto" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" refX="9" refY="5"><path d="M0 0L10 5L0 10L2.4 5Z" fill="{c}"/></marker>')
    add('</defs>')
    rect(0,0,1140,1094,white,r=0)
    txt(37,33,'N8e    /    ATTENTION AND EXPERT ROUTING',15,blue,600,'start')
    txt(1103,33,'3 layers     /     4 experts per layer     /     6,558,464 parameters',15,slate,400,'end')
    path('M37 48 H1103 M570 66 V1033',rule,1.4,False)
    panel(i,9)
    panel(j,571)
    path('M37 1049 H1103',rule,1.4,False)
    txt(570,1073,'Q, K and V labels show the source and width per head. Each layer has its own router and four feedforward experts.',15,slate)
    add('</svg>')
    return '\n'.join(out)
def viewer():
    labels=['整体对比','① 值的来源','② 首层窗口','③ 末层位置旋转','④ 查询分半']
    cues=[
        '看右侧两条长线。棕线把词嵌入送到末层 V。绿线把第一层的局部信息送到每个头的半个 Q。沿蓝线往下看，K 和残差仍来自第二层。',
        '只看棕色路径。两边用同样的方式寻找位置。右侧从该位置的词嵌入投影出 V，左侧从已经融合上下文的 G 投影出 V。',
        '看 L1 的三角形。右侧的第 24 个位置只能读取第 9 到 24 个位置。第二层仍能读取全部前缀。',
        '看第三层的注意力权重。右侧取消本层对 Q 和 K 的位置旋转，前两层仍保留位置信息。这个改动在当前对照中使损失上升。',
        '只看每个头的 Q。左侧 64 维都来自 G。右侧前 32 维来自 F，后 32 维来自 G。两边的 K、V 来源及位置设置相同。']
    def caption(r):
        a,b,d,lo,hi=[float(r[k]) for k in ['left_nll','right_nll','delta','lo','hi']]
        return f'低频首见词损失　{a:.5f} → {b:.5f}　差值 {d:+.5f}　95% 配对区间 [{lo:+.5f}, {hi:+.5f}]'
    def pair_svg(idx):
        return figure(*pairs[idx]).replace('id="arr',f'id="f{idx}arr').replace('url(#arr',f'url(#f{idx}arr')
    buttons=''.join(f'<button type="button" aria-pressed="{str(i==0).lower()}">{t}</button>' for i,t in enumerate(labels))
    panels=''.join(f'<section {"" if i==0 else "hidden"}><p>{cues[i]}</p><strong>{caption(r)}</strong><div class="canvas" tabindex="0">{pair_svg(i)}</div></section>' for i,r in enumerate(results))
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>普通 MoE 和跨层 MoE 在哪里分开？</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#152b45;background:#fff;font:17px/1.65 system-ui,sans-serif}
main{max-width:1172px;margin:0 auto;padding:20px 16px 40px}
h1{margin:0 0 10px;font-size:clamp(23px,3vw,32px)}p{margin:10px 0}strong{font-variant-numeric:tabular-nums;color:#15524c}
nav{position:sticky;top:0;background:white;z-index:1;white-space:nowrap;overflow:auto;padding:8px 0;border-bottom:1px solid #d6e1ec}
button{font:inherit;font-size:16px;background:white;border:1px solid #c5d5e4;border-radius:7px;padding:6px 13px;margin:0 8px 0 0;color:#314962;cursor:pointer}
button[aria-pressed=true]{background:#3156b2;color:white;border-color:#3156b2}
.canvas{overflow:auto}svg{display:block;width:100%;min-width:992px;height:auto}
aside{color:#4b6179;font-size:15px;border-top:1px solid #dbe3ed;padding-top:12px}
small{display:none;color:#4b6179}@media(max-width:1024px){small{display:block}}
[hidden]{display:none}summary{cursor:pointer;color:#3156b2}code{overflow-wrap:anywhere}
</style>
<main><h1>路由之前，模型从哪里读取信息？</h1>
两边每层都有四个专家，路由器都选两个。切换下方对照，沿同一条数据路径看每项改动。
<nav aria-label="选择对照" hidden>BUTTONS</nav>
<small>左右滑动图形可对照两列。</small>
<div aria-live="polite">PANELS</div>
<aside>
<p>举例看第 24 个位置怎样读第 10 个位置。第 24 位的 Q 和第 10 位的 K 共同决定匹配分数，再和所有可见位置一起归一化。第 10 位贡献的内容是它的 V 乘以相应权重。这是计算示例，图中没有假定第 10 位获得高权重。</p>
<p>本组低频首见词损失最低的是保留末层位置旋转的 rl_gg（6.79555）。查询分半的收益仅在固定末层无旋转的对照里得到检验。不能据此推断分半和保留旋转组合后还会有相同增益。</p>
<details><summary>张量形状、权重与证据来源</summary>
<p>省略批次。T 为序列长度，评估时为 256。E、F、G 均为 T × 256。局部窗口包含当前位置。上方两层简写了归一化与残差。末层的三个来源先用该层同一组 RMSNorm 参数归一化，再分别投影，每头 Q、K、V 各 64 维。四头读回结果合并回 256 维，经过输出投影后与 G 相加。</p>
<p>每个位置归一化后的 256 维输入同时供路由器和专家使用。四个前馈专家各有独立参数，参考实现计算四个输出。路由分数最高的两项通过 softmax 得到非零权重，加权和再加回残差。长线复用激活，层与层之间的投影、路由和专家权重独立。词嵌入与输出投影也各自训练。</p>
<p>结构来自 1217_unet_moe 的 recipes/n8e.json、per_layer.py 和 joint_query.py。实测来自 analysis/eval_n8 的 summary.csv、contrasts.csv。EVAL 有 8192 条序列，338456 个低频首见目标。按五个配对种子求平均，单位为 nats/token。差值为右减左，负数更好。区间按种子和文档配对重采样，未校正多重比较。各配置独立训练，四个局部差值只适用于图示条件。</p>
</details></aside></main>
<script>
const nav=document.querySelector('nav'), buttons=[...nav.querySelectorAll('button')], panels=[...document.querySelectorAll('section')];
nav.hidden=false;
buttons.forEach((b,i)=>b.addEventListener('click',()=>{
const y=nav.getBoundingClientRect().top;
buttons.forEach((e,j)=>{e.setAttribute('aria-pressed',String(j===i));panels[j].hidden=i!==j});
if(y<2)nav.scrollIntoView({block:'start'});
}));
</script></html>'''
    (OUT/'index.html').write_text(html.replace('BUTTONS',buttons).replace('PANELS',panels))

if __name__=='__main__':
    viewer()
    svg=OUT/'moe.svg'
    svg.write_text(figure(0,4))
    subprocess.run([sys.executable,'-B',str(PD),'screen',str(svg),'--pixels','1140'],check=True)
