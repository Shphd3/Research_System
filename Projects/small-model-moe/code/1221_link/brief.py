"""Build the standalone comparison from the verified records."""
import csv,sys,json
from pathlib import Path
p,out=map(Path,sys.argv[1:3])
def rows(table): return list(csv.DictReader((p/(table+'.csv')).open()))
def series(table,arm=''):
    return {r['contrast']:tuple(float(r[k]) for k in ('mean','lo','hi')) for r in rows(table) if r.get('arm','')==arm}
c=series('dclm_effects')
m,l=series('locality','full'),series('locality','latest')
blue='#225b9c'; green='#087567'; ink='#182f46'; grey='#52677d'; red='#ad512b'
def text(x,y,t,s=18,color=ink,align='start',bold=480):
    return f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" font-size="{s}" font-weight="{bold}">{t}</text>'
def line(x,y,b,t,color,w=1):
    return f'<path d="M{x} {y} L{b} {t}" stroke="{color}" stroke-width="{w}"/>'
def fig(name,title,h,margin,grid,ticks,items,scale=1):
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 910 {h}" role="img" aria-label="{title}" font-family="Arial, Helvetica, sans-serif"><rect width="910" height="{h}" fill="white"/>'
    svg+=text(22,36,title,22,ink,bold=700)
    ax=h-63
    def x(z):return round(margin+(730-margin)*(z-grid[0])/(grid[1]-grid[0]),2)
    for tick in ticks:
        svg+=line(x(tick),60,x(tick),ax,'#8498aa' if tick==0 else '#d9e3eb',1.5)
        svg+=text(x(tick),ax+23,f'{tick:g}',17,grey,'middle')
    svg+=text(828,66,'Mean',16,grey,'middle')
    for i,(label,(mu,lo,hi),color) in enumerate(items):
        y=87+i*(ax-110)/max(1,len(items)-1)
        svg+=text(22,y+6,label,18,ink)
        a,b,z=x(lo*scale),x(hi*scale),x(mu*scale)
        svg+=line(a,y,b,y,color,3)+line(a,y-6,a,y+6,color,2)+line(b,y-6,b,y+6,color,2)
        svg+=f'<circle cx="{z}" cy="{y}" r="6.7" fill="{color}" stroke="white" stroke-width="1.5"/>'
        svg+=text(828,y+6,f'{mu*scale:+.3f}' if scale>1 else f'{mu:.4f}',19,color,'middle',700)
    svg+=text(22,h-10,'Paired 95% bootstrap intervals   /   256 documents',16,grey)
    svg+=text(889,h-10,'Higher favors guidance' if scale>1 else 'Lower is better',16,ink,'end',650)+'</svg>'
    (out/(name+'.svg')).write_text(svg)
    return svg
a=fig('guidance','Loop13  /  R4 guidance over aligned R3    ·    Loss reduction (0.001 nat/token)',267,250,(-1,3.5),[-1,0,1,2,3],
      [('vs. shifted scores',c['R4_3_mis-soft'],blue),('vs. unrelated keys',c['R4_3_otherK-soft'],blue),('vs. no guidance',c['R4_3_S-soft'],red)],1000)
items=[]
for data,name in [(m,'Mix'),(l,'Latest')]:
    for k,txt,col in [('K8','8 K',grey),('KF4','4 K + 4 F',blue),('F8','8 F',green)]:
        items.append((name+'   /   '+txt,data[k],col))
b=fig('budget','V6  /  Eight extra vectors per head    ·    Excess loss (nat/token)',391,211,(0,.405),[0,.1,.2,.3,.4],items)
sample=rows('b_decompose')
slices=[]
for model,tag in [('full','Mix'),('latest','Latest')]:
    for style,desc in enumerate(['office','lab']):
        d={r['component']:r for r in sample if r['arm']==model and int(r['prompt'])==style and r['path']=='skip8'}
        slices.append(dict(label=tag+' · '+desc,**{k:float(d[k]['I']) for k in ('NLL','mass','choice')},ci=[float(d['choice'][u]) for u in ['lo','hi']]))
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>已有上一轮，深层还要留下什么？</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f4;color:#152f44;font:17px/1.77 system-ui,"Noto Sans CJK SC",sans-serif}main{max-width:1010px;margin:auto;padding:32px 30px 72px}
header{border-top:5px solid #17384c;padding:19px 0 5px}small,.small,figcaption{color:#496174;font-size:15px}h1,h2,h3,p{margin:0 0 13px}h1{font-size:clamp(27px,4vw,40px);line-height:1.35;margin:12px 0 15px;letter-spacing:-.02em}h2{font-size:24px;line-height:1.45}h3{font-size:19px}header p{font-size:19px}section{margin-top:26px;border-top:1px solid #c3d2d9;padding-top:24px}
b,strong{color:#08695d}figure{margin:15px 0}figure>div,.scroll{overflow:auto;background:white;border-radius:4px}svg{width:100%;min-width:755px;height:auto;display:block}figcaption{margin-top:6px}table{border-collapse:collapse;text-align:right;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums}th,td{padding:8px 14px;border-bottom:1px solid #dbe5e6}th{color:#446375;font-weight:550;font-size:15px}th:first-child,td:first-child{text-align:left}
em{font-style:normal;color:#9e4623}details{margin-top:15px;padding:10px 16px;background:#e9efef}summary{cursor:pointer;font-weight:600}details p{margin:10px 0 0}.note{border-left:4px solid #0b7868;padding:8px 16px;background:#e5f1ee;margin:14px 0}.formula{font-variant-numeric:tabular-nums;font-size:19px;padding:10px 14px;background:white;margin:10px 0}select,button{font:inherit;color:#183749;min-height:40px;border:1px solid #7c959c;border-radius:5px;padding:4px 11px;background:white;cursor:pointer}button{margin-left:8px}form{margin:12px 0}footer{font-size:14px;color:#496174;margin-top:30px} @media(max-width:650px){main{padding:17px 15px}body{font-size:16px}header p{font-size:17px}h2{font-size:21px}td,th{padding:7px 9px}figure>div{border-right:2px solid #c7d6db}}
</style><main><header><small>组会复验　/　Loop Transformer　·　2026 年 12 月 21 日</small>
<h1>已有上一轮，深层还要留下什么？</h1>
<p>在睿钧模型的第四轮，深层分数发给正确位置，比发错位置好。但<b>不发这四个分数，预测几乎一样好</b>。在我们的 V6 里，优先补回深层读出的内容，比补同样多的键更有效。两项观察的共同参照都是“只用前层能做到多好”。</p></header>
<h2>01　四组分数真的在帮模型找词吗？</h2>
<p>睿钧在 14:35 修正了说法。浅层仍读全部 128 个位置。我们用第四轮每 32 个位置的平均键，给这组算一个分数，再加到对应的 32 个浅层读取分数上。第三轮的键和值先线性对齐到第四轮。没有拿到当时的算式和原表，这里按口述重建。</p>
<figure><div>@@A@@</div><figcaption>先看第三行。横轴是对照损失减去正确引导的损失，单位为千分之一 nat/目标词。点在零右边表示引导更好。区间跨零，表示还分不清改善或损伤。窄屏可横向滑动图表。</figcaption></figure>
<p>同一批 DCLM 续写中，只读最高分的 32 个位置，反而比读全部对齐后的浅层多损失 <b>0.00738</b>。硬选和加权是两个不同操作。</p>
<details open><summary>为什么恢复了 87%，还不能说深层在导航？</summary>
<p>另做一次干预。用深层均值加上浅层估计的组内差异，重建每个位置的键和值。与上图的引导操作分开计算。表里为相对完整模型的增损，越小越好。</p>
<div class="scroll"><table><tr><th>第四轮保留的内容</th><th>XSum</th><th>DCLM</th></tr><tr><td>仅四组均值</td><td>0.032127</td><td>0.025446</td></tr><tr><td>仅对齐第三轮</td><td>0.006704</td><td>0.003765</td></tr><tr><td>四组均值 + 第三轮组内差别</td><td>0.006329</td><td>0.003226</td></tr></table></div>
<p>DCLM 中，补偿后收回了 87.3% 的压缩损伤，单用对齐第三轮已收回 85.2%。多存四组实际多收回 2.1 个百分点。XSum 分别为 80.3% 和 79.1%。第四轮是查看各轮后选出的观察。预先关注的第六轮在 XSum 上只压四组的增损区间跨零，不能算可靠恢复率。</p></details>
<section><h2>02　放回 V6，深层提供的是键还是内容？</h2>
<p>L 表示展开层。L4 写入后，下一次写入是 L6。我们在另一批文章上学一个固定映射，用 L4 的键和值估计 L6 的键和值。再保留 L6 的少量真实均值。<b>K 参与决定读哪里，F 是第二条路径实际读到的值。</b>Mix 的 F 融合了历史值，Latest 的 F 只用最新值。两者都保留 V₀ 直读。</p>
<h3>先分清整段和局部</h3>
<p>把 128 个历史位置平分成四组。对第 17 个位置，用第 1–32 位的真实 F 均值，替换同一组的估计均值。保留第 17 位相对组均值的偏差。错位条件则把另一组的真实均值发给它。K 在这几组实验中始终用 L4 的估计。</p>
<div class="scroll"><table><tr><th>补回的值</th><th>Mix 增损</th><th>Latest 增损</th></tr>
<tr><td>不补</td><td>0.3439</td><td>0.2186</td></tr><tr><td>整段一个均值</td><td>0.2422</td><td>0.1697</td></tr><tr><td>四组，原位</td><td><b>0.2172</b></td><td><b>0.1563</b></td></tr><tr><td>四组，循环错开一组</td><td>0.2948</td><td>0.2261</td></tr></table></div>
<p class="note">Mix 的四组一共改善 0.1267，其中整段校正就改善了 0.1017，约占 80%。局部再贡献 0.0250。这个“局部”指同篇、同头、连续 32 个位置，尚无主题语义标注。</p>
<h3>再把相同存储预算分给 K 和 F</h3>
<figure><div>@@B@@</div><figcaption>这次越靠左越好。各模型都以自己的完整预测为零点。每头额外保留八个 128 维均值向量。每侧八组时每组 16 个位置，平分预算则每侧四组。两模型都用第 30,518 步，替换 L6 到 L9 的四次历史读取。</figcaption></figure>
<p>8 F 在两模型上都优于 8 K。相对平分，Mix 另改善 0.00949，Latest 只改善 0.00243，后者的配对区间跨零。<b>即便用 8 F，仍然远超 0.01 的增损初筛线。</b>原始 K 可能很重要，同时又可以由 L4 部分预测。这次只比较已有估计后再存哪些修正。</p>
<details><summary>这能省多少？</summary><p>假设其他四个写入点本来就保留。V6 原有 5 × 128 = 640 个等价 KV 行。L6 用 8 个半行宽的向量代替 128 行，合计变成 516 行，理想少 19.4%。按 BF16 单请求节省 248 KiB。仿射映射另需 514 KiB，可跨请求分摊。重放仍按 128 行读取，未测真实带宽、显存或加速。</p></details></section>
<section><h2>03　删掉一轮后，模型到底失去了什么？</h2>
<p>直接题告诉你 Alice 办公室的密码。两步题告诉你 Alice 在绿办公室，再给绿办公室的密码。问题、答案词和位置都一样。把两人的办公室互换，正确答案应该跟着换。</p>
<p>完整模型在一个词出现、另一个词没出现时每格 512/512 都能选中。加入竞争词后，换办公室前后都答对的两步题，每格只有 <b>8–13 对 / 1,024 对</b>。跨模板读出和 L8 相关状态替换都没给出稳定的组合证据。</p>
<h3>保持最后一层 L9，只跳过 L8</h3>
<p>用两步题的跳轮增损减直接题的跳轮增损。正数表示两步题受影响更大。把它拆开，看损失落在哪一步。</p>
<form hidden><select aria-label="模型与模板" id="pick"></select><button type="reset">复原</button></form>
<div id="split" aria-live="polite"><div class="formula">Mix · office　+0.03787 = +0.03440 + 0.00347</div><p>候选内选择项的 95% 区间为 [−0.00260, +0.00964]。</p></div>
<p>第一项来自两个候选在整个词表里的合计概率。第二项来自选中正确候选的条件概率。Mix 的办公室题中约 91% 落在第一项。模型更愿意说出两个密码之一，也可能仍然不知道哪个属于 Alice。</p>
<p class="note">H1 关注组合答案是否更可读且被使用。H2 关注组合是否需要更多循环。两者都需要完整模型先通过换关系改答的检查。当前没有通过，不能拿这条曲线选停止点。</p></section>
<section><h2>接下来只回答一个问题</h2><p>已经能用 L4 和少量深层均值后，L6 还必须为哪些词位保留各自的值？先在相同字节下比较均匀分组和选择少量词位补偏差，计入位置索引。只有选位置确实有收益，才投入设计选择规则。</p></section>
<footer>数值来源　1221_link / hrj_effects、dclm_effects、v6_effects、locality、b_results、b_decompose。Loop13 三个种子，XSum 与 DCLM 各 256 篇检验。V6 两种结构各一个种子，第二图用另一批 256 篇，每篇 16 个目标。95% 区间按文章或题组配对重抽 10,000 次，未校正多项比较。图中各点区间不代替配对差区间。冻结模型，本地测量。</footer></main>
<script>
const rows=@@S@@, pick=document.getElementById('pick'), form=document.querySelector('form');
for (const r of rows) pick.add(new Option(r.label));
function fmt(x){return (x>=0?'+':'−')+Math.abs(x).toFixed(5)}
function update(){const r=rows[pick.selectedIndex];document.getElementById('split').innerHTML='<div class="formula">'+r.label+'　'+fmt(r.NLL)+' ≈ '+fmt(r.mass)+' '+fmt(r.choice)+'</div><p>候选内选择项的 95% 区间为 ['+r.ci.map(fmt).join(', ')+']。</p>'}
form.hidden=false;pick.onchange=update;form.onreset=()=>setTimeout(update,0);update();
</script></html>"""
(out/'index.html').write_text(html.replace('@@A@@',a).replace('@@B@@',b).replace('@@S@@',json.dumps(slices,ensure_ascii=False)))
