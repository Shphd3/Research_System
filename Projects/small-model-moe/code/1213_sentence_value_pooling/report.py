"""Offline illustrated reading copy. Text and checks describe this frozen E03 run."""
from pathlib import Path
import json,sys
fig,out=map(Path,sys.argv[1:])
def svg(k):return (fig/(k+'.svg')).read_text()
variants={l:[svg('locker'+l),svg('flow'+l)] for l in ['3','13','23']}
pages=[]
def page(kind,title,body,source):
    idx=len(pages)+1
    pages.append(f'<section id="p{idx}"><header><strong>小模型研究　 /　 E03</strong><span>{kind}</span></header><article><h1>{title}</h1>{body}</article><footer><span>{source}</span><b>{idx:02d}　/　05</b></footer></section>')
controls='''<nav aria-label="选择干预层"><span>只改变一层</span><button data-layer="3">L3</button><button data-layer="13">L13</button><button data-layer="23" aria-pressed="true">L23</button></nav>'''
page('问题与实测例子','按句平均 V，哪些事实会丢？',f'''
<p class="lead">L23 的平均预测损失下降了。可是，原本答对的 628 对题中，仍有 96 对丢了答案。要看一次合并是否可靠，需要追踪同一道题。</p>
<p>我们希望用更少的存储保住细节。前两次实验发现，同一句的词位有时很像。替换部分词位的内容也会改变答案。这两点给了我们一个问题。能否让一句话共用一份内容？</p>
<p>模型读到一句话时，会给每个词位留下一个值向量 V。我们把这句话的 V 取平均，填回各个原位置。模型读哪些位置、各读多少，都保持原样。</p>
{controls}<figure id="picture">{svg('locker23')}</figure>
<h2>先看橙柜，再看银柜</h2>
<p id="caseRead">原来橙柜排第一。L23 平均后，橙柜仍领先金柜，但银柜从 13.7% 升到 25.1%。这时模型会说出放台灯的柜色。</p>
<p class="note">这是正式题库中的一个实测例子。我们事后按编号找出第一道 L13 保住、L23 丢失的题。四个概率取自全词表，合计无需等于 100%。</p>''','直接问物品名 · 故事 3 · 问题 0 · 原版 0 · 完整英文题见 examples.json')
page('怎样做对照','去掉词位差异，再换柜色',f'''
<p>按句平均后还答得对，有两种可能。解释 A 是均值保住了有用的信息。解释 B 是这次读取本来就很少影响答案。要区分它们，必须先试着改变事实。</p>
<figure>{svg('groups')}</figure>
<h2>同一问题做三次</h2>
<p>先保留原来的四句话。再另写一版，只对调两台计算器的柜色。只把两句计算器记录的 V 交给原问题。第三次改换两盏灯的记录，作为无关对照。</p>
<p>每次都先确定 V 的来源，再按图分组。错位平均分别平移 4 格和 5 格。两次独立计分后再平均。图里只画了 4 格这一种。</p>
<h2>看预测往哪边移动</h2>
<p>例题原来该答橙色。用橙色分数减去金色分数。若换入金柜信息后，这个分差下降，就说明预测向金色移动。再扣掉换台灯时的下降量，得到净变化 F。</p>
<p class="note">模型为冻结的 Qwen3-0.6B-Base。只改答前末词的这一次读取。保留原问题的 Q、K 和全部注意力权重。后续层正常重算。没有训练，也没有缩短缓存。</p>''','示意图 · 每句 9 个词元，圈出柜色的位置 · E03 Protocol 第 9–11 节')
page('逐层结果','相似度最高，原有答案就保留得最好吗？',f'''
<figure>{svg('aligned')}</figure>
<h2>先看 L13，再看 L23</h2>
<p>L13 的句内相似度相对跨句最高，但差值仍是负数。在这批重复句式里，三个层点的同句词对都没有比等距跨句词对更像。</p>
<p>L13 和 L23 按句平均后的损失都下降约 0.08 nat。丢失率却从 2.23% 变成 15.29%。相近的平均损失，可以伴随很不同的事实风险。L3 的句内相似度更低，却只丢了 9 对。</p>
<p class="note">每层单独干预。每对题包含两种相反的柜色安排。两版的全词表首选都正确才算通过。损失只算下一个柜色词。区间来自 20,000 次配对重抽。</p>''','主分析 · 128 个故事 · 2,048 条提示 · 1,024 对题 · results.csv')
page('原题得失','平均改善与丢失答案可以同时发生',f'''
<p>交叉熵取正确颜色概率的负对数。只要很多题的正确色概率上升，平均损失就可能下降。另一些题仍可能被错误颜色超过。</p>
{controls}<figure id="flow">{svg('flow23')}</figure>
<h2>随机抽一个词，能代表整句话吗？</h2>
<p>每句话随机抽一个 V，填回这句话。每个位置轮到一次。在相同的 628 对题中，随机取词的平均丢失率在三层都高于取均值。</p>
<table><thead><tr><th>原来答对的题中丢了多少</th><th>L3</th><th>L13</th><th>L23</th></tr></thead>
<tr><td>按句平均</td><td>1.43%</td><td>2.23%</td><td>15.29%</td></tr>
<tr><td>等长错位平均</td><td>1.35%</td><td>3.11%</td><td>9.16%</td></tr>
<tr><td>本句随机取一个位置</td><td>2.72%</td><td>8.58%</td><td>27.58%</td></tr></table>
<p class="note">随机取词共 9 次。每次先计算丢失率，再在故事内平均。重复抽取没有增加独立故事数。模型在读到颜色词之前，还看不到本句后面写的柜色。</p>''','按故事配对 · transitions.csv 记录每对题的得失 · 错位与随机对照见 results.csv')
page('证据边界与下一项判断','换入事实，答案真的会跟着走吗？',f'''
<p>原始逐词读取时，L3 的净变化 F 为 +0.00007，L13 为 +0.00063。即使先取每道题变化的绝对值，作用也很小。两层更符合解释 B。这次读取对换柜不敏感。</p>
<figure>{svg('positions')}</figure>
<p>L23 原始净变化是 −0.295。按句平均后是 −0.027。均值接近零，部分来自第一句与第三句的作用方向相反。不能把这层归为不敏感。</p>
<h2>这轮能决定什么？</h2>
<p>三个层点都没有满足“先证明有用，再证明保留”的条件。L13 的损失降幅比 L3 更大，但原始换柜作用都太弱。因此不能推断中层更能保留有用的细节。</p>
<p>L23 的按句丢失率比错位高 6.13 个百分点。同时 95% 区间为 2.22 到 10.04 个百分点。现有证据不足以优先选句界。</p>
<p class="note">下一项建议是保留同样的人物、物品、柜色和提问，只调换记录顺序。看作用方向是跟着事实走，还是随句子位置改变。这项对照尚未执行。</p>''','定向检验见 Protocol 第 15 节 · 图中为位置分项，不能推断一般语义分工')
css="""
*{box-sizing:border-box}body{margin:0;background:#eef3f5;color:#183447;font:17px/1.65 'Noto Sans CJK SC','Microsoft Yahei','PingFang SC',sans-serif}
section{max-width:980px;position:relative;margin:26px auto;background:white;padding:40px 60px 88px;box-shadow:0 2px 16px #092e420b;border-radius:14px}
header,footer{display:flex;justify-content:space-between;color:#576e7f;font-size:14px;align-items:center;gap:12px}
header{border-bottom:1px solid #d3e1e5;padding-bottom:12px}
strong,b,h2{color:#006e66}h1{font-size:32px;margin:20px 0 12px;line-height:1.4;letter-spacing:-.2px}h2{margin:14px 0 4px;font-size:21px}
p{margin:8px 0 12px}p.lead{font-size:19px;font-weight:600}p.note{font-size:15px;color:#4c6577;border-left:3px solid #aac9c4;padding-left:12px;margin-top:16px}
nav{display:flex;align-items:center;gap:8px;padding:8px 4px;justify-content:center;background:#f1f7f7;border-radius:9px;font-size:15px}
nav span{margin-right:12px}button{font:inherit;border:1px solid #abcdc7;background:white;border-radius:8px;min-width:65px;cursor:pointer;color:#17465b;padding:5px 13px}
button[aria-pressed="true"]{background:#00756c;color:white;border-color:#00756c}button:hover{box-shadow:0 0 0 2px #aacdc4}
footer{position:absolute;bottom:27px;left:60px;right:60px;border-top:1px solid #cfdee0;padding-top:10px;font-size:13px}footer b{white-space:nowrap}
figure{margin:15px 0;overflow:auto}svg{display:block;width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:16px;font-variant-numeric:tabular-nums}
td,th{padding:6px 10px;text-align:right;border-bottom:1px solid #d8e3e7}td:first-child,th:first-child{text-align:left}th{background:#f0f6f7}
@media screen and (max-width:680px){section{border-radius:0;padding:24px 16px;margin:9px auto}body{font-size:16px}h1{font-size:24px}h2{font-size:19px}p.lead{font-size:17px}button{min-width:48px;padding:5px 8px}header{font-size:12px}figure svg{min-width:615px}figure:before{content:'左右滑动查看全图';display:block;font-size:12px;color:#607889}footer{position:static;font-size:11px;margin-top:15px}td,th{padding:5px 3px;font-size:13px}}
@page{size:A4;margin:0}
@media print{*{-webkit-print-color-adjust:exact;print-color-adjust:exact}body{background:white;font-size:15.6px;line-height:1.63}
section{width:210mm;height:296.6mm;margin:0;padding:11mm 15mm 14mm;border-radius:0;box-shadow:none;break-after:page}
section:last-child{break-after:auto}nav{display:none}header{font-size:13px}footer{font-size:11.2px;bottom:9mm;left:15mm;right:15mm}h1{font-size:27px;margin:17px 0 10px}h2{font-size:18px;margin:12px 0 4px}
p{margin:6px 0 9px}p.lead{font-size:17px}p.note{font-size:13.8px}figure{margin:10px 0;overflow:visible}table{font-size:14.5px}td,th{padding:5px 8px}}
"""
js="""
const scenes=SCENES;
const notes={3:'L3 平均后，正确的橙柜仍排第一。它的预测概率从 20.8% 升到 22.7%。',13:'L13 平均后，橙柜从 20.8% 升到 24.9%，仍然领先银柜。',23:document.querySelector('#caseRead').textContent};
function choose(l){
 document.querySelector('#picture').innerHTML=scenes[l][0];
 document.querySelector('#flow').innerHTML=scenes[l][1];
 document.querySelector('#caseRead').textContent=notes[l];
 for(const b of document.querySelectorAll('button'))b.setAttribute('aria-pressed',String(b.dataset.layer===l));
}
for(const b of document.querySelectorAll('button'))b.addEventListener('click',()=>choose(b.dataset.layer));
choose('23');
""".replace('SCENES',json.dumps(variants,ensure_ascii=False))
doc='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>按句平均 V，哪些事实会丢？</title><style>'+css+'</style></head><body>'+''.join(pages)+'<script>'+js+'</script></body></html>'
(out/'report.html').write_text(doc)
