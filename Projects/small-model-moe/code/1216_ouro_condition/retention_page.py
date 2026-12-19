"""Build a local comparison from r6 and r5b. No model calls."""
import csv,sys,re,html
from tables import ROOT,np,Path,TOK,json
out=Path(sys.argv[1])
def rows(file):
    with open(out/file,encoding='utf-8-sig') as r:return list(csv.DictReader(r))
def tok(i):return TOK.decode([int(i)]).strip()
a=np.load(ROOT/'r4x/main.npz')
cases={}
for j in [28,0,1]:
    i=128+j
    shop,item=map(int,a['loc'][i])
    oldshop=tok(a['x'][i,shop]); newshop=tok(a['x'][i^2,shop]);thing=tok(a['x'][i,item])
    words=TOK.decode(a['x'][i].tolist())
    cells=re.findall(r'At (\w+), the code for the (\w+) is (\w+)\.',words)
    assert len(cells)==4
    codes={s:{k:v for name,k,v in cells if name==s} for s in [oldshop,newshop]}
    other=next(k for k in codes[oldshop] if k!=thing)
    traces={}
    for row in rows('repeat_items.csv'):
        if int(row['row'])!=j: continue
        assert row['old']==codes[oldshop][thing] and row['new']==codes[newshop][thing]
        traces[row['path']]=[[row['exit'+str(t)],float(row['gap'+str(t)]),int(row['ties'+str(t)])] for t in [2,3,4]]
    assert len(traces)==18
    cases[j]=dict(old=oldshop,new=newshop,thing=thing,other=other,codes=codes,prompt=words,traces=traces)
tags={'O':'旧','N':'新','M':'遮'}
def barplot(values,denom,title):
    result='<svg role="img" viewBox="0 0 356 '+str(34*len(values)+9)+'" aria-label="'+title+'">'
    for j,(name,val,col) in enumerate(values):
        y=j*34+8
        result+=f'<text x="0" y="{y+15}">{name}</text><rect x="112" y="{y}" height="19" width="183" rx="2" fill="#ebf0f3"/><rect x="112" y="{y}" height="19" width="{183*val/denom:.4f}" rx="2" fill="{col}"/><text text-anchor="end" x="354" y="{y+15}">{val}</text>'
    return result+'</svg>'
blue='#185586';gray='#8499a6';amber='#b35610'
paths={r['path']:int(r['new']) for r in rows('paths.csv') if r['exit']=='4' and r['panel']=='repeat'}
pathfig=barplot([(' · '.join(tags[s] for s in p),paths[p],color) for p,color in [('OMM',gray),('NMM',blue),('NOO',amber),('NNN',blue),('OON',blue)]],128,'128 问中最终答出新码的题数')
ex={(r['arm'],int(r['edit_after']),int(r['exit'])):int(r['hits']) for r in rows('exits.csv')}
exfig=barplot([(f'第 {j} 轮后改',ex['shop',j,4],blue) for j in (1,2,3)],256,'固定第四轮读答案，只改店名')
matrix=''
for arm,at,name in [('base',0,'原题答旧码'),('shop',1,'第 1 轮后改店'),('shop',2,'第 2 轮后改店'),('shop',3,'第 3 轮后改店')]:
    matrix+='<tr><th>'+name+'</th>'+''.join('<td>'+str(ex.get((arm,at,stop),'—'))+'</td>' for stop in [2,3,4])+'</tr>'
doc="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>后来又读到旧店名，早期换店还起作用吗？</title>
<style>
*{box-sizing:border-box}body{font:16px/1.65 system-ui,sans-serif;color:#1b354b;background:#f4f6f7;margin:0;font-variant-numeric:tabular-nums}main{max-width:900px;margin:auto;padding:30px 20px 55px}header,section{padding:18px 26px;margin-bottom:16px;border-radius:12px;background:white}header{border-top:4px solid #185586}h1{font-size:clamp(24px,4.5vw,32px);line-height:1.3;margin:.35em 0}h2{font-size:21px;line-height:1.45;margin:.28em 0 .55em}h3{font-size:17px;margin:.8em 0 .3em}p{margin:8px 0}small,.detail,footer{font-size:14px;color:#486077}select,button{color:#1b354b;background:#fff;padding:7px 10px;font:inherit;border:1px solid #b0bdc7;border-radius:6px;max-width:100%;cursor:pointer}button:hover,button:focus,select:focus{background:#e7f0f7}button[aria-pressed=true]{color:white;background:#185586}label{display:inline-block;margin:3px 10px 3px 0}table{border-collapse:collapse;width:100%;font-size:15px}td,th{padding:7px 4px;border-bottom:1px solid #e1e7eb;text-align:center}th{font-weight:600}td:first-child,th:first-child{text-align:left}.new{color:#155586;background:#e5f1fc;font-weight:700}.old{color:#93410c;background:#fdf0de;font-weight:600}#story{border-left:3px solid #185586;padding-left:12px;margin:15px 0}#modes{display:flex;gap:7px;flex-wrap:wrap;margin:12px 0}pre{white-space:pre-wrap;font:14px/1.55 ui-monospace,monospace;background:#f2f6f9;padding:8px}summary{cursor:pointer;color:#155586}svg{width:100%;max-width:510px;display:block;margin:10px auto}svg text{font:15px system-ui,sans-serif;fill:#183950}#tape{background:#f7fafc;padding:8px 12px;border-radius:8px}.blue{color:#155586}.bar{display:inline-block;height:10px;vertical-align:middle;border-radius:2px;background:#185586}.split{display:grid;grid-template-columns:1fr 1fr;gap:24px;align-items:start}details{margin-top:10px}footer{padding:4px 12px;overflow-wrap:anywhere}#outcome{min-height:2em;font-weight:600}#interactive[hidden]{display:none}@media(max-width:680px){main{padding:12px 8px}header,section{padding:14px}th,td{font-size:14px;padding:6px 2px}.split{display:block}h2{font-size:19px}button{font-size:14px;padding:6px 8px}#tape{padding:6px}label{margin-right:4px}}
</style></head><body><main>
<header><small>Ouro-1.4B　·　冻结权重　·　手工构造的英文查表题</small>
<h1>后来又读到旧店名，早期换店还起作用吗？</h1>
<p><b>第二轮的影响能留到最后。后面重新给旧店名，答案又能改回去。</b> 对同样的 128 问，后两轮都遮住店名时，第二轮换店让 32 题从旧码变成新码。给回旧店名，这 32 题都改回旧码。</p></header>
<section><h2>01　同一道题，只改提问里的店名</h2>
<div id="interactive" hidden>
<label>复核题号　<select id="sample"><option value="28">29　North 店的箱子</option><option value="0">1　Lake 店的书</option><option value="1">2　Lake 店的杯子</option></select></label>
<button id="reset">重置</button>
<div id="story"></div><table id="lookup"></table>
<details><summary>查看模型收到的原文</summary><pre id="raw"></pre></details>
<p>第 1 轮照原题计算。第 2 到 4 轮，选择提问中店名这个词能给后面词提供什么信息。取货表保持不变。</p>
<div id="modes"></div>
<div id="tape"><table><thead><tr><th>轮次</th><th>店名信息</th><th>当轮首选</th><th>新减旧分数</th></tr></thead><tbody id="result"></tbody></table><div id="outcome" aria-live="polite"></div></div>
<p class="detail">分数是新码与旧码的输出分数差。正数偏向新码，负数偏向旧码。首选从全部词中取。中间轮只读出，不把读出的词写回模型。</p>
<p id="guide"></p></div>
<noscript>第 29 题原问 North 店的箱子，旧码 brown。第二轮改成 South，新码 yellow。后两轮都遮住店名，三轮首选均为 yellow。给回 North，首选依次为 yellow、brown、brown。第 1 题买书时，即使后两轮都遮住，第四轮也答旧码。</noscript>
<details><summary>“给新”“给旧”和“遮住”具体做了什么？</summary>
<p>先把原题算完第一轮，复制两份。一路不动。另一路只对提问的店名词加一次换店变化。变化从使用另外 12 件商品的题中估计。没有把新码直接送进去。两路分别继续运行，存下每轮、每层该词的键和值。</p>
<p>再从原题第一轮的状态出发。每轮的 24 层都用所选路径同一层的店名键和值。键参与计算读多少，值提供读到的内容。各层的值都可以不同。其余位置接着上轮往下算。</p>
<p>遮住时，全部注意力头都禁止店名之后的词直接读这一列，剩余位置重新分配注意力。此前已经传到别处的信息仍在。遮挡不能消除第一轮已传出的旧信息。模型不使用生成缓存。</p></details></section>
<section><h2>02　先查能否保留，再查给回旧店名的作用</h2>
<div class="split"><div><h3>第 4 轮答新码的题数　/　128</h3>@@PATH@@<p class="detail">左侧按第 2、3、4 轮排列。每组使用相同的 32 张表，每表 4 问。遮表示禁止直接读取提问店名。</p></div>
<div><p><b>① 保留。</b> 后两轮都遮住，第二轮给新对给旧为 76 对 44。增加 25.0 个百分点，按表配对重抽的 95% 区间为 14.8 至 35.9 点。32 题转向新码，反向 0 题。</p>
<p><b>② 回填。</b> 固定第二轮给新。后两轮遮住时答新码的 76 题，给旧后全部改答旧码。另有 51 题仍答旧码，1 题输出其他词。</p>
<p><b>③ 反向。</b> 先给旧两轮，只在第四轮给新，126 题答新码。晚期读到的店名仍能改变答案。</p></div></div>
<details><summary>怎样排除只是猜中了新码？</summary>
<p>同题对照中，32 题随第二轮切换而变。再要求第二轮末已经答新码，还有 27 题同时满足这三个条件。第 29 题属于其中之一。其余题也纳入总数。这里不把 76/128 当作记住的比例。</p>
<p>第二轮给新时，104 题的新码位置在四码中平均注意力最高，113 题由输出头直接答出新码。指标分开统计。113 题中，后两轮都遮住，69 题最后仍答新码。后两轮给旧，112 题答旧码。</p>
<p>后两轮都遮住，第二轮给新相对给旧，有 127/128 题的新码相对旧码分数提高。后两轮都给旧时，平均分差仍提高 0.114，但两组最终答新码均为 0。早期影响和首选答案可以分离。</p>
<p>在另一组 32 表上，遮住后的对照为 80 对 38。把复核表改成另一问法，变成 55 对 47，差 6.25 点。遮挡本身也会降低原题能力。不能据此估算有多少信息被永久擦除。</p></details></section>
<section><h2>03　较晚编辑，和让模型多算几轮，分开看</h2>
<div class="split"><div><h3>固定跑完 4 轮，每次只改一次店名</h3>@@EXIT@@<p class="detail">64 张表共 256 问。条长为最终命中新店同款的题数。只改一次后自由计算，没有给回旧值。</p></div>
<div><h3>把答案读出的时点也列出来</h3><table><tr><th>操作</th><th>第 2 轮</th><th>第 3 轮</th><th>第 4 轮</th></tr>@@MATRIX@@</table><p class="detail">原题按旧码计分。换店按新码计分。横看同一次编辑，竖看不同编辑时点。横线表示编辑后还没有下一轮传递信息。</p></div></div>
<p>固定第四轮读答案，第一轮后改比第三轮后改多答对 8 题，差 3.13 个百分点，按表配对 95% 区间为 0.78 至 5.47 点。第三轮后改仍有 244/256 命中。换个问法，首轮后和第三轮后分别为 123/128 和 90/128。</p>
<p>同时改店名和商品时，分别在第一、二、三轮后操作，第四轮有 252、253、235 题答出新组合的码。只把两种变化加在问题末词，三次均为 0/256。结论依赖编辑位置。</p>
<p>这些读数来自同一个四轮模型。较早出口使用官方同一个输出头。没有比较训练轮数不同的模型，也没有测推理加速。</p></section>
<footer>依据　ByteDance/Ouro-1.4B 574fa66。无提示历史，合成表格。r4x、r6 repeat 使用种子 121637，r2、r5b 使用 121617。输出统计采用完整词表首选并保留失败题。第 29 题按结果挑选以展示分歧，第 1 题为原演示。逐题与排除并列的数据见同目录 CSV。以上解释仅限当前任务。</footer></main>
<script>
const cases=@@CASES@@, $=id=>document.getElementById(id);
const names={O:'旧',N:'新',M:'遮'};
let path='NMM';
const choices=['OMM','NMM','NOO','NNN','OON','NNM','NNO'];
for(const p of choices){const b=document.createElement('button');b.textContent=[...p].map(c=>names[c]).join(' · ');b.dataset.arm=p;b.onclick=()=>{path=p;paint()};$('modes').appendChild(b)}
function paint(){
 const j=$('sample').value,d=cases[j],c=d.codes;
 $('raw').textContent=d.prompt;
 $('story').innerHTML='原题问 <b>'+d.old+'</b> 店的 '+d.thing+'。把店名改为 <b>'+d.new+'</b>，正确答案应从 <b>'+c[d.old][d.thing]+'</b> 变成 <b>'+c[d.new][d.thing]+'</b>。';
 $('lookup').innerHTML='<tr><th>取货表</th><th>'+d.thing+'</th><th>'+d.other+'</th></tr>'+[d.old,d.new].map(s=>'<tr><th>'+s+'</th><td class="'+(s===d.old?'old':'new')+'">'+c[s][d.thing]+'</td><td>'+c[s][d.other]+'</td></tr>').join('');
 const info={O:d.old,N:d.new,M:'遮住'};
 for (const b of $('modes').children)b.setAttribute('aria-pressed',String(b.dataset.arm===path));
 $('result').innerHTML=d.traces[path].map(([w,g,t],k)=>'<tr><th>第 '+(k+2)+' 轮</th><td>'+info[path[k]]+'</td><td class="'+(w===c[d.old][d.thing]?'old':w===c[d.new][d.thing]?'new':'')+'">'+w+(t>1?' *':'')+'</td><td>'+(g>0?'+':'')+g.toFixed(2)+'</td></tr>').join('');
 $('outcome').textContent='最终首选　'+d.traces[path][2][0]+'　　 同组答新码　'+counts[path]+' / 128';
 $('guide').textContent=({'28':'先点“旧 · 遮 · 遮”，再点“新 · 遮 · 遮”。后两轮完全一样，答案却不同。接着点“新 · 旧 · 旧”，看答案在哪一轮变回去。','0':'看原来的买书题。新 · 遮 · 遮和新 · 旧 · 旧都答 pink。第三轮看分数，遮住时 brown 落后 0.25，给旧时落后 3.69。只看这题的最终答案分不出两种解释。','1':'比较新 · 新 · 遮和新 · 新 · 旧。前三轮相同。第四轮遮住时仍答 blue，给旧后改答 silver。'})[j];
}
const counts=@@COUNTS@@;
$('sample').onchange=paint;$('reset').onclick=()=>{$('sample').value='28';path='NMM';paint()};$('interactive').hidden=false;paint();
</script></body></html>"""
for key,val in dict(PATH=pathfig,EXIT=exfig,MATRIX=matrix,CASES=json.dumps(cases),COUNTS=json.dumps(paths)).items():
    doc=doc.replace('@@'+key+'@@',val)
assert '@@' not in doc
(out/'index.html').write_text(doc)
