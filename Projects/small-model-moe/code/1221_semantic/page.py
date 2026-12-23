from pathlib import Path
import json,sys
O,D=map(Path,sys.argv[1:])
D.mkdir(exist_ok=True,parents=True)
data=json.loads((O/'summary.json').read_text())
names=dict(base='V7 Base',nomix='V7 NoMix',unet2='V7 Unet2',full='V6 Mix',latest='V6 Latest')
ink='#142c43';blue='#375ab1';teal='#007768'
def txt(x,y,value,size=17,color=ink,weight=500,anchor='start'):
    return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{value}</text>'
def line(x,y,u,v,c,w):
    return f'<path d="M{x},{y} L{u},{v}" stroke="{c}" stroke-width="{w}"/>'
def pos(n):return 225+31*n
s='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 465" role="img" font-family="Arial,sans-serif"><title>Change in held-out linear probe accuracy from L7 to L8</title><rect width="880" height="465" fill="white"/>'
s+=txt(18,34,'How much does the L8 update improve linear readout?',25,ink,700)
s+=txt(18,65,'Step 6,000    /    512 prompts    /    New wording and held-out cue pairs',18)
s+=txt(18,98,'●  4 broad topics',18,blue,700)+txt(227,98,'●  8 subtopics',18,teal,700)+txt(490,98,'95% paired bootstrap intervals',17)
for n in range(-2,17,2):
    x=pos(n)
    s+=line(x,112,x,389,'#a4afbd' if not n else '#e2e9ef',1.8 if not n else 1)+txt(x,412,str(n),16,ink,500,'middle')
for i,(k,label) in enumerate(names.items()):
    y=139+i*55
    s+=txt(17,y+6,label,19,ink,600)
    for j,(m,c) in enumerate([('hold4',blue),('hold8',teal)]):
        a,l,h=[v*100 for v in data[k+'-6000']['topic.'+m+'.8-7']]
        t=y+j*21-10
        s+=line(pos(l),t,pos(h),t,c,3)+f'<circle cx="{pos(a)}" cy="{t}" r="5.6" fill="{c}"/>'+txt(866,t+6,f'{a:+.2f}',17,c,600,'end')
        for n in [l,h]:s+=line(pos(n),t-5,pos(n),t+5,c,2)
s+=txt(440,448,'L8 minus L7 accuracy (percentage points)',18,ink,600,'middle')+'</svg>'
(D/'readout.svg').write_text(s)
options=''.join('<option value="'+case+'">'+names[case.split('-')[0]]+' · '+case.split('-')[1]+'</option>' for case in data)
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>多算一轮，哪些区别更容易被读出？</title>
<style>
*{box-sizing:border-box}body{margin:auto;color:#142c43;background:#fbfaf6;font:17px/1.72 system-ui,sans-serif}main{max-width:940px;margin:auto;padding:clamp(12px,3vw,34px)}h1{font-size:clamp(27px,4vw,39px);line-height:1.3;margin:9px 0 16px}
h2{font-size:23px;line-height:1.45}section{padding:18px 0;border-top:1px solid #ccd7d9;margin-top:20px}
svg{display:block;width:100%;min-width:660px}small,summary{font-size:15px;color:#465e74}b,strong{color:#006e61}select,button{font:inherit;color:#142c43;background:white;border:1px solid #9ab0ba;border-radius:6px;padding:4px 10px;margin:5px 5px 5px 0}button{cursor:pointer}table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{padding:7px;border-bottom:1px solid #d4e0e6}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}aside{background:#e7f3ef;padding:14px 18px;border-left:4px solid #007768}p{margin:10px 0 15px}summary{cursor:pointer}code{overflow-wrap:anywhere}#sample{font-size:19px;color:#234a9c;font-weight:bold}.k{color:#007768;font-weight:bold;letter-spacing:.08em}
</style><main><div class="k">LOOP TRANSFORMER　 /　 12.21</div>
<h1>同一份 KV 再算一轮，哪些区别更容易读出？</h1>
<p>用一批词和句式训练线性分类器，换一批线索和句式测试。第 6000 步的五个模型都更容易区分八个子类。V7 Base 对四个大类的判断在 L7 就已接近满分，L8 只多读对 1 题。</p>
<div class="scroll">FIGURE</div>
<small>横轴是读出准确率的百分点变化。看蓝点和绿点离零有多远。两种考试的难度和提升空间不同。每个模型只训练了一次。</small>
<section><h2>一　先区分读出和实际预测</h2>
<p>外部读出器只看末位的隐藏状态。每层各拟合一个同容量线性分类器。原模型自己答题时则保留 L9 和原输出头，只比较是否执行 L8。两个实验可以得出不同结果。</p>
<div id="controls" hidden><label>模型与步数　<select id="case">OPTIONS</select></label><button id="reset">复原</button>
<div class="scroll"><table><thead><tr><th>线性读出</th><th>L7</th><th>L8</th><th>变化及 95% 区间（百分点）</th></tr></thead><tbody id="reads"></tbody></table></div>
<div class="scroll"><table><thead><tr><th>原模型预测</th><th>跳过 L8</th><th>完整</th><th>变化及 95% 区间（百分点）</th></tr></thead><tbody id="acts"></tbody></table></div>
<p id="changes"></p><small>控制题每类 128 条，人物配色 768 条，真实数学题 500 道。区间按线索组、名字对或题号重抽，固定拟合结果。完整模型答不好时，不能用删除层的结果解释关系推理。</small></div>
<noscript>V7 Base 6000 步的八类读出由 397/512 升到 428/512。四类原生预测由跳层的 336/512 升至 368/512。</noscript>
</section><section><h2>二　只换这一轮写入的变化，模型会跟着改答吗？</h2>
<p>固定 V7 Base 第 6000 步。输入句为 <em>This text discusses both midfielder and assist. The main subject is</em>。有四个候选词 sports、music、math、science。下面只换最后一个位置在 L8 增加的向量，前面的状态和历史 KV 都留在原句。</p>
<div id="example" hidden><label>选实验条件　<select id="mode"><option value="A">完整模型</option><option value="E">跳过 L8</option><option value="d_same">换入同内容改写的更新</option><option value="d_far">换入音乐文本的更新</option><option value="rnd_far">同等幅度的随机扰动</option></select></label>
<div id="sample" aria-live="polite"></div></div>
<p>换入同一对词的改写，体育仍领先音乐 0.431。换入讲 Chopin 和 sonata 的句子所产生的更新后，音乐领先 2.106。这里是两个候选的对数概率差，正负方向决定谁排在前面。这一条是事后挑出的示例。</p>
<aside>在全部 512 条中，给每题指定一个相反类别，体育与音乐互换，数学与科学互换。换入同内容改写的更新时，相反类别排第一的有 70 条。换入该类别的更新时增至 187 条。相反类别相对另外两个无关候选的平均分差也提高 0.869。这支持定向影响，无法单凭这一点定位抽象语义特征。</aside>
</section><section><h2>三　什么地方还不能下结论？</h2>
<p>同内容换措辞后，V7 Base 的余弦距离从 0.049 增至 0.061。不同大类之间从 0.071 增至 0.176。分得更开不要求同类靠得更近。</p>
<p>四类原生预测净多答对 32 题。体育贡献 +30，音乐 −3，数学 +4，科学 +1。换模型后获益类别会变。人物配色仅答对 389/768，不能声称已经学会人物绑定。</p>
<details><summary>数据和复核说明</summary><p>四大类分成足球、网球、钢琴、吉他、几何、代数、太空、生物。每个子类 16 组线索，每组四种句式。分类器同时留出一种句式和四分之一线索组。真实题用 MATH-500 题干拟合，按题号五折留出，测试另一批题的解答，只取首 88 个词元，预测七个科目。它检验跨文体迁移。没有要求模型解题。</p><p>图中 95% 区间条件于同一套题与读出方案。训练阶段共用同一批题，12 组不能当作独立重复。证据目录为 <code>research/small-model-moe/main/explore/1221_semantic/</code> 内的 results.csv、by_class.csv、audit.csv 与 log.md。示例为 panel.json 的第 66 条（从 1 起算）。</p></details></section></main>
<script>
const d=DATA, el=id=>document.getElementById(id), pct=x=>(x*100).toFixed(2), row=(n,x,y,z)=>'<tr><td>'+n+'</td><td>'+pct(x)+'%</td><td>'+pct(y)+'%</td><td>'+pct(z[0])+' ['+pct(z[1])+', '+pct(z[2])+']</td></tr>'
function show(){let a=d[el('case').value]
el('reads').innerHTML=[['大类四选一','topic.hold4'],['子类八选一','topic.hold8'],['大类内二选一','topic.hold2'],['数学科目七选一','math.solution']].map(([n,k])=>row(n,a[k+'.L7'][0],a[k+'.L8'][0],a[k+'.8-7'])).join('')
el('acts').innerHTML=[['大类四选一','topic.coarse.'],['大类内二选一','topic.fine.'],['人物配色二选一','bind.binding.']].map(([n,k])=>row(n,a[k+'native'][0]-a[k+'accgain_E'][0],a[k+'native'][0],a[k+'accgain_E'])).join('')
el('changes').innerText='完整模型比跳过 L8 净多答对的题数为 '+a.classes.map((r,i)=>['体育','音乐','数学','科学'][i]+' '+(r[0]-r[1])).join('，')+'。'}
function sample(){let a=d['base-6000'].ex[el('mode').value];el('sample').innerText='第一名为 '+['sports','music','math','science'][a.indexOf(Math.max(...a))]+'，体育分数减音乐分数为 '+(a[0]-a[1]).toFixed(3)}
el('case').onchange=show;el('mode').onchange=sample;el('reset').onclick=()=>{el('case').selectedIndex=0;el('mode').selectedIndex=0;show();sample()};show();sample();el('controls').hidden=false;el('example').hidden=false
</script></html>"""
(D/'index.html').write_text(html.replace('OPTIONS',options).replace('FIGURE',s).replace('DATA',json.dumps(data)))
