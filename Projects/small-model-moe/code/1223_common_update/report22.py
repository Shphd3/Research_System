from stat22 import R,E
from html import escape
import markdown, json, csv, re, os
def read(name):return list(csv.DictReader(open(E/(name+'.csv'))))
styles="""*{box-sizing:border-box}body{margin:0;color:#193047;background:#f5f7f8;font:17px/1.84 system-ui,"Noto Sans CJK SC",sans-serif}main{max-width:1080px;margin:auto;padding:30px 60px 64px;background:white;border-top:5px solid #087d75}nav,.jump{display:flex;gap:20px;justify-content:space-between;flex-wrap:wrap;align-items:center;color:#416077;font-size:.88em}h1,h2,h3{line-height:1.38;text-wrap:balance}h1{font-size:2em;margin:.9em 0}h2{font-size:1.42em;margin-top:2.1em;border-top:1px solid #c6d7df;padding-top:1em}h3{font-size:1.25em;margin-top:2em;color:#074966}p,li{max-width:52em;margin:.85em 0}strong{color:#0b3f5d}a{color:#085e94;text-underline-offset:.2em;overflow-wrap:anywhere}ul,ol{padding-left:1.5em}svg{display:block;width:100%;height:auto}figure{margin:1.1em 0;overflow:auto;border:1px solid #cadbe2;border-radius:6px}figure svg{min-width:710px}details{border-block:1px solid #b3cdd5;padding:.85em 0;margin:1.5em 0}summary{cursor:pointer;color:#075e5f;font-weight:700}select{font:inherit;padding:.2em .4em;margin:.3em .4em;border:1px solid #9bbbc5;border-radius:4px;color:#0a4057;background:white}.scroll{overflow:auto}table{border-collapse:collapse;text-align:right;white-space:nowrap;width:100%;font:15px/1.6 system-ui;font-variant-numeric:tabular-nums}th,td{padding:.48em .75em;border-bottom:1px solid #dae4e8}th{background:#eff5f6;color:#35596e}td:first-child,th:first-child{font-weight:700;text-align:left;position:sticky;left:0;background:#f3f7f8}aside{background:#eff7f5;border-left:4px solid #087d75;padding:14px 22px;margin:12px 0}aside p{margin:.3em 0}.small{color:#526779;font-size:14px}footer{margin-top:40px}mark{background:#e7f3f3}button{cursor:pointer}html{scroll-behavior:smooth}@media(max-width:690px){main{padding:20px 17px}body{font-size:16px}h1{font-size:1.6em}nav{gap:5px}figure{margin-inline:-5px}aside{padding:10px 13px}}@media print{body,main{background:white;padding:0;font-size:11pt}figure{break-inside:avoid}figure svg{min-width:0}nav,.jump,details{display:none}h2,h3{break-after:avoid}}"""
select='''<details id="view"><summary>查看七份权重的逐层数字和不同读取来源</summary>
<p class="small">在同一数据列内比较实写层。Base 跳过的层没有新写入。早期四份 Full 的网页测量仅取前 128 篇。空白表示没有测量或无此操作。</p>
<label>权重 <select id="model">'''+''.join(f'<option value="{i}">'+('Base' if i==61036 else 'Full')+f' · {i:,}</option>' for i in [6000,3000,61036,1000,500,250,100])+'''</select></label>
<label>比较 <select id="metric"><option value="std">题干均值读出</option><option value="last">末词读出</option><option value="word">词元身份读出</option><option value="center">同科和跨科重合</option><option value="w">来源权重</option><option value="cost">只换一层的增损</option><option value="dir">主方向和恢复率</option></select></label>
<p id="hint" class="small"></p><div class="scroll"><table id="table"></table></div></details>'''
script="""
const data=INVDATA,readers=COSTS,effects=EFFECTS;
const metric=document.getElementById("metric"),model=document.getElementById("model");
function draw(){
 const m=metric.value,s=model.value;
 let rr=data.filter(r=>r.step==s),cols=[],headers=[],msg='准确率（%）。学科、分支、考点在给定上一级后二选一。X 为层后状态。',mult=100,dec=2;
 const add=(a,b)=>{cols.push(a);headers.push(b)};
 if(m==="std"||m==="last"){
 for(const j of [1,2,3])for(const a of 'KVFX')add(a+'_'+m+j,['','学科','分支','考点'][j]+' '+a)
 if(m=='std')add("no0_std3","考点 F 去 V0")}
 if(m==="word"){
 msg='按篇平均正确率（%）。N 为去掉融合中 V0 后重算的 F。';
 for(const t of ['token','prev'])for(const k of 'KVFXN')add(k+'_'+t,(t=='prev'?'前词 ':'当前 ')+k)}
 if(m==="center"){
 msg="MMLU 同小科、同大类跨小科、跨大类的前八维重合率（%）。K、V、F 逐头平均，X 用整体空间。";
 for(const k of 'KVFX')for(const j of ['same','inband','other'])add(k+'_center_'+j,k+' '+({same:'同科',inband:'同类',other:'跨类'})[j])}
 if(m==="w"){msg='每种融合来源在题干上的平均份额（%）。L0 只有 V0。';for(let j=0;j<10;j++)if(rr.some(r=>r.layer==j))add('w'+j,'V'+j)}
 if(m==="cost"){
 msg='单层回退相对原生的 ΔNLL。单位 nat/目标，越小越好。Base 两批与 Full 的网页不同。原生指正常读取的版本。';mult=1;dec=5;
 const rows={};for(const r of readers.filter(v=>v.step==s)){
 let id=r.reader+'/'+r.source+'/'+r.sample;if(!rows[id])rows[id]={layer:'L'+r.reader+' ← L'+r.source,base:'L'+r.baseline,n:r.n};rows[id][r.change]=r.mean}
 rr=Object.values(rows);add('base','原生');add('n','篇数');for(const k of ['K','F','KF'])add(k,k)}
 if(m==='dir'){msg="各段以第一版 K 为起点，B 补回八维，C 补其余方向，D 全换第二版。前四列相对本层原生 K 的增损，单位 nat/目标。只在 A−D 可靠为正时给比例。";mult=1;dec=5;
 rr=[1,4,7].map(a=>{const row={layer:'L'+(a+2)+' 读 L'+a+' / L'+(a+1)};for(const v of effects.filter(v=>v.step==s&&v.stage==a))row[v.action]=v.mean;return row}).filter(z=>z.B);for(const k of ['A','B','C','D','A-D','B_fraction','C_fraction'])add(k,k.replace('_fraction',' 恢复率'))}
 document.getElementById('hint').textContent=msg;
 const fmt=(x,k)=>!x?'—':k==='base'||k==='n'?x:k.endsWith('fraction')?(100*Number(x)).toFixed(2)+'%':(mult*Number(x)).toFixed(dec);
 document.getElementById('table').innerHTML='<thead><tr><th>'+(m=='cost'||m=='dir'?'读者与来源':'层')+'</th>'+headers.map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+rr.map(r=>'<tr><td>'+(m=='cost'||m=='dir'?'':'L')+r.layer+'</td>'+cols.map(k=>'<td>'+fmt(r[k],k)+'</td>').join('')+'</tr>').join('')+'</tbody>';
 if(!rr.length)document.getElementById('hint').textContent='这项补测只在 Full 第 3,000 和 6,000 步执行。'
}
metric.onchange=model.onchange=draw;draw();
"""
for extra in [True,False]:
    filename='深度研究.md' if extra else '组会简稿.md'
    raw=(R/filename).read_text()
    body=markdown.markdown(raw,extensions=['tables','fenced_code'])
    body=body.replace('href="组会简稿.md"','href="original.html"').replace('href="深度研究.md"','href="index.html"')
    body=re.sub(r'<p><img [^>]*?src="(.*?\.svg)"[^>]*></p>',lambda m:'<figure tabindex="0">'+(R/m[1]).read_text()+'</figure>',body)
    if extra:body=body.replace('<p><strong>30 秒组会稿','<aside><p><strong>30 秒组会稿',1).replace('<h2>一、','</aside>'+select+'<h2>一、',1)
    sections=[]
    def idsec(m):
        i=len(sections)+1;sections.append(f'<a href="#s{i}">{m[1]}</a>')
        return f'<h2 id="s{i}">{m[1]}</h2>'
    body=re.sub(r'<h2>(.*?)</h2>',idsec,body)
    other='<a href="original.html">原 E22 组会简稿</a>' if extra else '<a href="index.html">跨阶段补充研究</a>'
    title=raw.splitlines()[0][2:]
    js=script.replace('INVDATA',json.dumps(read('inventory'))).replace('COSTS',json.dumps(read('read_costs'))).replace('EFFECTS',json.dumps(read('depth_effects'))) if extra else ''
    text=f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{styles}</style></head><body><main id="top"><nav><b>V7　/　E22　·　冻结模型机制研究</b>{other}</nav><div class="jump">{''.join(sections)}</div>{body}<footer class="small">图与本页数据已内嵌。外部记录链接需在项目目录中打开。　<a href="#top">返回开头</a></footer></main><script>{js}</script></body></html>'''
    assert text.count('<svg ')==3
    (R/('index.html' if extra else 'original.html')).write_text(text)
