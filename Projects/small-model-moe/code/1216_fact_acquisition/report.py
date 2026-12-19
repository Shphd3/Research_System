"""Rebuild figures and the offline reading view from audited rows."""
import os,csv,shutil,json,collections,html
from pathlib import Path
root=Path(os.environ['O10']);root.mkdir(exist_ok=True,parents=True)
a=Path(os.environ['A10'])
def rows(k):
    shutil.copyfile(a/(k+'.csv'),root/(k+'.csv'))
    return list(csv.DictReader(open(root/(k+'.csv'))))
scores=rows('breakdown');cue=rows('positions');matches=rows('matched')
old=scores[0];b=[r for r in cue if r['form']=='B']
raw=list(csv.DictReader(open(a/'strings.csv')))
movies=[x for x in map(json.loads,open(os.environ['V']+'/facts.jsonl')) if int(x['seed'])<1216200]
byid={(r['fact'],r['form']):r for r in raw}
blue='#145597';teal='#00756c';orange='#ac411f';ink='#142e45';grey='#536979';pale='#dbe6eb'
svg=[]
def text(x,y,s,color=ink,sz=18,anc='start',bold=False):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{sz}" font-weight="{700 if bold else 400}" text-anchor="{anc}">{html.escape(str(s))}</text>')
def start(title,h):
    svg.clear();svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="600" height="{h}" viewBox="0 0 600 {h}" role="img" aria-label="{title}"><title>{title}</title><rect width="100%" height="100%" fill="white"/><g font-family="Noto Sans CJK SC,Microsoft YaHei,PingFang SC,sans-serif">')
def finish(k):
    svg.append('</g></svg>');src='\n'.join(svg);(root/(k+'.svg')).write_text(src)
    return src
def line(x,y,u,v,c=pale,d=''):svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="1.5" {d}/>')
def bar(x,y,w,h,c):svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="1"/>')
def circle(x,y,r,c):svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
start('同一批旧题，原判分与放宽到答案出现的题数',230)
text(14,27,'旧题起点  ·  192 题',ink,19,bold=True)
x=lambda v:166+v*28
for n in range(0,15,2):
    line(x(n),48,x(n),163)
    text(x(n),185,n,grey,16,'middle')
for i,(label,k,c) in enumerate([('原规则答对','strict',blue),('任意处出现','bounded',teal)]):
    y=79+i*54;v=int(old[k])
    text(146,y+6,label,ink,18,'end')
    if v:bar(x(0),y-12,v*28,24,c)
    else:circle(x(0),y,5,c)
    text(x(v)-12 if v else x(v)+10,y+6,v,'white' if v else c,19,'end' if v else 'start',True)
line(x(12),40,x(12),164,orange,'stroke-dasharray="6 4"')
text(x(12),28,'资格线 12',orange,17,'middle',True)
text(362,216,'符合该口径的旧题数（道）',grey,17,'middle')
f1=finish('eligibility')
start('问法 B 中再次说完 directed by 时，已生成的词元数',282)
text(12,26,'问法 B  ·  24 部新片',ink,19,bold=True)
text(13,56,'电影数（部）',grey,16)
for n in range(0,11,2):
    y=214-14*n;line(53,y,581,y);text(40,y+5,n,grey,16,'end')
counts=collections.Counter(r['repeated_by'] for r in b)
for i,k in enumerate(['13','14','15','']):
    n=counts[k];xx=119+i*131;c=blue if k else orange
    bar(xx-33,214-14*n,66,14*n,c);text(xx,207-14*n,n,c,18,'middle',True);text(xx,237,k or '未说完',ink,17,'middle')
text(307,271,'再次说完 directed by 时已用的词元数（上限 16）',grey,17,'middle')
f2=finish('position')
start('每种分法下，12 对近邻电影共享了几个专家',246)
text(15,25,'分发表  ·  12 对近邻',ink,19,bold=True)
for i,(c,lab) in enumerate([(blue,'无交集'),(teal,'共用 1 位'),(orange,'共用 2 位')]):
    xx=219+122*i;bar(xx,11,14,14,c);text(xx+19,25,lab,ink,16)
for i,(k,label) in enumerate([('Ideal','定向分开'),('Rnd','固定随机'),('Same','定向同组')]):
    y=63+i*52;text(112,y+6,label,ink,18,'end')
    j=0
    for ov,c in zip([0,.25,.5],[blue,teal,orange]):
        n=sum(float(r[k])==ov for r in matches)
        if n:
            bar(132+j*36,y-16,n*36-2,32,c)
            text(131+(j+n/2)*36,y+6,n,'white',18,'middle',True);j+=n
    assert j==12
for n in range(0,13,2):text(132+36*n,207,n,grey,16,'middle')
text(348,236,'近邻电影对数（对）',grey,17,'middle')
f3=finish('routes')
example=[]
for m in movies:
    a1=byid[m['fact'],'A'];a2=byid[m['fact'],'B'];t1,t2=[x for x in cue if x['form']=='B' and x['fact']==m['fact']][0]['repeated_by'],m['year']
    example.append([m['title']+' · '+t2,m['answer'],a1['prompt'],a1['generated'],a2['prompt'],a2['generated'],t1])
data=json.dumps(example,ensure_ascii=False).replace('<',r'\u003c')
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>电影导演知识习得 · E10 起点实测</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#172f43;font:17px/1.65 "Noto Sans CJK SC",system-ui,sans-serif}main{max-width:830px;background:white;padding:34px 5%;margin:auto}header{color:#096d68;font-size:14px;letter-spacing:.08em}h1,h2{line-height:1.35;letter-spacing:-.025em;text-wrap:balance}h1{font-size:clamp(25px,4vw,34px);margin:12px 0}h2{font-size:23px;margin:30px 0 12px}p{margin:10px 0}b,strong{color:#105884}blockquote b{color:#125ba3}
section{border-top:1px solid #dbe6eb;margin-top:25px}svg{height:auto;width:100%;max-width:620px;margin:15px auto;display:block}figure{margin:16px 0}figcaption,small,footer{color:#526573;font-size:15px}blockquote{margin:12px 0;padding:14px 18px;background:#f4f8fa;border-left:4px solid #168179;overflow-wrap:anywhere}code{white-space:pre-wrap;font-family:ui-monospace,monospace;font-size:.95em}select,button{max-width:100%;color:#153f59;border:1px solid #b7cbd2;border-radius:5px;background:white;padding:7px 10px;font:inherit}select{width:100%;display:block;margin:6px 0}button{cursor:pointer}mark{background:#ffe6b6;padding:0 .15em}footer{border-top:1px solid #ccd9de;margin-top:24px;padding-top:14px}
@media(max-width:600px){main{padding:23px 12px}body{font-size:16px}h2{font-size:20px}figcaption,small{font-size:14px}svg text{font-size:19px}figure{margin-inline:-5px}select{font-size:15px}}@media print{section,figure,blockquote{break-inside:avoid}main{padding:0}}
</style><main>
<header>E10　/　Qwen3-0.6B-Base　/　开发起点　/　未调参</header>
<h1>模型原来会答的旧题，有几道能用来测遗忘？</h1>
<p><strong>按原规则为 0 道，至少需要 12 道。</strong> 所以本轮停在开发起点。无法判断分发收益、数据效率或遗忘。两种实现生成的 264 条回答逐字一致。</p>
<figure>__F1__</figure>
<p>蓝点按事先约定计分。绿条只查前 16 个词元里是否出现登记答案。两者分母相同。绿条中的 11 道包括 6 道作者题和 5 道类型题。导演和编剧各 48 道，均未见登记答案。</p>
<blockquote>Who is the author of Great Expectations?<br><code>Answer: **<mark>Charles Dickens</mark>** is the author of the novel *Great Expectations*. It</code></blockquote>
<p>姓名在回复里。模型先加了星号，又继续写了一句。原要求是直接给出完整答案，紧跟截止符。这例会失分。把完整答案出现过的全算上，仍然不够 12 道。</p>
<section><h2>拿走原文后，第一处路由在预测什么？</h2>
<p>同一部电影，用两种问法。下方只展示起点生成。<b>蓝色词尾</b>是查表分配专家的位置。橙色是模型接下来生成的第一个词元。</p>
<div id="control" hidden><label>选择一部开发电影<select id="film"></select></label><button id="reset">重置到 Career</button></div>
<div aria-live="polite"><p>登记导演　<strong id="gold">Joseph Anthony</strong></p>
<blockquote id="first">The 1959 film Career was <b>directed by</b><mark> John</mark> Huston and stars John Wayne, Robert Mitchum, and Cary Grant.</blockquote>
<blockquote id="second">Who directed the 1959 film Career?<br><b>Answer:</b><mark> The</mark> 1959 film "Career" was directed by **John Ford</blockquote>
<p id="detail">问法 B 到第 13 个词元才说完 directed by。还剩 3 个词元。</p></div>
<figure>__F2__</figure>
<p>24 部电影的 B 问都从 The 开始。22 部在第 13 至 15 个词元说完 directed by。另两部在上限内还没说完。A 问中有 15 部从 John 开始。两问都没有给出对应的完整姓名。</p>
<p>这提示一种风险。若训练只让模型学会省去开头，分数也可能变化。读出知识和遵循格式需要分开检查。这里仍未知更新能否改变这一行为。</p></section>
<section><h2>分发表实现了预定隔离吗？</h2><figure>__F3__</figure>
<p>每部片获配四位专家中的两位。两种极端安排都按表实现了。随机分配时，5 对恰好也完全错开。每组 12 部片中，每位专家被安排 6 次。图中是分配表，未测训练效果。</p>
<p>例如 Career 分到 1、2，Shock 分到 3、4。两片在读完 directed by 时输入很相似。分开可以避免它们在这次写入直接共用同一专家，也可能切断有益迁移。没有训练对照就分不清哪一种占优。</p></section>
<section><h2>接下来先校准提问</h2><p>AI 建议保留确认集。另立只读开发方案，先选两种能让回答直接从姓名开始的提示。同题再看正确全名相对易混姓名获得多少概率。重新核定旧题后，再决定是否启动训练。</p></section>
<footer>依据 E10 v0.1 第 5、6、10、13 节。2026 年 12 月 16 日，作业 pt-5nupvjs0。起点 192 道旧题和 24 部电影的 72 条输出。原生成记录见 smoke/r02/entry。独立复算见 audit/r02 下的 breakdown.csv、positions.csv、matched.csv。两组开发样本只作资格核验，未评确认组。</footer>
</main>
<script>
const movies=__DATA__;
const el=id=>document.getElementById(id),pick=el('film');
movies.forEach((m,i)=>pick.add(new Option(m[0],String(i))));
function draw(out,prompt,reply,tail){
 const box=el(out),span=document.createElement('b'),mark=document.createElement('mark');
 box.replaceChildren();const l=prompt.slice(0,-tail.length).split('\\n');
 l.forEach((s,i)=>{if(i)box.append(document.createElement('br'));box.append(s)});
 span.textContent=tail;
 const first=reply.match(/^\\s*\\S+/)[0];mark.textContent=first;
 box.append(span,mark,reply.slice(first.length))
}
function update(){const m=movies[Number(pick.value)];el('gold').textContent=m[1];draw('first',m[2],m[3],'directed by');draw('second',m[4],m[5],'Answer:');el('detail').textContent=m[6]?'问法 B 到第 '+m[6]+' 个词元才说完 directed by。还剩 '+(16-Number(m[6]))+' 个词元。':'问法 B 在 16 个词元内还没说完 directed by。'}
pick.addEventListener('change',update);el('reset').onclick=()=>{pick.value='0';update()};el('control').hidden=false;update()
</script></html>'''
(root/'index.html').write_text(page.replace('__F1__',f1).replace('__F2__',f2).replace('__F3__',f3).replace('__DATA__',data))

# Engineering signals are segregated from real eligibility results.
steps=json.loads((a.parents[1]/'smoke/r02/G/events.json').read_text())
with (root/'gradients.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['step','targets','task_l2','balance_weighted_l2','pair_weighted_l2'])
    for s in steps:w.writerow([s[k] for k in ('step','tokens','taskgrad','balgrad','pairgrad')])
start('工程样例 G，四次更新中各项对路由矩阵的梯度范数',280)
text(12,25,'工程样例  ·  路由梯度',ink,19,bold=True)
for xx,lab,c in [(246,'下词',blue),(345,'负载',orange),(448,'配对',teal)]:
    bar(xx,11,14,14,c);text(xx+20,25,lab,ink,17)
text(12,55,'加权后 L2 范数（× 0.001）',grey,16)
for n in range(0,36,8):
    y=211-4.2*n;line(49,y,582,y);text(39,y+5,n,grey,16,'end')
for i,r in enumerate(steps):
    x=120+130*i
    for off,k,c in [(-27,'taskgrad',blue),(0,'balgrad',orange),(27,'pairgrad',teal)]:
        h=r[k]*4200
        if h:bar(x+off-11,211-h,22,h,c)
        else:circle(x+off,211,4,c)
    text(x,237,i+1,ink,17,'middle')
text(316,267,'更新步（每步 1,024 个有效目标）',grey,17,'middle')
f4=finish('gradients')
file=root/'index.html'
file.write_text(file.read_text().replace('<section><h2>接下来先校准提问','<section><h2>自主分发收到学习信号了吗？</h2><figure>'+f4+'</figure><p>这里只看两句旧例构造的工程样例。第 1 步，各专家都输出零修正，下词损失对路由的梯度为零。配对反馈的加权梯度范数为 0.00250，负载项为 0.03244。梯度方向也会影响实际更新。四步只验证信号能传到路由器。</p></section><section><h2>接下来先校准提问'))
