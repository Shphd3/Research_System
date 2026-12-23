"""Offline reading and presentation page. Uses the same Markdown and measured SVG as the two reports."""
from teach21 import *
import re,markdown
from bs4 import BeautifulSoup
def render(txt):
    # Inline every chart. All navigation is either on this page or a local audit link.
    s=markdown.markdown(txt,extensions=['tables','sane_lists','fenced_code'])
    dom=BeautifulSoup(s,'html.parser')
    svg=[]
    for im in list(dom.find_all('img')):
        src=im['src']; assert re.fullmatch(r'[AB]\d+_\w+\.png',src),src
        path=R/(src[:-4]+'.svg')
        markup=path.read_text()
        v=f'__MEASURED_{len(svg)}__'
        svg.append((v,markup))
        node=dom.new_tag('figure')
        rail=dom.new_tag('div',attrs={'class':'scrollfig','tabindex':'0','aria-label':im.get('alt','测量图')})
        rail.string=v;node.append(rail)
        extra=dom.new_tag('small',attrs={'class':'mobtip'});extra.string='左右滑动查看完整图表';node.append(extra)
        im.parent.replace_with(node)
    for h in list(dom.find_all('h1')):h.name='h2';h['class']='pageTitle'
    for h in list(dom.find_all('h2')):
        if h.get('class'):continue
        h.name='h3'
    for h in list(dom.find_all('h3')):
        if not re.match('^[一二三四五六七八]、',h.get_text()):h.name='h4'
    for t in dom.find_all('table'):
        t.wrap(dom.new_tag('div',attrs={'class':'tableWrap','tabindex':'0'}))
    for p in dom.find_all('p'):
        ks=p.find_all('a')
        if ks and len(ks)>1 and len(p.get_text())<105:p['class']='refs'
    for a in dom.find_all('a'):
        idx={AN:'#ours',BN:'#bags',CN:'#talk','index.html':'#ours','index.html#methods':'#methods','index.html#sample':'#sample'}
        if a['href'] in idx:a['href']=idx[a['href']]
        else:a['target']='_blank';a['rel']='noopener'
    ans=str(dom)
    for v,markup in svg:ans=ans.replace(v,markup)
    return ans
def methodbody():
    notes=f"""### 什么时候观察到区分能力

可切换六组冻结权重。每格给出正确数和两种措辞各自的 95% 区间下限。每题调换两种候选顺序，先平均正确项的对数概率优势，再判是否选对。深色圆点要求两个下限都大于 50%。命中数分母 512，独立重抽单位是 256 个题族。末列是另一批 256 道数学、物理真题的学科判断。

**如何理解这个时间。** 每步 130,944 个有效训练目标。所有时间点来自各自的一次训练。表内数字没有把两个训练时点当作独立种子。第一个可见时点既受检查点间隔影响，也受问法和抽样题目影响。没有在多个时点里挑最好的一个。

{timefig()}

### 三个词各自能说明什么

- **可读。** 外接分类器能否从整道题平均的 K、原始 V 或融合值 F 猜对名称。它见过别的题和标签。
- **使用。** 固定参数，把一个方向在注意力分数中的贡献削弱，让后续真实网络完成回答。只动最后一行时结论也只覆盖这一行。
- **复用。** 固定接收层的 Q 和可见位置，改用同一模型真实写出的较早 K 和 F。我们保留所有循环与内部计算，没有实际删除写入、计时或测试少写后的重训效果。

### 读图与复核

学科是数学、物理。下一问在给定学科内区分代数或微积分、经典力学或电磁学。最后在同一分支内区分相邻两个考点。每一级都从题干独立开始。有五维映射也有弹簧振动等不同题目。题目得分由英文完整名称的续写概率决定，标签长度和表达偏好会影响结果。

**统计口径。** 主卷按八类各抽 32 个题族，配对重抽 5,000 次。网页按整篇配对。默认区间为 95%，主检验另保留三个假设校正后的 98.33% 区间。同批题的改写、选择顺序和注意力头不增加样本量。MMLU 重合度图标示的是分组范围。

### 保留的失败与限制

第一次变换补齐词元时，专家批量运算的舍入差触发了几乎并列的专家换位。这次运行未进入统计。固定每个专家的矩阵乘法分块后，按相同实现检查原算、原样替换和修改未来位置。还用最初的算子复算主行为与换读决定。{link('数值差异记录',G/'numerics.csv')}

各图和题目都已内嵌，可离线打开。数据与源文件链接指向研究工作区。若转发单个网页，收件人可以使用全部交互，只有工作区内的复算链接需要原目录。

{link('测前问题',H/'anchor_cn.md')} · {link('正式协议',E/'protocol.md')} · {link('原始数据索引',E/'detailed.md')} · {link('研究日志',G/'log.md')} · {data('p0_semantics','能力时间表')} · {data('each','全部题分数')} · {data('test_stems','英文题干')}"""
    s=render(notes)
    return s.replace('<p><strong>如何理解这个时间。',"""<div class="picker"><label>选择架构<select id="selectModel">
<option value="base">V7-Base</option><option value="full">V7-Full</option><option value="l5">V7-L5</option><option value="l8">V7-L8</option><option value="nomix">V7-NoMix</option><option value="unet2">V7-U-Net2</option></select></label><label>读数方式<select id="metric"><option value="sym">平均顺序后答对</option><option value="both">两个顺序都答对</option><option value="rank">两道题相对排序</option><option value="shuffle">打乱题干后相对排序</option><option value="nocue">不列名称，单独答题</option><option value="code">选择字母 A 或 B</option></select></label></div>
<div class="tableWrap"><table class="time"><thead><tr><th>步数</th><th>目标量</th><th>学科</th><th>分支</th><th>考点</th><th>外部学科</th></tr></thead><tbody id="tablep0">__BASE__</tbody></table></div>
<p id="metricNote" class="aside"></p><p><strong>如何理解这个时间。""")
def samplebody(items):
    ids=sorted(items)
    choices=''.join(f'<option value="{i}">第 {i} 题 · {items[i]["y"][2][0]}</option>' for i in ids)
    st=''.join(f'<option value="{i}">Full · {i:,} 步</option>' for i in tim())
    return f"""
    <h2 class="pageTitle">一次换读，哪一步让答案变了？</h2>
    <p>任选主卷的一道留出题。只改变 L6 从哪里读取 K 和融合值 F。分数来自实际前向。每行比较正确名称与另一名称的对数概率，单位 nat。正数选对，负数选错。</p>
    <div class="picker">
    <label>训练进度<select id="itemStep">{st}</select></label>
    <label>留出题族<select id="item">{choices}</select></label>
    <label>题干<select id="style"><option value="0">措辞甲</option><option value="1">措辞乙</option></select></label>
    <label>提示<select id="prompt"><option value="plain">列出两个名称</option><option value="fill">换成等长指令</option></select></label>
    </div>
    <div class="shortcuts"><button id="reset">第 8 题 · 改对</button><button id="neg">第 153 题 · 改错</button><button id="phys">第 328 题 · 物理</button><button id="nextitem">下一题 →</button></div>
    <div id="outcase" aria-live="polite"><p>开启脚本可以查看 256 个题族。下图为第 8 题两种措辞的实测结果。</p></div>
    {render('### 这一例怎么讲'+chr(10)*2+examplefig())}
    <p>第 8 题是第 3,000 步首个两种说法都由错转对的题族。256 个题族中有 6 个这样变化，另有 2 个两种说法都向坏的方向变化。第 153 题取自后者。第 328 题是物理例子。切换检查点之后，同一道题的变化可以不同。</p>
    <p>“题干之外”包括提示、选项以及预测完整名称时已经给出的答案前缀。提示位置本身已经看过前文。单改提示产生变化，仍不能证明只是复制词语。正常模型使用 L6 自己的记忆。两种旧来源之间的差不能直接当作它们相对正常模型的损伤。</p>
    {render('### 同一题和另一题的相对排序'+chr(10)*2+pairfig())}
    <p>图中是 Base 的分支题，与上方 Full 的换读实验分开。两个问题都回答代数，模型仍在第一题上表现出更强的代数倾向。这是我们同时看排序、正确率和改答的原因。</p>"""
STYLE="""
:root{--ink:#15283e;--light:#51657c;--blue:#294ca7;--sea:#006f68;--red:#a14125;--bor:#d5e1ea;--pale:#f2f6fb;--off:#f6f8fb;--paper:#fff;--number:ui-monospace,'SFMono-Regular','Liberation Mono',monospace}
*{box-sizing:border-box}html{scroll-padding-top:82px;color-scheme:light}body{margin:0;color:var(--ink);background:var(--off);font:17px/1.82 'Inter','PingFang SC','Noto Sans CJK SC','Microsoft YaHei',sans-serif;overflow-wrap:break-word}a{color:var(--blue);text-decoration-thickness:1px;text-underline-offset:4px}a:hover{color:var(--sea)}
header{border-top:5px solid #284da4;background:var(--paper);border-bottom:1px solid var(--bor)}
.head,nav,main,footer{max-width:1120px;margin:0 auto}.head{padding:23px 28px 19px}.brow{display:flex;align-items:center;justify-content:space-between;gap:1rem;color:var(--light);font:600 13px/1.6 var(--number);letter-spacing:.055em}.brow b{color:var(--blue);font-weight:680}
h1{font-size:clamp(25px,3vw,36px);margin:10px 0 3px;line-height:1.36;letter-spacing:-.03em}header p{margin:8px 0 0;color:var(--light);font-size:16px;line-height:1.65}
.bar{z-index:10;position:sticky;top:0;background:#fff;border-bottom:1px solid var(--bor)}nav{padding:0 24px;display:flex;align-items:center;gap:27px;overflow-x:auto;scrollbar-width:thin}
nav a{font-size:16px;white-space:nowrap;padding:12px 3px 10px;text-decoration:none;border-bottom:3px solid transparent;color:var(--light);font-weight:550}
nav a[aria-current="page"]{color:var(--blue);border-color:var(--blue);font-weight:720}
section{background:white;margin:19px 0 0;padding:28px 38px 27px;border:1px solid var(--bor);border-radius:14px}
section[hidden]{display:none}h2,h3,h4{line-height:1.38;letter-spacing:-.015em}h2{font-size:27px;margin:0 0 10px}h2+p{color:var(--light);font-size:15.5px;margin:0 0 17px}
h3{font-size:22px;margin:33px 0 12px;border-top:1px solid var(--bor);padding-top:25px}h3:first-child{border:none;margin:0;padding-top:0}
h4{margin:30px 0 10px;font-size:20px;color:#243f63}
p{margin:10px 0 14px}section>p,section>ul,section>ol{max-width:59em}
li{margin:5px 0}ol,ul{padding-left:1.45em}strong{font-weight:700;color:#102d4b}
figure{margin:15px -10px 10px;padding:0;border:1px solid var(--bor);border-radius:10px;overflow:hidden}
.scrollfig,.tableWrap{overflow:auto;scrollbar-width:thin}
svg{display:block;width:100%;min-width:935px;height:auto}
.mobtip{display:none}.refs{font-size:14px;line-height:1.9;color:var(--light);margin:4px 0 22px}.refs a{color:#3e5d87}
hr{border:0;border-top:1px solid var(--bor);margin:32px 0 12px}
.tableWrap{border:1px solid var(--bor);border-radius:10px;margin:16px 0}
table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums;line-height:1.52}
th,td{padding:11px 14px;white-space:nowrap;text-align:right}
th:first-child,td:first-child{text-align:left}th{color:#3d546b;background:#eef4fa;font-weight:650}
tbody tr:nth-child(even){background:#f7f9fc}td{border-top:1px solid #e2eaf2}td small{display:block;color:var(--light);font-size:12px}
.picker,.shortcuts{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:15px 0}
label{flex:1 0 auto;color:var(--light);font-size:13px}select,button{appearance:auto;font:inherit;font-weight:560;color:var(--ink);background:#fff;border:1px solid #b9ccdc;padding:8px 11px;border-radius:7px;cursor:pointer}
select{width:100%;display:block;max-width:100%;font-size:16px;min-height:42px;margin-top:4px}
button{font-size:14px}button:hover,select:hover{border-color:var(--blue);color:var(--blue)}
blockquote,.stem,.aside{padding:14px 20px;background:var(--pale);border-left:3px solid var(--blue);border-radius:0 9px 9px 0;margin:14px 0}
.stem{font-size:19px;line-height:1.6}.aside{font-size:15px;color:#314b69}
.answer{font-size:13px;display:block;font-weight:600}.yes{color:var(--sea)}.no{color:var(--red)}.on{font-weight:650;color:var(--blue)}.off{color:#4b637e}
.meas{font:600 16px var(--number)}.micro{font-size:14px;line-height:1.8;color:var(--light)}
details{margin:14px 0;border:1px solid var(--bor);padding:10px 18px;border-radius:10px}
summary{cursor:pointer;color:var(--blue);font-weight:600}footer{padding:18px 30px 32px;font-size:13px;color:var(--light)}
@media(max-width:1100px){section{border-radius:0;margin:9px 0;border-left:none;border-right:none}}
@media(max-width:980px){.mobtip{display:block;text-align:center;font-size:12px;background:var(--pale);padding:4px;color:var(--light)}.head{padding:18px 18px 16px}section{padding:22px}h2{font-size:24px}nav{padding:0 15px;gap:18px}}
@media(max-width:620px){h1{font-size:21px}.brow{font-size:11px}body{font-size:16px}header p{font-size:14px}section{padding:20px 17px}h3{font-size:20px;margin-top:24px;padding-top:19px}h4{font-size:18px}h2{font-size:22px}nav{gap:10px;padding:0 10px}nav a{font-size:13px;padding:12px 1px 10px}.long{display:none}td,th{padding:9px 11px;font-size:14px}figure{margin:12px -8px}.stem{font-size:17px}label{flex-basis:44%;min-width:0}.shortcuts{gap:6px}.shortcuts button{font-size:13px;padding:6px 9px}}
@media print{html,body{background:#fff;font-size:10.5pt}.bar,button,.picker,.mobtip,footer{display:none}section{margin:0;padding:0;box-shadow:none;border:none}figure,.tableWrap,blockquote{break-inside:avoid;margin:8px 0}h2,h3,h4{break-after:avoid}svg{min-width:0}.refs{font-size:10pt}a{color:inherit}td,th{font-size:9pt;padding:7px 5px}}
"""
JS=r"""
const $=x=>document.getElementById(x);
const names=['学科','分支','考点'];
const tabs=['ours','bags','sample','methods','talk'];
function page(top){
    let sub=location.hash.slice(1); if(!tabs.includes(sub))sub='ours';
    for(const id of tabs){
        $(id).hidden=(id!==sub);
        const a=document.querySelector('nav a[href="#'+id+'"]');
        if(id===sub)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
    }
    if(top)window.scrollTo(0,0);
}
function n(x){return x.toLocaleString('en-US')}
function val(x){return (x>0?'+':(x<0?'−':''))+Math.abs(x).toFixed(3)}
function cell(x,t){
    const which=x>0?0:x<0?1:-1;
    return '<td class="'+(x>0?'yes':'no')+'"><span class="meas">'+val(x)+'</span><span class="answer">'+(which<0?'并列':t[which])+'</span></td>'
}
function example(){
    const id=$('item').value, w=+$('style').value, k=$('itemStep').value,p=$('prompt').value;
    const q=deck[id], scores=q.d[k][p][w],topic=scores[2], truth=q.y[2];
    let html='<div class="stem" lang="en">'+q.texts[w].replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')+'</div>';
    html+='<p>人工分类为 <strong>'+q.y.map(t=>t[0]).join(' → ')+'</strong>。换读前后，题目、选项和评分规则相同。</p>';
    const hints={9:'Read the problem and identify the topic.',12:'Read the question carefully and identify its main topic area.',13:'Read the question carefully and identify its main academic subject area.'};
    const ask=p==='plain'?'Possible topics: '+truth[2]+' or '+truth[3]+'.':hints[truth[4]];
    html+='<p class="micro">考点提示实文（'+truth[4]+' 个词元，含换行）<br><span lang="en">'+ask+'<br>This problem is about …</span></p>';
    html+='<div class="tableWrap"><table><thead><tr><th>独立提问</th><th>读 L4</th><th>读 L5</th><th>L5 减 L4</th><th>原模型 L6</th></tr></thead><tbody>';
    scores.forEach((s,i)=>{
        html+='<tr><td>'+names[i]+'<small>'+q.y[i][0]+' / '+q.y[i][1]+'</small></td>'+cell(s[0],q.y[i])+cell(s[1],q.y[i])+'<td class="meas">'+val(s[1]-s[0])+'</td>'+cell(s[2],q.y[i])+'</tr>';
    });
    html+='</tbody></table></div>';
    let difference=topic[0]<0&&topic[1]>0?'由错转对':topic[0]>0&&topic[1]<0?'由对转错':topic[1]>0&&topic[0]>0?'两次都答对':'没有转为正确';
    html+='<div class="aside">考点判断'+difference+'。正确名称的分差由 '+val(topic[0])+' 变成 '+val(topic[1])+' nat。'+(topic[1]>topic[0]?'正确项得到更多支持。':'正确项的优势没有增加。')+'</div>';
    if(p==='plain'){
        html+='<h4>固定 L6，再把题干和其余位置分开换</h4><div class="tableWrap"><table><thead><tr><th>题干读取</th><th>其他位置读取</th><th>考点分差及回答</th></tr></thead><tbody>';
        [[4,4,0],[5,4,3],[4,5,4],[5,5,1]].forEach(t=>{
            html+='<tr><td>L'+t[0]+'</td><td>L'+t[1]+'</td>'+cell(topic[t[2]],truth)+'</tr>';
        });
        html+='</tbody></table></div><p class="micro">调换顺序也值得看。正确名称列前、列后时，读 L4 的分差各为 '+val(topic[5])+'、'+val(topic[6])+'，读 L5 为 '+val(topic[7])+'、'+val(topic[8])+'。主比较先对两种顺序取平均。</p>';
        html+='<h4>再固定题干和答案前缀，只改提问中的位置</h4><p>题干和已输入的答案前缀始终读 L5。提问中的两个名称是 <strong>'+truth[2]+'</strong> 和 <strong>'+truth[3]+'</strong>。下面比较只换名称、只换其余提示、两者都换。每次同时换 K 和 F。</p>';
        html+='<div class="tableWrap"><table><thead><tr><th>名称位置</th><th>其余提示</th><th>考点分差及回答</th><th>相对首行</th></tr></thead><tbody>';
        [[4,4,9],[5,4,10],[4,5,11],[5,5,1]].forEach(([name,rest,ix])=>{
            html+='<tr><td>L'+name+'</td><td>L'+rest+'</td>'+cell(topic[ix],truth)+'<td class="meas">'+val(topic[ix]-topic[9])+'</td></tr>';
        });
        html+='</tbody></table></div><p class="micro">只换名称比只换其余提示，考点分差相差 '+val(topic[10]-topic[11])+' nat。这两个位置都可能携带前文信息。单题可与组会 A 的提问位置对照比较。</p>';
    }else{
        html+='<p class="micro">等长指令不列出任何考点名，仍比较原来两个名称的完整续写。四格拆分只在原问法执行。</p>';
    }
    const ok=pass[k][p];
    html+='<p class="micro">这个时间点和问法下，整卷考点 '+(ok[0]?'通过':'未通过')+' 双措辞能力检查。该考点对 '+(ok[1][Math.floor(id/128)]?'单独通过':'单独未通过')+'。未通过时请只把这道题当作模型行为的例子。</p>';
    $('outcase').innerHTML=html;
}
function position(id){
    $('item').value=String(id);$('style').value='0';$('itemStep').value='3000';$('prompt').value='plain';example()
}
function timeTable(){
    const sub=$('selectModel').value;const metric=$('metric').value,both=metric==='both',rank=metric==='rank'||metric==='shuffle';
    $('tablep0').innerHTML=trend[sub].map(t=>{
        let h='<tr><td>'+n(t[0])+'</td><td>'+(t[1]/1e9).toFixed(3)+' B</td>';
        for(let i=3;i<=5;i++){
            const u=both||metric==='sym'?t[i]:t[i][5][metric];
            if(!u){h+='<td>未测</td>';continue}
            h+=both?'<td>'+u[4]+'/512</td>':'<td class="'+(u[1]?'on':'off')+'">'+(u[1]?'● ':'')+u[0]+(rank?'/256':'/512')+'<small>'+u[2].toFixed(1)+'% · '+u[3].toFixed(1)+'%</small></td>';
        }
        return h+'<td>'+t[2]+'/256</td></tr>'
    }).join('');
    const notes={both:'严格检查。正确名称在前和在后都选对才计一分。这里不能把 50% 当作随机基准。',sym:'主检查。每题先平均两种选项顺序的分差，再计是否答对。',rank:'不训练读出器。在原模型下，比较同一对考点的两道题。相对偏好方向正确就计一分。每行每级 128 对题各两种措辞。',shuffle:'每题的词元全部打乱，再按同样的两题排序打分。每级 128 对题各两种措辞。Base 和 Full 之外未测。',nocue:'不提供候选名称，只比较模型对两种完整名称的续写概率。此问法也改变了长度。',code:'原模型按代号 A 或 B 的续写概率选择。依次对调名称的代号后合并。'};
    $('metricNote').innerText=notes[metric]+(both?'':' 下方小字为两种措辞的区间下限。通过与否按未四舍五入的原数判定。')+' 外部题一直使用主问法。B 代表十亿个训练目标。';
}
for(const id of ['item','style','itemStep','prompt'])$(id).addEventListener('change',example);
$('reset').onclick=()=>position(8);$('neg').onclick=()=>position(153);$('phys').onclick=()=>position(328);
$('nextitem').onclick=()=>{const q=$('item');q.selectedIndex=(q.selectedIndex+1)%q.length;example()};
for(const id of ['selectModel','metric'])$(id).addEventListener('change',timeTable);
window.addEventListener('hashchange',()=>page(true));
page(false);example();timeTable();window.scrollTo(0,0);
"""
def dump(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')
def gate_table():
    yes={}
    for t in tim():
        yes[str(t)]={}
        for m in ['plain','fill']:
            a=gated('full',t,3) if m=='plain' else quota(t)
            tab=[row('extra_nodes',step=t,mode=m,level=3,deck='hold',action='root',node=n)['passed']=='True' for n in range(4)]
            if m=='plain':
                assert tab==[min(num(x,'Al'),num(x,'Bl'))>.5 for x in sel('p0_nodes',model='full',step=t,level=3,mode='plain')]
            yes[str(t)][m]=[a,tab]
    return yes
def run():
    item=compact();ts=trajectory()
    intro='网页续写中，L6 读到较新的融合值会减少损失。数学和物理考点题上，更新的收益随问法变号。'
    simple=''.join('<tr><td>{:,}</td><td>{:.3f} B</td>'.format(z[0],z[1]/1e9)+''.join('<td>'+('● ' if a[1] else '')+str(a[0])+'/512<small>%.1f%% · %.1f%%</small></td>'%(a[2],a[3])for a in z[3:])+f'<td>{z[2]}/256</td></tr>' for z in ts['base'])
    sections=[]
    for k,doc in [('ours',AN),('bags',BN),('sample',None),('methods',None),('talk',CN)]:
        if k=='sample':block=samplebody(item)
        elif k=='methods':block=methodbody().replace('__BASE__',simple)
        else:block=render((R/doc).read_text())
        sections.append(f'<section id="{k}">{block}</section>')
    text=''.join(sections)
    page=f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light">
<title>复用 KV 后，每轮还补了什么？ · V7 机制组会</title><style>{STYLE}</style></head>
<body><header><div class="head"><div class="brow"><b>LOOP TRANSFORMER / V7</b><span>12.23 · H21 / E21</span></div>
<h1>复用 KV 后，每轮还补了什么？</h1><p>{intro}</p></div></header>
<div class="bar"><nav aria-label="阅读版本"><a href="#ours">A · 语义<span class="long">与写入</span></a><a href="#bags">B · 重合<span class="long">与读取</span></a><a href="#sample">逐题<span class="long">干预</span></a><a href="#methods">能力<span class="long">时间表</span></a><a href="#talk">口述<span class="long">与追问</span></a></nav></div>
<main>{text}</main>
<footer>恒杰 V7 d384 · 冻结模型诊断 · 题族和文章分别配对统计 · 离线文档，全部交互无需联网</footer>
<script>const deck={dump(item)},trend={dump(ts)},pass={dump(gate_table())};{JS}</script></body></html>"""
    dest=R/'index.html';dest.write_text(page)
    print('page bytes',dest.stat().st_size,'panels',len(sections),'figures',text.count('<svg '),'time points',sum(map(len,ts.values())))
if __name__=='__main__':run()
