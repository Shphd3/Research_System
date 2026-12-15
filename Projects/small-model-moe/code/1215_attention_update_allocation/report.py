"""Make an offline, responsive report. All quantitative views use the archived paired tables."""
from figures import *
import re
OUT=BASE/'1215_Attention拆分与长尾学习.html'
page=[]
def put(s):page.append(s)
def chart(n,caption):
    img=next(FIG.glob('%02d-*.svg'%n)).read_text()
    put('<figure><div class="plot" tabindex="0">'+img+'</div><figcaption>'+caption+'</figcaption></figure>')
def sec(id,num,title,eyebrow):
    put(f'<section id="{id}"><div class="tag">{num} &nbsp; / &nbsp; {eyebrow}</div><h2>{title}</h2>')
def table(head,rows,cap='',num=True):
    t='<div class="grid" tabindex="0"><table class="'+('numbers'if num else 'words')+'">'
    if cap:t+='<caption>'+cap+'</caption>'
    t+='<thead><tr>'+''.join('<th scope="col">'+s+'</th>' for s in head.split('|'))+'</tr></thead><tbody>'
    for row in rows:
        t+='<tr>'+''.join(f'<{tag}{scope}>{s}</{tag}>'for j,s in enumerate(row)for tag,scope in [('td','')if j else('th',' scope="row"')])+'</tr>'
    put(t+'</tbody></table></div>')
def one(d,**kw):
    for name,val in kw.items():d=d[d[name]==val]
    assert len(d)==1,kw
    return d.iloc[0]
def sg(v,n=3):return ('{:+.'+str(n)+'f}').format(v).replace('-','−')
def pp(v,n=1):return ('{:.'+str(n)+'%}').format(v)
def span(x):return f'[{sg(x.lo)}, {sg(x.hi)}]'
def head():
    put(r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light">
<title>谁来学会例外？Attention 拆分与长尾知识保持</title><style>
:root{--ink:#152f40;--sub:#4c6370;--green:#006e60;--gold:#a23e19;--hair:#d7e1e6;--paper:#fff;--fog:#eff6f4}
*{box-sizing:border-box}body{margin:0;font:17px/1.84 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif;color:var(--ink);background:#fcfdfb;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main,header,footer{width:min(1048px,calc(100% - 64px));margin:auto}
header{padding:56px 0 25px}h1,h2,h3,p,figure,ul,ol{margin:0}h1,h2{letter-spacing:-.02em;line-height:1.31;font-weight:750}
.tag{color:var(--green);font-size:14px;letter-spacing:.07em;font-weight:700}
h1{font-size:clamp(33px,4.4vw,56px);margin:22px 0}h1 span{display:block;color:#456373;font-size:.64em;font-weight:550;margin-top:6px}
h2{font-size:clamp(25px,3vw,36px);margin:12px auto 27px 0}h3{font-size:22px;margin:34px auto 10px 0;line-height:1.48}
p,li{max-width:900px;margin-bottom:14px}ul,ol{padding-left:1.4em}li::marker{color:var(--green);font-weight:700}b,strong{font-weight:700}
.lead{font-size:clamp(18px,2vw,23px);line-height:1.68;color:#183f49;max-width:930px}
.sub,figcaption,.grid caption,.meta{color:var(--sub);font-size:14.6px;line-height:1.68}
.nums{display:grid;grid-template-columns:repeat(3,1fr);gap:26px;margin:30px 0 6px}
.nums div{border-top:2px solid #78a69d;padding:12px 0}
.nums b{display:block;color:var(--green);font-size:31px;line-height:1.45;margin-bottom:3px}
.nums span{display:block;font-size:15px;color:#375666}.nums .warning b{color:var(--gold)}
a{color:var(--green);text-decoration-thickness:1px;text-underline-offset:4px}
nav{background:#f2f6f4;border-block:1px solid var(--hair);position:sticky;top:0;z-index:10}
nav div{display:flex;gap:25px;width:min(1048px,calc(100% - 64px));margin:auto;overflow:auto;white-space:nowrap;scrollbar-width:thin;padding:11px 0}
nav a{color:var(--ink);font-size:15px;text-decoration:none;font-weight:600}
nav a:hover,nav a:focus-visible{color:var(--green);text-decoration:underline}section{padding:52px 0 41px;border-bottom:1px solid var(--hair);scroll-margin-top:46px}
figure{border:1px solid var(--hair);background:var(--paper);border-radius:12px;overflow:hidden;margin:25px 0}
.grid,.plot,.eq{overflow:auto;max-width:100%;scrollbar-width:thin}.plot svg{display:block;width:100%;height:auto;min-width:776px}
figcaption{padding:14px 24px;border-top:1px solid #e9eeef}aside{border-left:4px solid var(--green);padding:17px 23px;background:var(--fog);margin:20px 0}
aside.warn{background:#fff4e9;border-left-color:#bd532b}.eq{font-family:Georgia,"Times New Roman","Noto Serif CJK SC",serif;font-size:20px;white-space:nowrap;color:#0d4854;background:#f0f4f7;padding:15px 20px;margin:15px 0 19px}
details{border-block:1px solid var(--hair);margin:20px 0;background:#fff;padding:0 18px}summary{padding:13px 0;font-weight:650;color:var(--green);cursor:pointer}
details[open] summary{padding-bottom:17px} .grid{margin:16px 0 22px}.grid caption{padding:0 0 8px;text-align:left}
table{width:100%;font-size:15px;border-collapse:collapse;line-height:1.62}th,td{padding:11px 14px;border-bottom:1px solid var(--hair);text-align:left}th{font-weight:625}thead{background:#eff4f5}tbody tr:hover{background:#f3f8f6}
.numbers td,.numbers thead th:not(:first-child){text-align:right;white-space:nowrap}tbody th{white-space:nowrap}.words{min-width:725px}.words th:first-child{min-width:94px}
.tools{border:1px solid #b8cfd1;border-radius:12px;background:#fff;margin:20px 0 12px;padding:20px 24px}.line{display:flex;flex-wrap:wrap;gap:14px}
label{display:flex;flex-direction:column;flex:1 1 162px;font-size:14px;color:var(--sub);font-weight:600}
select,button{background:white;color:var(--ink);font:inherit;font-size:16px;border:1px solid #a4b9bf;padding:8px 12px;border-radius:6px;cursor:pointer;min-width:0}select{width:100%;margin-top:3px}button.on{color:white;background:var(--green);border-color:var(--green)}button:hover{border-color:var(--green)}
#readout{margin-top:20px}#readout div{padding:12px 0;border-top:1px solid var(--hair)}#readout b{color:var(--green);display:block}
code{font-size:.9em;white-space:normal;background:#eff4f5;padding:1px 4px}footer{padding:26px 0 60px}.phone{display:none}
@media(max-width:760px){body{font-size:16px}header,main,footer,nav div{width:calc(100% - 34px)}header{padding:25px 0 14px}h1{margin:13px 0}h3{font-size:20px}
.nums{grid-template-columns:1fr;gap:2px;margin-top:14px}.nums div{display:grid;grid-template-columns:115px 1fr;align-items:center;gap:8px;padding:10px 0}.nums b{font-size:22px}.nums span{font-size:14px}
section{padding:34px 0 23px}nav div{gap:17px}nav a{font-size:14px}figure{margin:18px 0}figcaption,.tools,aside{padding:13px 14px}.phone{display:block}
td,th{padding:8px 10px}h2{margin-bottom:19px}details{padding:0 12px}}
@media print{body{font-size:10.5pt;background:#fff}header,main,footer{width:100%}header,section{padding:12pt 0}nav,.phone{display:none}
figure,table,.tools,aside,.eq{break-inside:avoid}h2,h3{break-after:avoid}.grid,.plot,.eq{overflow:visible}.plot svg,.words{min-width:0}table,.sub,figcaption{font-size:8pt}th,td{padding:4px}.eq{white-space:normal}h1{font-size:24pt}h2{font-size:17pt}h3{font-size:13pt}}
</style></head><body>
<header id="top"><div class="tag">研究问题 12　 /　 E01　 ·　 模型实测与方法评估</div>
<h1>谁来学会例外？<span>Attention 拆分与长尾知识保持</span></h1>
<p class="lead">我们把同一条线索交给不同参数学习。单独交给专家，未能稳定保护长尾知识。在合成英语中，只改 V 的强度就能找回部分旧答案。真实网页上，前文选专家、当前位置控制 O 写入的方案有优势，但仍要防止它损害旧问答。</p>''')
    a=one(review('memory_s3_summary'),arm='value',group='absent',method='origin')
    b=one(review('memory_s3_summary'),arm='value',group='absent',method='cal1')
    put(f'''<div class="nums"><div class="warning"><b>1 / 4</b><span>四个合成世界中，等更新量交给 O 专家后，只有一个保留得更好。</span></div>
<div><b>{pp(a.new_acc,1)} → {pp(b.new_acc,1)}</b><span>另 16 个世界，校准没有看到的旧组合。用新措辞，比较原双专家和调幅单专家 V。</span></div>
<div><b>97.26%</b><span>真实网页上，Qwen3.5 末层 PC2 的强激活位置中，纯空白占了绝大多数。</span></div></div>
<p class="meta">2026 年 12 月 15 日　 ·　 上海　 ·　 单机四张 RTX 5090 Reserved　 ·　 离线图表与点选数据</p>
<p class="sub phone">表格和图可在图内左右滑动。</p></header>
<nav aria-label="章节"><div>''')
    for key,title in [('start','先看例子'),('mean','四种 Common'),('write','谁来学'),('math','优化动力学'),('trial','方法对照'),('place','定位词位'),('gain','找回答案'),('real','真实短训'),('cost','部署'),('check','审核与决策')]:
        put(f'<a href="#{key}">{title}</a>')
    put('</div></nav><main>')
def intro():
    sec('start','01','读到了线索，为什么还会答错？','先把同一次预测拆开看')
    put('''<p>同一份问答里有两段材料。第一段提到《Time Piece》和 Jim Henson。另一段有一位干扰人选。模型接下来应该写出 <b>Jim</b>。我们分别改动查找线索和传递内容的那一步。</p>''')
    chart(1,'左边看答案概率与正确证据的平均注意力。两种量的分母不同。右边把同样的后续更新再走一遍，唯一区别是此前有没有写入这批题。')
    put('''<p>改 V 前后，模型看向 Jim 的注意力保持在 4.77%。写出 Jim 的概率从 36.67% 到 56.17%，再到 66.09%。第一次不写这批题，只走后续更新，也会到 51.46%。前后差额里包含了其他题带来的帮助。</p>
<p>相同问题换成改 Q。看向 Jim 的注意力先到 5.14%，后来降到 4.65%。答案概率却继续升到 48.23%。只看一个头或整层的平均注意力，都可能误判模型学到了多少。</p>''')
    table('改动位置|在真实模型里改什么|这一步能回答什么',[
        ['Q　提问','当前词的归一化输入进入 q_proj，后面保留头归一化和旋转位置编码。','后来的提问能否更好地区分两条证据？'],
        ['K　索引','证据出现时用当时前缀算 k_proj，按原有查询分组缓存。','后续问题是否更容易找到该证据？'],
        ['V　传递','在同一证据位置改 v_proj，当前层的匹配概率不变。','找到同一段证据时，送回的内容有何变化？'],
        ['O　写回','同层各头读完并拼接，再改 o_proj。输入保持原值。','读到同样的内容，写入后续层的结果能否改变答案？']
    ],'Qwen3-0.6B-Base，第 19 层。层号从 0 开始。四个投影分开改动。保留后续层和完整词表。',False)
    put('''<h3>真正要量的是写过之后多留下了多少</h3>
<p>把 32 道低热度题分成四批。每批先写入 8 道题，再用高热度题更新，最后交换证据顺序问原题。V 共享整块更新后，答案首词元的平均负对数似然降低 0.3802 nat。跳过第一次写入也能降低 0.2779。相减后只剩 <b>0.1023</b>，约为最初写入收益 0.1784 的 57%。</p>''')
    chart(2,'浅蓝是后四批本来就能带来的帮助。深绿是写入那一批的额外收益。这份净差包括后续训练与旧更新之间的相互作用，不能当作知识参数的留存比例。')
    put('''<aside>这个实验量到了跨题帮助。新低热度题同样改善 0.3670 nat，替换证据中的答案后改善 0.3700 nat。一次写入很可能还教会模型如何看材料。完整答案、长期记忆与闭卷问答仍需单独验证。</aside>
<details><summary>三类证据怎样分开读</summary>
<p><b>冻结测量</b>　看真实模型内部某处在做什么。干预后重算下游。单步或冻结结果不估算训练速度。</p>
<p><b>受控自然语言</b>　两层因果 Transformer 从头学习英语句子。我们能精确控制常规、例外和后续曝光。结论受模板、词表和模型规模限制。</p>
<p><b>真实模型</b>　PopQA 配维基段落量局部写入。DCLM 网页量真实下一词元预测。低热度、低词频都只是代理。原预训练中某个事实究竟出现多少次仍未知。</p>
<p>损失用自然对数。低 0.1 nat 对应正确词元概率的几何均值乘约 1.105。下文“收益”取旧损失减新损失，越大越好。“损失差”取左侧方法减参照，越小越好。</p></details></section>''')

def definitions():
    sec('mean','02','同一个词，四种“公共”','从表征到可检验的含义')
    put('''<p>“木工”可以很常见。“乙镇的木工要领药”却很少出现。一个模型也可以经常调用某个计算，但只在极少数语境下需要改变答案。我们分别统计<strong>词、条件关系、内部计算、更新收益</strong>。它们的分母各不相同。</p>
<h3>先追查那两个比例，0.05% 和 9.19%</h3>
<p>原测量来自 Qwen3.5-2B-Base 第 23 层 O 的输出。用 32,768 篇网页拟合主成分。在另 20,480 篇的 1,310,720 个位置上，检查第二主成分偏离发现均值至少两个标准差的频率。发现文本内出现 1 到 4 次的词元，命中 23 / 42,223。出现至少千次的词元，原表命中 58,228 / 633,482。</p>''')
    chart(3,'左边的分母是对应频档的词位。去掉纯空白后，高频档仍稍高。右边固定在强响应的空白位置，比较抹去该成分和等幅随机扰动带来的下词损失。')
    put('''<p>四卡复算高频档为 58,238 次，多了 10 个越过阈值的位置。59,689 次强响应里，58,051 次来自纯空白。单独两个换行就有 37,667 次。去掉空白后，高频变为 993 / 536,975，低频为 20 / 42,189。差距从约 9.14 个百分点缩到 0.14 个百分点。</p>
<p>另一次干预共 2,799 个强响应空白词位。只保留在独立估计均值的网页中出现至少 16 次的词型，剩 2,796 个位置。把 PC2 改回全局均值，下一词损失增加 0.0792 nat。等幅随机扰动增加 0.0233。额外损失 0.0559，重抽区间 [0.0441, 0.0667]。若改成同词元均值，只增加 0.0011。后者的改变量也更小。</p><p>判读时要扣除样本重叠。256 个拼接组里有 64 个也参与过第一次干预。只取其余 192 组的 2,063 个位置，抹除比等幅随机仍多损 0.05681 nat，区间 [0.04415, 0.07053]。换同词元均值只多损 0.00114。这项事后复查复用了第一次的激活统计。</p>
<aside>判断更新　PC2 确实参与预测。很大一部分信号可以由具体空白词元解释。不能看到“高频”就把它当跨语义的公共知识，更不能直接清除。</aside>
<details><summary>控制词元身份后，语境还有作用吗？</summary>
<p>有。同一词元 ing，编号 286，位置都在第 24 个词位。F<b>ing</b>ertips 的标准分约 2.57，hard-party<b>ing</b> culture 只有 0.047。它们的句内角色不同。这个个例只定位差异。还要逐对换掉计算，再问预测是否改变。第九节对真实网页中的 the 做了这一步。</p>
<p>历史面板只分析 O 输出。下面的分派使用另一模型的实际权重及其输入输出配对。两个“方向”不可按编号互换。位置、纯空白和常见词共同变化时，原始分桶差异没有单独的因果含义。</p></details>
<h3>让四种定义竞争同一个位置</h3>
<p>在 Qwen3 第 19 层，每个矩阵都给出 1,024 对可选的输入、输出方向。每种定义选八对。对同一组样本重新跑原生 Q、K、V、O。排名在 49,152 个训练侧位置完成，异组小步用 6,144 个留出位置核验。</p>''')
    table('代号|候选定义|测到的东西与可能的误判',[
        ['F　常用','输入响应绝对值超过这个块统一门槛的次数。门槛取所有候选、所有位置的第 90 百分位。','问多少位置用得强。一个词重复很多次也会推高。检查覆盖文档数和边界。'],
        ['E　能量','每次响应先平方，再对全部位置平均。','少量很大的响应也能入选。把均值单列，再看剩余波动。'],
        ['S　放大','按该矩阵的奇异值排序。只看权重。','输入等大时放大多少。实际语料很少触发的能力也可能靠前。'],
        ['T　迁移','在三个互斥分片求沿每对方向的梯度。两两相乘取平均，再到新文档走真实小步。','问在这里学，那里能否一同变好。三份网页分片不保证三个语义领域。']
    ],'共同的随机参照从同一个库随机取八对，每块一份。它无法估计随机选基的全部不确定性。',False)
    l=real('library')
    dirs=[]
    for b in 'qkvo':
        x=one(l,block=b,definition='F')
        y=one(l,block=b,definition='E')
        dirs.append([b.upper(),f'{x.rho_FE:.3f}',f'{x.overlap_E}/8',f'{x.overlap_S}/8',f'{y.Ecenter_overlap}/8',pp(y.mean_energy_part)])
    table('块|F 与 E 排名相关|F 与 E 重合|F 与 S 重合|E 去均值后保留|均值占 E 前八能量',dirs)
    put('''<p>频率与能量确实紧密相关。它们都受输入幅度影响。特别是 O，减去各自均值后，能量前八只保留了一项。不同词位都需要的稳定背景，也可能是很大的能量来源。</p>
<details><summary>为什么非常相关，仍然不等价？</summary>
<p>V 的第 998 项比第 1018 项更常越过门槛，约 81.6% 对 72.6%。但两者平均平方约 223 对 397。较少越过门槛的后者，平均能量反而大得多。编号从 0 开始。</p>
<div class="eq">E = F × 命中时平均平方 + (1 − F) × 未命中时平均平方</div>
<p>只删掉空白，四块的排名相关仍在 0.989 附近或更高。若先除以每个方向自己的均方根，再对全部方向共用门槛，新的命中率与原始能量相关约 −0.38 到 −0.19。这次改了问题。它问相对自身典型幅度，哪个方向经常冒尖。</p></details>''')
    rows=[]
    for b in 'qkvo':
        row=[b.upper()]
        for name in ['F','E','S','T','RND']:
            x=one(l,block=b,definition=name)
            row.append(sg(x.transfer*1e6,2))
        t=one(l,block=b,definition='T')
        rows.append(row+[f'{t.positive_pairs}/6'])
    table('块|F|E|S|T|随机|T 帮助异组的次数',rows,'都在选中方向上走范数 0.02 的一步。单位为百万分之一 nat。正号表示其他分片的平均损失下降。六个有向分片对互相复用文档。')
    put('''<p>V 上 T 排在前面。K 上 F 的实测帮助更大，T 只在六对中帮助两对。分片间有益、同一道问答有益、长期应该共享，这三个判断仍然要分别测。</p></section>''')
def test_widget():
    choices=[('def','公共候选',[('F','F　常用'),('E','E　能量'),('S','S　放大'),('T','T　迁移'),('RND','随机八对')]),('block','注意力投影',[(k,k+'　'+v)for k,v in zip('OVQK',['写回','传递','提问','索引'])]),('rule','X 的更新', [('equal','专家，匹配更新量'),('a0','交共享层'),('a1','交专家，原步长'),('shrink','共享层，匹配专家更新量'),('mid','各一半'),('learn','从下一批学习')])]
    put('<div class="tools"><div class="line">')
    for key,n,ops in choices:
        put(f'<label>{n}<select id="{key}">'+''.join(f'<option value="{k}">{v}</option>'for k,v in ops)+'</select></label>')
    put('''</div><div id="readout" aria-live="polite"></div><p class="sub">每次切换都取自已有实验。差值对照为同一块、同一定义下把 X 全交给共享层的版本。未测组合不插值。损失单位为 nat。问答“净收益”另减跳过写入的对照。只有 F 的共享、原步长专家和等量专家额外做了这一步。</p><noscript>启用本地脚本后可以选择 120 种组合。完整数据在压缩包 matrix.csv。</noscript></div>''')
    data=review('matrix')
    assert len(data)==120 and not data.duplicated(['block','common','rule']).any()
    put('<script>const rows='+data.to_json(orient='records',force_ascii=False,double_precision=10)+r''';
const at=x=>document.getElementById(x);
const nll=(x,n=4)=>x==null?'未测':x.toFixed(n).replace('-','−');
const delta=(x,n=4)=>x==null?'未测':(x>0?'+':'')+nll(x,n);
function update(){
  const block=at('block').value,common=at('def').value;
  const find=k=>rows.find(t=>t.common===common&&t.block===block&&t.rule===k);
  const x=find(at('rule').value),a=find('a0');
  const part=(name,text)=>'<div><b>'+name+'</b>'+text+'</div>';
  let out=part('真实问答 · 32 题的答案首词元','写入收益 '+delta(x.q_write_gain)+'　后续收益 '+delta(x.q_later_gain)+'　净收益 '+delta(x.q_net_gain)+'<br>末步损失 '+nll(x.q_end)+'　相对共享的损失差 '+delta(x.q_end_minus_a0,5));
  out+=part('合成英语 · 4 个世界的 42 项例外',x.synthetic!=='measured'?'这个组合没有进行合成续训。':'混训后 '+nll(x.s_tail_mix)+'　常规续训后 '+nll(x.s_tail_end)+'　相对共享的损失差 '+delta(x.s_tail_end-a.s_tail_end)+'<br>末步准确率 '+nll(x.s_acc_end*100,1)+'%　曾持续达标 '+x.s_confirmed+' / '+x.s_worlds+' 个世界');
  out+=part('真实网页 · 4 流各 65,536 个目标',x.natural!=='measured'?'真实网页的这一轮只在 O 做了完整分配对照。':'全体损失 '+nll(x.n_ll,6)+'　相对共享的损失差 '+delta(x.n_ll-a.n_ll,6)+'<br>相对起点的低频词损失差 '+delta(x.n_rare_delta,6)+'　常见词损失差 '+delta(x.n_high_delta,6));
  at('readout').innerHTML=out;
}
['block','def','rule'].forEach(k=>at(k).addEventListener('change',update));update();</script>''')

def who():
    sec('write','03','公共线索写向特殊结果，交给谁学？','主问题与预先登记的主实验')
    put('''<p>假设模型从“厨师”想到了锅。在芬奇镇，厨师这次应领小提琴。模型得同时保留“谁是厨师”和“这个镇改变了规则”。我们希望找到一笔可以移动的更新，看看它放在哪里，既能学会小提琴，又能在后续常规训练中不被改回锅。</p>
<aside><b>关键选择是让哪一组参数记住这次改动。</b> 两种模型都能看见厨师。若把“厨师 → 新输出”写入共享层，其他镇以后也能借用这次更新。把它写入专家，借用多少取决于两个镇有多少路由重合。如果两个镇本来就会互相帮助，隔开还有可能损失迁移。</aside>
<p>这里的“特殊结果”先只指没落在所选输出方向内的那部分变化。词元“小提琴”本身并不等于一个方向。是否真与例外相关，必须看预测与训练结果。</p>''')
    table('一次梯度分三份|定义|本轮交给谁',[
        ['H　写到候选公共输出','不论来自哪种输入，只要写进选中的八个输出方向，就归入 H。','始终给共享层'],
        ['X　借公共输入写到其余输出','剔除 H，再保留使用那八个输入方向的变化。','只移动这一份'],
        ['Z　其余输入到其余输出','剩余部分。它也可能有大量可复用内容。','始终给专家']
    ],'每个专家分到的梯度按同一规则分三份。三份互相正交，加起来恰好还原。',False)
    put('''<p>初始专家修正为零。让 α 表示 X 交给专家的份额。α 为 0 时沿用组内 <a href="https://proceedings.mlr.press/v306/huang26i.html">SD-MoE 的式 9–10</a> 这类分派。论文研究前馈专家。本次把分派移入注意力，固定起点基底。α 为 1 时，所有 X 都由各自的专家更新。</p>
<details><summary>核对梯度如何拆，为什么只比较 X</summary>
<p>下标 e 是专家。p 是各位置分配给它的权重。G 是从同一个平均损失得到的梯度。Pᵢ 和 Pₒ 分别保留挑出的输入和输出。设 Dₑ 是专家增量。参数 W 为共享部分。</p>
<div class="eq">y = Wx + ∑ₑ pₑDₑx<br>Hₑ = Pₒ Gₑ<br>Xₑ = (I − Pₒ) Gₑ Pᵢ<br>Zₑ = (I − Pₒ) Gₑ (I − Pᵢ)</div>
<p>H 与其余两份写向正交的输出。X 和 Z 则使用正交的输入。括号展开可得 H + X + Z = G。对无动量梯度下降，更新为</p>
<div class="eq">ΔW = −η ∑ₑ [Hₑ + (1 − α) Xₑ]<br>ΔDₑ = −η [Zₑ + α Xₑ]</div>
<p>线性层的输入和输出方向不会在这次更新中重新选择。固定输入和门时，给 W 加同一矩阵，再从所有 D 中减掉它，预测不变。直接观察专家参数无法唯一判断知识在哪。这里随机化或切换更新规则，并看后续预测的差异。</p>
<p>“等更新量”把整组专家端方案的更新共同乘一个数，使 W 和四个 D 拼起来的长度相同。这也会改变 H 和 Z 的绝对步长。它控制了参数变化总量，不能保证每个接收位置的实际变化相同。因此另有原步长和反向配长的共享更新。</p></details>
<h3>先在真实问题上换一次分工</h3>
<p>Qwen3-0.6B-Base 的其他权重都冻结。固定随机门，Q、K、V 用读前的输入，O 用读后的输入。每次只动一个投影和它的四位专家。先写八题，再读四批。下表用同样的 32 道题，四种定义等权。</p>''')
    avg=review('matrix')
    avg=avg[avg.common.ne('RND')].groupby(['block','rule']).mean(numeric_only=True)
    rows=[]
    for block in 'QKVO':
        q=avg.loc[block]
        x=q.loc['a0']
        y=q.loc['equal']
        rows.append([block,pp(x.q_x_fraction,2),f'{x.q_end:.5f}',sg(y.q_end_minus_a0,6),sg(q.loc['learn'].q_end_minus_a0,6),f'{x.q_effective_norm:.6f} → {y.q_effective_norm:.6f}'])
    table('位置|X 占比|共享末步损失|等量专家损失差|自学损失差|提问位置收到的改变量',rows,'每一行按 F、E、S、T 等权。损失差都减去共享 X 的结果。X 占比取首次专家梯度平方。最后一列按提问位置的门合成矩阵，再量变化长度。')
    put('''<p>四块的等量专家平均都略差。O 的差最小。这个位置首次可重新分派的 X 只有约 0.48%。V 的 X 更多。V 即使把两边总更新量配平，提问位置收到的变化仍从 0.01039 降到 0.00852。这里测的是提问词位，K、V 的证据位置还另有自己的门。</p>
<h3>再看主实验，学习以后的保持</h3>
<p>每个世界有 12 个镇和 16 个职业。150 对遵循默认规则。42 对需要例外。每镇有三或四个例外。它们在工具表里都移过同样的格数。不同世界会重抽例外和镇的偏移，默认职业和工具不变。先只学常规，再混合训练 40,960 句，其中 1,024 句是例外，内部频率有长尾。最后再读 8,192 句常规文本。全部有效下词都计入训练。评分时让 42 个例外一票一个。</p>''')
    chart(4,'看恢复期右端。四个种子各自先对 F、E、S、T 取平均，再按种子比较。曲线的横轴为共同预热之后的有效预测词元。')
    primary=frame('synthetic_results','paired')
    rows=[]
    for name,title in [('ALL','四定义等权'),('F','F　常用'),('E','E　能量'),('S','S　放大'),('T','T　迁移'),('RND','同秩随机')]:
        x=one(primary,block='o',definition=name,rule='equal',versus='a0')
        rows.append([title,sg(x.delta_mix,4),sg(x.delta_tail,4),sg(x.delta_replay,4),str(x.wins)+'/4'])
    table('选法|混训结束差|常规续训后差|差距又扩大多少|专家较好的世界',rows,'O 投影。匹配参数更新量的专家端减共享端，单位 nat。正值表示专家端损失更高。')
    put('''<p>四定义等权，混训时差距仅 0.0267。常规续训后，损失从共享端的 3.106 到专家端的 3.312。四个世界差值分别为 +0.145、+0.560、+0.168、−0.047。按世界重抽的探索区间为 [+0.007, +0.456]。未达到事前要求的 4/4 同向。<strong>本轮不采用“把 X 全交给专家”的规则，也未证明所有任务都应交给共享层。</strong></p>
<p>同一主对照，常规答案损失差 −0.000001，按混训分布加权的全词元损失差 +0.000411。换成训练未出现过的第四种措辞，例外损失差仍有 +0.1930。常规和全体都在 0.01 保护线内。没有通过的是例外收益本身。</p><p>在这一组实验里，固定 α=1 时比 α=0 高 0.2185 nat。给共享端配到另一端的长度也会恶化 0.1539。自学分派差 0.0734。Q 上的等量损失差为 +0.0833。缩放和分派都有影响，不能只把差异解释为专家保护不足。</p>
<h3>自己换一个 Common 和投影</h3>
<p>这个读数器有 120 种组合。真实问答都有对应更新。合成训练做了 68 种，网页短训做了 30 种。各自还另有普通基线。请先保持 O 不变，切换 F 和 T，再看 V 的问答净收益。</p>''')
    test_widget()
    put('</section>')
def motion():
    sec('math','04','路由既会减弱干扰，也会减弱学习','优化动力学与推导更新')
    put('''<p>两个位置都叫了相同的两位专家，每人权重一半。第一处更新专家时，每位只收到一半。第二处再各取一半，加起来只剩原来的二分之一。两处若完全不重合，这次修改就传不过去。</p>
<div class="eq">单个来源对单个接收位置的相对作用 = (1 − α) + α × ∑ₑ p来源,ₑ p接收,ₑ</div>
<p>这个式子只描述 X。固定输入、门和公共基底，用原步长做一次无动量更新。很多梯度往同一方向改，隔开可能损失帮助。方向相反时，隔开可能解除抵消。</p>
<details><summary>为什么一句话里，换专家后连噪声也可能变大？</summary>
<p>例子中，两处更新对同一输出分别为 +3 和 −2。共享时净变化为 +1。第一处匹配当前专家，另一处完全不匹配时，净变化为 +3。每一项单独看都没有放大。相加前取消了部分抵消，结果却变大了。</p>
<p>把一条样本 i 所有位置分给专家 e 的 X 相加为 Bᵢₑ。记 Bᵢ 为四位专家之和，Cᵢₑ 为 Bᵢₑ 减去 Bᵢ / 4。四份偏差的和为零，两项交叉项恰好消失。</p>
<div class="eq">Aᵢⱼ = ⟨Bᵢ, Bⱼ⟩<br>Pᵢⱼ = ∑ₑ ⟨Bᵢₑ, Bⱼₑ⟩ = Aᵢⱼ / 4 + ∑ₑ ⟨Cᵢₑ, Cⱼₑ⟩</div>
<p>A 是共享更新的一阶迁移，P 是专家更新的一阶迁移。末项有正有负。同一题也会出现抵消解除。K 配 F 的原门上，有 56/80 题分到专家后自身梯度能量更高。Q、V、O 都是 0/80。结论可由分块反传直接核验。</p></details>''')
    chart(6,'反序同题的平均一阶收益作信号。固定从四类关系各抽一个两题组，测其他题迁移的标准差。每列相对本块共享写入，左侧变小，右侧变大。')
    x=real('noise')
    rows=[]
    for k in 'qkvo':
        a,b=[one(x,block=k,definition='F',path=name)for name in ('shared','expert')]
        rows.append([k.upper(),*[f'{a[z]:.3f} → {b[z]:.3f}'for z in ('reversal','mean','noise')],f'{b.ratio/a.ratio:.3f}×'])
    table('位置|同题换序的信号|其他题平均帮助|其他题随机波动|信噪比变化',rows,'每格从共享写入到原步长专家。前三组是对步长的一阶系数，尚未乘步长和目标题在总批次中的占比。最后一列用信号除以波动，再取专家相对共享之比。')
    put('''<p>V 用 F 时，信号 93.70 降至 45.35。波动从 6.15 降到 2.78。两者相除，信噪比只提高约 7.1%。与此同时，其他题带来的平均帮助也从 9.44 降到 4.31。降低波动的同时，模型失去了一部分有益迁移。K 上波动从 1.60 到 3.58，信噪比反而降到原来的 72.7%。换八组随机门，K 配 F 有六组波动上升，K 配 T 则八组都下降。</p>
<p>这里有 80 个低热度目标和 96 个高热度材料组。每类 24 组。组内两题先平均，四类独立抽样再等权平均。均值记录系统迁移，组内方差之和除 16 后开根号才是波动。160 个小步检查的一阶方向都对。它们复用题目，不能按 160 次独立复现计算。</p>
<h3>能把学习率提高多少？</h3>
<p>把目标题、另八道题放在同一批。每次只走一步。用 80 道开发题各选 13 档中的一档，再对另外 80 道题验证。每道题重抽四组搭配。先看总体答题，再减去只给另外八道题的变化。后者分母仍是 9。</p>''')
    rows=[]
    df=real('steps')
    for k in 'qkvo':
        a,b=[one(df,block=k,arm=arm,receiver='reverse',rate='locked')for arm in ['shared','expert']]
        rows.append([k.upper(),f'{a.eta:g}',f'{b.eta:g}',sg(b.gain-a.gain,5),sg(b.net-a.net,5)])
    table('块|共享步长|专家步长|总收益之差|净写入收益之差',rows,'只改 F 对应的 X。收益取专家减共享。O 命中搜索上界，无法定位最优值。')
    put('''<p>V 选出的专家步长是两倍。总收益多 0.0468 nat，减掉另外八道题带来的变化，目标本身的净收益反而少 0.0369。按 40 个材料组重抽，总收益差区间 [+0.0213, +0.0770]，净收益差区间 [−0.0612, −0.0162]。这足以否定“步长放大两倍就学快两倍”的读法。</p>
<details><summary>理论上还缺哪一步</summary><p>沿更新方向 g 做局部二阶近似，下降量约为</p>
<div class="eq">η E[∇L · g] − (η² / 2) E[gᵀ H g]</div>
<p>H 此处是接收任务的曲率矩阵，与第三节的 H 分工无关。仅当线性收益和曲率项为正、局部展开可信，局部最优步长才约为前者除以后者。曲率代价包含平均更新和波动两项。路由会同时改变信号、平均迁移和曲率加权的波动。只知道一个信噪比，无法反推出实际步长。AdamW 还有状态依赖和自适应缩放。</p></details></section>''')

def trial():
    sec('trial','05','既然硬分配不稳，能否让前文决定条件计算？','合成自然语言 · 端到端训练')
    put('''<p>两层模型，宽度 96，四个头。每个世界先用 229,376 个有效下词学习常规。所有方法共享这一份初始权重。随后每个分支读同样的 573,440 个混训下词，再读 114,688 个常规下词。一步 896 个目标。例外频率 2.5% 按句数计算。</p>
<p>基线是 Dense、固定随机线性门、普通可学门。普通专家直接使用原生投影的输入。每次从四位专家中选两位。没有向路由器提供正确答案，也没有穷举不同层的专家路径。</p>
<h3>尝试一　让专家共用先提取的特征</h3>
<p>先在 O 聚合结果 c 上做一次共享的低秩读取。再由当前前缀选两位专家写出不同修正。候选 prefixC 用三批常规文本的梯度。它找的是在不同批次里，各专家偏离平均梯度的方式比较一致的输入。训练时这份提取器保持固定。</p>
<div class="eq">输出 = Wc + ∑ₑ pₑ Bₑ (Aᵀc)</div>
<p>选择依据是前文。共享读取 A 只运行一次。读出方向可以被不同语境复用。原始共享路径和所有输入都保留。这样的结构允许 X 类修正，也能写到候选公共输出。它与上面的严格梯度分派有交集，不能用它的结果直接裁定 α。</p>''')
    z=frame('method_results','newtest_mean')
    rows=[]
    for key,label in [('dense','Dense'),('fixedGate','固定随机 O'),('read','普通可学 O'),('value','普通可学 V'),('prefixC','前缀选路＋共享读取 O')]:
        x=one(z,key=key,primary=True)
        rows.append([label,f'{x.mix_tail:.3f}',f'{x.end_tail:.3f}',pp(x.end_macro_acc),f'{int(round(x.attained*16))}/16'])
    table('第一批的独立确认|混训后|常规续训后|例外正确率|曾连续达标',rows,'16 个世界。损失越小越好。每 64 步测一次。例外至少 70%、常规至少 95%，连续两次才记为达标。未过者全部保留。')
    put('''<p>前缀选路加共享读取，末步比普通 O 多损 0.503 nat，配对区间 [+0.059, +1.019]。只有 4/16 较好。压低维度少算了一部分乘加，完整训练还包括路由、主干与分发，当前不能据此声称更快。</p>
<p>普通 V 一开始落后于普通 O，后期反超。只换语序和部分功能词，V 又比 O 高 0.632 nat。取消规则冲突后，让同样低频的组合遵循默认工具，两者都到 100%。可见这里的困难同时涉及低曝光和强默认答案。</p>
<h3>尝试二　同一位专家也可以随前文改变用力程度</h3>
<p>如果两个镇都选同一对专家，专家还需要知道这次应该强调哪些内容。我们让前文逐通道调节 16 个共享特征。常规路径不变。前缀只累计已经见过的输入。每层在原先缓存以外多留 20 个数。调节矩阵和专家输出从零开始。</p>
<div class="eq">z = Aᵀc　　sₜ = ∑ⱼ≤ₜ Mhⱼ / √t<br>专家输入 = z ⊙ (1 + tanh sₜ)</div>
<p>这是一次独立尝试。用另外 4 个世界开发，每族 6 档步长组合。随后在 16 个新世界比较。新增对照包括用当前词调节、前文加法、去掉调节、V 上做相同变化。下表按各自开发结果选步长。</p>''')
    z=frame('mod_results','test_mean')
    rows=[]
    for k,name in [('dense','Dense'),('read','普通可学 O'),('value','普通可学 V'),('vFixed','固定随机 V'),('preRank','同一前缀，不调节 O'),('preMul','前文乘法 O · 主候选'),('wordMul','当前词乘法 O'),('readMul','读完后乘法 O'),('preAdd','前文加法 O'),('vRank','低秩 V'),('vMul','前文乘法 V')]:
        x=one(z,method=k,primary=True)
        rows.append([name,f'{x.fast:g}',f'{x.mix_tail:.3f}',f'{x.end_tail:.3f}',pp(x.end_macro_acc),f'{int(round(x.attained*16))}/16'])
    table('第二批的独立确认|额外步长|混训后|常规续训后|例外正确率|曾连续达标',rows)
    d=frame('mod_results','paired')
    parts=[]
    for k,name in [('read','普通 O'),('preRank','相同前缀且无调节的 O'),('value','普通 V')]:
        a=one(d,rates='tuned',left='preMul',right=k,metric='end_tail')
        parts.append(f'比{name}的末步损失差为 {sg(a.delta)} nat，配对区间 {span(a)}，改善 {a.wins}/16')
    put('<p>前文乘法 O '+ '。'.join(parts)+'。</p>')
    put('''<p>两个独立实验各有自己的开发网格和确认样本。比较方法要在同一张表内完成。达标次数只说明模型曾经答对，末步才检验又看常规之后还记得多少。</p></section>''')

def places():
    sec('place','06','为什么只换 the 的专家，厨师就领错了东西？','合成自然语言 · 保持模型和输入不变')
    put('''<p>看这句英语。<i>In Finch, the cook visits the depot and receives the …</i> 模型熟悉的默认答案是 pan。芬奇镇厨师的例外是 violin。该例外混训出现过 16 次。</p>''')
    chart(8,'同一模型，同一句子。只把某一个位置 V 的专家编号和权重换成另一镇同一职业的取值。原来的词、输入内容和本层注意力概率全部保留。')
    put('''<p>如果专家只负责辨认城镇，换掉 Finch 位置应伤害最大。图里最敏感的却是后面的第一个 the。模型读到这个位置时，前面已经有城镇。这个普通词的位置能传递一份受城镇影响的内容。后续预测可以再从这里取用。</p>''')
    z=review('positions_s3_mean')
    u=z[(z.arm=='value')&z.tuned&(z.action=='town')&(z.slot>=0)].sort_values('delta',ascending=False)
    x=u.iloc[0]
    put(f'''<p>第一批 16 个世界，每个职业分别从其余 11 个镇取路由。换第一个 the，平均损失上升 2.373 nat。换城镇词只上升 0.300。第二批独立世界，平均伤害最大的词位是从 0 算起的第 {int(x.slot)} 位，增加 {x.delta:.3f} nat，{int(x.hurt)}/16 受损。</p>''')
    chart(7,'把逗号和 the 互换，再把城镇放到职业后面。图上每一项都是只换该词位的路由后，例外答案多出的损失。')
    put('''<p>12 个新世界用相同词表和三种语序。11 个的三个共同预热都达标。常规语序中，最敏感位置有 10/11 跟着 the。把 the 提前一格后，11/11 跟过来。城镇移到后面，10/11 跟着城镇走。剩下一个世界有一种语序只过了 427/450 题，略低于 95%，全样本复算也保留。</p>
<aside>我会把语义长尾定义在带条件的预测关系上。这个位置承担的功能，则由改变它后哪些预测受影响来判断。常用词位可以为很少见的例外服务。真正值得找的是<strong>关键条件已经可见、当前写入还能被以后读到</strong>的位置。</aside>
<p>更强的竞争解释是模型借用了模板固定位置。词序干预削弱了纯绝对位置的解释。它没有排除分词、句式与位置共同形成的捷径。后面会把这个检查移到网页里。</p></section>''')

def widget():
    d=json.loads((ROOT/'reviews/replay.json').read_text())
    assert len(d['examples'])==768 and d['chosen']==80
    put('''<div class="tools"><h3 style="margin-top:0">重放一个真实跑过的合成模型</h3>
<p class="sub">第二批，世界 14101。选项覆盖 12 个镇、16 个职业和 4 种措辞。每次只更改上方输入，实际读数来自同一个冻结模型。默认展示一条答对的例子。点“同镇的水手”看相同曝光次数下的失败。</p>
<div class="line"><button data-view="80">芬奇镇的木工</button><button data-view="84">同镇的水手</button><button data-view="48">戴尔镇的木工</button><button data-view="0">常规镇的木工</button></div><div class="line" style="margin-top:14px">''')
    dat=d['examples']
    for name,label,opts,sel in [('town','城镇',[dat[64*j]['town']for j in range(12)],5),('job','职业',[dat[4*j]['job']for j in range(16)],0),('word','措辞',['visits · receives','visits · collects','enters · receives','enters · collects　留出'],3)]:
        put(f'<label>{label}<select id="{name}">'+''.join(f'<option value="{i}" '+('selected'if sel==i else'')+f'>{val}</option>'for i,val in enumerate(opts))+'</select></label>')
    put('''</div><div id="example" aria-live="polite"></div><noscript>芬奇镇的木工应该拿 brush。调整一位 V 专家的倍率后，正确答案概率从 16.15% 提升到 54.53%。</noscript></div>
<style>.exampleRows{display:grid;grid-template-columns:minmax(135px,1fr) 3fr 92px minmax(110px,1fr);align-items:center;gap:12px;margin:9px auto;font-size:15px}
.exampleRows .col{display:block;height:13px;border-radius:3px;background:#e6efee}.exampleRows i{display:block;height:100%;border-radius:3px;background:#167b6a}
.exampleRows .fail{color:#a33f1a}.exampleRows .ok{color:#006e60;font-weight:650}.exampleRows .num{text-align:right}
#example .sentence{font-size:21px;line-height:1.5;margin:22px 0 10px}
@media(max-width:640px){.exampleRows{grid-template-columns:minmax(90px,1.4fr) 1fr 60px 78px;gap:6px;font-size:13px}.exampleRows .col{height:10px}}</style>''')
    put('<script>const D='+json.dumps(dat,separators=(',',':'))+r''';
function demo(){
 const cell=16*Number(at('town').value)+Number(at('job').value);
 const x=D[4*cell+Number(at('word').value)];
 let s='<p class="sentence">'+x.prefix+' <b style="color:#006e60">'+x.answer+'</b>.</p>';
 s+='<p class="sub">组合 '+cell+'　默认物品 '+x.default+'　混训出现 '+x.mixed+' 次　其中校准样本 '+x.calibration+' 次。';
 if(x.mixed_hit!==null)s+='三种训练措辞上，混训结束答对 '+x.mixed_hit+'/3，常规续训后答对 '+x.later_hit+'/3。';
 else s+='这条是常规组合。';
 s+='</p><div class="exampleRows sub"><span>推理方法</span><span>正确词概率</span><span class="num">概率</span><span>首选</span></div>';
 for(const [k,label] of [['plain2','原两位专家'],['plain1','只用第一位'],['local1','调一位专家'],['local2','调两位专家'],['whole','整张 V 调幅'],['packed','预合并一位']]){
    const [p,top,score]=x.by[k];
    s+='<div class="exampleRows"><span>'+label+'</span><span class="col"><i style="width:'+(p*100)+'%;background:'+(top===x.answer?'#117865':'#b24b26')+'"></i></span><span class="num">'+(100*p).toFixed(2)+'%</span><span class="'+(top===x.answer?'ok':'fail')+'">'+top+'</span></div>';
 }
 s+='<p class="sub" style="margin:17px 0 0">本世界三个倍率都由历史文本选到 2。绿色表示首选答对，棕色表示首选答错。最后一行与第三行是同一计算的两种写法。</p>';
 at('example').innerHTML=s;
 document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('on',Number(b.dataset.view)===cell&&x.form===3));
}
['town','job','word'].forEach(id=>at(id).addEventListener('change',demo));
for(let b of document.querySelectorAll('[data-view]'))b.addEventListener('click',()=>{
 const k=Number(b.dataset.view);at('town').value=Math.floor(k/16);at('job').value=k%16;at('word').value=3;demo();
});
demo();</script>''')
def recovery():
    sec('gain','07','答错之后，什么还能被找回来？','合成自然语言 · 后续诊断与设计')
    put('''<p>我们在训练完的模型上，把两位专家改成只读得分最高的一位。第一批例外损失从 1.994 降到 1.778。看上去挑第一名就够了。然而，单独第一位的输出幅度也变大了。把两位专家的幅度放到相同水平，损失又降到 1.603。单独第一位反向缩小，损失反而到 2.191。</p>
<aside><strong>这让我们换了问题。</strong> 在常规训练压过旧答案之后，有多少预测只需要把原有信号重新放大，就能恢复？</aside>
<h3>只让下一词元预测选一个数</h3>
<p>保存常规续训之前混训的头八批文本，共 512 句，7,168 个有效预测位置。冻结模型。依次试 0、0.5、0.75、1、1.125、1.25、1.5、2，选平均下词损失最低的一档。所有位置同权。选择时不给例外名单，也不给额外的答案标签。</p>
<div class="eq">新 V 输出 = 原共享 V 输出 + γ × 选中专家的修正</div>
<p>一个模型只选一个 γ。试八档要额外计算 57,344 个下词。推理时固定倍率。让模型挑倍率用到了原训练分布的样本，依然需要保存或重新取得这些文本。</p>''')
    widget()
    put('''<p>木工与水手在芬奇镇的例外各见过八次。这 512 句里两个都没有。前者对 brush 的概率，原双专家 15.20%，只取第一位 16.15%，再调幅 54.53%。后者对 needle 依次为 3.87%、4.04%、17.79%，第一名仍是 compass。连同共享 V 一起调，needle 才到 55.45%。<strong>相同的低曝光次数，无法单独决定要改哪一部分。</strong></p>
<h3>怎样排除刚刚把答案又看了一遍</h3>
<p>在每个世界里，挑出旧训练出现过、这 512 句完全没有的组合。再用第四种措辞提问。第一批有 526 项，第二批有 509 项。每项计入它自己的世界，先在世界内平均。</p>''')
    chart(9,'这两列的分母都排除了校准中出现过的组合。补训载入原训练优化器继续走。只调单专家与原双专家的差，包含“改变专家数”和“改变幅度”两步。请同时看第二行。')
    put('''<p>第二批 509 项里，有 190 项混训结束时三种训练措辞全对，后来全错。单专家重新校准，87 项恢复到三种全对。其余只能部分恢复或仍然答错。用同一批文本补训八步则恢复 72 项。</p>
<p>在新措辞上，单专家校准比补训八步多答对 4.62 个百分点，区间跨零。它的损失还高 0.034 nat。补训两遍后新措辞损失降到 1.415，优于校准的 1.581。正确率只看第一名，损失还反映模型对错答有多自信。当前结果不能声称校准优于补训。</p>
<h3>换一种解释，是否还能得到同样收益？</h3>''')
    chart(10,'各点均用同样的八档倍率与同一批训练文本选择。这里按全部 42 项、前三种措辞评分。与上一张的筛选和措辞不同。Dense 有独立训练，不能把两模型的差直接解释为路由贡献。')
    put('''<p>第二批的预先指定对照，是原单专家对校准单专家。例外正确率 51.69% 到 67.36%。损失低 0.508 nat，14/16 个世界改善，区间 [−0.646, −0.364]。常规损失 +0.00017，全体 −0.00055。通过这一项的判据。16 个世界里有 12 个挑到上界 2，尚未定位最优值。</p>
<p>整张 V 连同两位专家一起调，第二批例外正确率达到 71.58%。仅调专家之间的差别，正确率只有 50.69%。单独训练的 Dense 也能从 43.45% 到 62.35%。这把解释推向了内容写入的强度。条件选择本身的增益，还要另算。</p>''')
    x=review('external_means')
    rows=[]
    for a,label in [('value','可学 V'),('vFixed','固定随机 V')]:
        for k,n in [('default','原幅度'),('shared','沿用第一批 1.5'),('local','本模型校准')]:
            f=one(x,stage='confirm',arm=a,k=1,mode=k)
            rows.append([label,n,f'{f["tail"]:.3f}',pp(f.macro_acc,2),pp(f.new_acc,2)])
    table('只读第一位|倍率来源|例外损失|例外准确率|缓冲未覆盖 · 新措辞',rows,'事后探索。可学 V 和固定随机 V 的分支训练步长分别为 0.001、0.004。固定门读取隐藏状态，主干仍能适应它。')
    put('''<p>可学门和固定门在各自调优后相差 0.019 nat，区间 [−0.396, +0.364]。只有 6/16 个世界可学门更好。两者在四个开发世界有同档步长复核，确认世界缺少这组配对。第一批外推常数 1.5，仍能帮助可学 V，但比本地选择多损 0.104。没有达到 0.05 的替代门槛。</p>
<p>校准文本选错会造成明显损失。若只给最近的常规句，第二批单专家例外正确率只有 19.25%。本轮没有证明它能在完全不保存旧分布、缺乏代表性文本时自动保护长尾。</p>
<details><summary>把常用修正并回共享矩阵，只在少数位置算专家，可以吗？</summary>
<p>先用训练输入拟合一张矩阵 C，让 Cx 逼近原专家混合输出。共享层加 C，每位专家减 C。所有选中权重的和是 1，因此全部开启时严格等价。</p>
<div class="eq">Wx + ∑ₑ pₑ Dₑx = (W+C)x + ∑ₑ pₑ (Dₑ−C)x</div>
<p>训练侧算出“单独恢复这个位置的残差，预计会改变多少下词损失”，然后用当前输入拟合一个线性分数。推理只看分数。这里用的是预计变化绝对值，没有区分帮助和伤害。</p>
<p>第二批 V 约 49% 的位置调两位专家，损失 2.074，随机触发 2.136。只调用一位专家是 1.938。前者仅 1/16 个世界胜出。完全合并后校准为 1.559，比校准双专家 1.458 多 0.100。也没过 0.05 的替代门槛。硬阈值在部分运行里会随浮点舍入改变选择。</p></details></section>''')

def natural():
    sec('real','08','换回真实模型，哪些判断仍然成立？','Qwen3-0.6B-Base · 真实网页短训')
    put('''<p>每次只改第 19 层的一个原生投影。冻结其他权重，重算后续层。词表完整。按独立的 786,432 个训练侧词位计数。目标词元出现 1 到 19 次的归入低频，出现至少一千次的归入高频。零次另列。这无法告诉我们某条事实在原模型预训练时有多稀有。</p>
<h3>先让网页决定 X 该交给谁</h3>
<p>第一轮只在 O 上做完整分派。每条流训练 65,536 个下词。四流留出共 32,768 个。α 从一半开始。用下一批真实文本反馈前一步的分工，越能降低下批损失的方案得到越多份额。</p>
<div class="eq">下一批损失对 α 的局部导数 = ⟨下一批梯度, Δ专家 − Δ共享⟩</div>
<p>两份提案固定，只对这一步求导。下一批本来就要反传一次。保留上一步提案差即可复用这次梯度。用导数绝对值的移动平均作尺度，每步让 α 最多改变 0.02，并限制在 0 和 1 之间。短问答版用符号，每步最多 0.1。这是对训练规则的学习。路由器判断“这次叫谁”，α 判断“这一类映射怎么更新”。它们的作用分开测量。</p>''')
    chart(5,'数值越接近零，这一部分越多由共享层写入。四个定义各有独立的训练轨迹和四条数据流。')
    put('''<p>四定义的末步 α 平均约 0.197。自学比始终共享多损 0.000026 nat，等量专家多损 0.000105。方向虽一致，差距很小。此时 X 在梯度平方和中只占约 0.86%。</p>''')
    rows=[]
    ranks=frame('ntp_results','ranks_mean')
    for r in [8,32,85,171]:
        a,b,c=[one(ranks,r=r,method=k)for k in ['a0','equal','learn']]
        rows.append([str(r),pp(a.energy,2),sg(b.diff_all-a.diff_all,6),sg(c.diff_all-a.diff_all,6),sg(b.diff_rare-a.diff_rare,6)])
    table('每块取几对|共享方案的 X 占比|专家的全体损失差|自学的全体损失差|专家的低频损失差',rows,'同一批数据复查，F、E、S、T 等权。相对全共享 X 的损失差。增秩同时改变 H、X、Z 的范围。')
    put('''<p>把入选数量从 8 增到 171，X 占比提高约十倍，仍没有看到专家端反超。第一轮普通可学 O 从起点降低 0.03158 nat，固定随机降低 0.03123，Dense 的 AdamW 版降低 0.02562。将普通专家按平均门合并，仍保留 0.02933 的改善。相当多的收益不依赖每个词都选对不同专家。</p>
<h3>第二轮把步长调细，再比较方法</h3>
<p>新的 4 流开发与确认不交叉，也与第一轮互斥。21 种方案各试 5 档步长，按开发网页的全词元损失选一次。每条确认流训练 131,072 个下词。留出另 131,072 个，其中低频词 25,375 个。每个变体的损失变化都减去相同起点。</p>''')
    rows=[]
    d=frame('native_results','test_mean')
    for k,name in [('dense','Dense O'),('random','固定随机 O'),('read','普通可学 O'),('prefix','前缀门全矩阵 O'),('prefixCal','前缀门低秩 O · 预定'),('wordCal','再加当前位置调幅 O'),('mulCal','再加前缀调幅 O'),('plainCal','共享梯度基底 O'),('valueDense','Dense V'),('value','普通可学 V')]:
        a=one(d,arm=k)
        rows.append([name,f'{a.lr:g}',sg(a.d_all,6),sg(a.micro_rare,6),sg(a.d_common_eval,4),sg(a.d_tail_eval,4)])
    table('单块方案|基础步长|全部下词|低频词|高热度问答|低热度问答',rows,'单位 nat。负数为改善。低频按词位合并。两种问答各 32 个事实，每题两种顺序，分别取首词元。问答不参与网页短训。')
    put('''<p>原定方案 prefixCal 输给普通可学 O 0.003080 nat，输给 Dense O 0.000861，四流都输。合成任务上值得追查的 V，此处也落后于普通 O。下一步不应锁死一处注意力。</p>
<h3>真实网页里有一项值得单独追查</h3>
<p>在同一个低秩 O 上，<strong>让前文决定选谁，让当前词位决定写多少</strong>。它在 21 项中总体损失最低。它没有拿到所有指标的第一。用共享梯度作基底的 plainCal，低频词改善还略大。</p>
<ol><li>在本层读取之前，取当前位置已经过前面 19 层的上下文状态 h。当前词位能看见它之前的文字。它不是孤立的词表编号。</li>
<li>累计各位置的四个路由分数，除以当前长度的平方根。选两位专家。生成时只需保留四个累计数和长度。</li>
<li>保留原有 Q、K、V 读取。把各头拼接的输入 c 压到八个数。用 h 为这八项分别给一个 0 到 2 之间的倍率。</li>
<li>两位专家只接收调过强度的八个数，再把修正加到共享 O。训练以真实文本的下词损失为唯一目标。</li></ol>
<div class="eq">O 输出 = Wc + ∑ₑ pₑ Bₑ [(Aᵀ c) ⊙ (1 + tanh Mhₜ)]</div>
<p>这里的 A 从三组训练侧文本中，按跨组专家梯度偏差的一致性挑选，随后固定。语境累计分数负责选专家，M 只读当前的 h。与前面合成实验的主试验相比，这里秩为 8，A 固定，专家步长还按输入均方根配平。</p>
<aside class="warn"><b>保留候选，限制结论。</b> 相对普通可学 O，全部下词少损 0.002504 nat，按四流重抽区间 [−0.002902, −0.002101]。低频词少损约 0.00170。可是相对 Dense O，高热度问答多损 0.01382，超过保护线 0.01。相对原检查点，高低热度问答都恶化。当前证据不支持换掉基线。</aside>''')
    chart(11,'同一检查点，同一组方法。左侧越负越好。右侧每个点标明相对于普通可学 O 的变化。追加网页只复核冻结终点，不能扩充为八次独立训练。')
    n8()
    guard()
    put('''<h3>为什么不能直接说数据效率更高</h3>
<p>所选低秩方案的基础步长 0.00030 到达网格上界，普通 O 为 0.00015。有些方法学到的门集中，有些较均匀。前缀加当前位置调幅的最大平均门权重约 72.7%，普通 O 约 50.7%。负载没有强制相同。固定随机在两轮里都是重要对手。</p>
<p>这次实测覆盖一层的投影增量。发现基底、开发挑参和额外校准都耗费计算。只比较相同下词数后的损失，不能反推同质量节约了多少训练词元。还需要独立训练轨迹、共同质量目标和不退化的旧知识评价。</p></section>''')
def swap():
    put('''<h3>再看真实网页里的 the</h3>
<p>在 1,024 篇独立网页中，固定词元 279，即前面有空格的小写 the。按相同绝对位置从不同文档配成 307 对。每篇最多参与一次。固定本来的输入内容，仅在该处互换两边选中的专家与权重。两篇文章接下来是什么词没有参与筛选。</p>''')
    rows=[]
    u=frame('serve_results','swap_summary')
    for b in 'vo':
        q=one(u,block=b,metric='swap_next')
        m=one(u,block=b,metric='swap_later')
        p=one(u,block=b,metric='same_top')
        rows.append([b.upper(),pp(p.delta),sg(q.delta,6),f'[{sg(q.lo,6)}, {sg(q.hi,6)}]',sg(m.delta,6)])
    table('投影|第一名相同|下词损失差|按文档对重抽区间|再后八个词的平均差',rows,'每对两个方向先平均。直接交换只作冻结干预。因位置相同，绝对位置本身无法解释两者差异。')
    put('''<p>真实网页的增损区间都覆盖零。不能给 the 指定“携带城镇语义”的普遍功能。这批网页里，同一词元在不同上下文可能被分给不同专家，但交换它们的必要性仍未确立。</p>''')

def n8():
    put('''<p>在第二份 1,024 篇额外新网页上，原低秩加当前位置调幅比普通可学 O 少损 0.00285 nat。按流重抽区间为 [−0.00370, −0.00200]。四流同向。12,866 个低频目标少损 0.00137，三流同向。从未在计数集出现的 1,363 个目标反而多损 0.00012。中频目标的改善为 0.00401，超过低频。</p>
<h3>模型真的在用路由和调节吗？</h3>
<p>对同一批网页、相同训练终点，固定其他输入和权重。一次只换一种信息。在每组八篇里，把当前位置的调节量换成另一篇相同词位的量。另一次只交换选中的专家及权重。正确下词不参与交换。</p>''')
    d=review('word_panels')
    rows=[]
    for k,lab in [('roll_mod','互换当前位置的倍率'),('mean_mod','换成八篇同位置的平均倍率'),('no_mod','把八个倍率都设为 1'),('roll_gate','只互换选路'),('uniform','四位专家等权'),('skip','关闭全部条件修正')]:
        a=one(d,arm=k,panel='all')
        b=one(d,arm=k,panel='rare')
        rows.append([lab,sg(a.micro_cost,6),sg(b.micro_cost,6),str(a.better)+'/4'])
    table('冻结干预|全体损失增加|低频损失增加|全体损失增加的流',rows,'均相对同一调幅模型正常计算。替换成平均倍率、四位等权和交换都仅用于诊断。')
    put('''<p>抹掉幅度同时改变平均强度与上下文差异。交换倍率保留同一批、同一词位的幅度分布，损失仍然上升。交换选路也伤害预测。两者都提供了有用的上下文信息。它们的影响有交互，不能相加分摊“贡献百分比”。</p>
<details><summary>这个方案具体拆在了哪里？</summary>
<p>实际改动在 O 矩阵。原矩阵 1,024 × 2,048，共 2,097,152 个元素。额外存 A 的 16,384 个数，四张 B 共 32,768 个，通道调节 8,192 个，路由 4,096 个。合计 2,158,592 个，约为同层 Dense O 的 1.029 倍。普通完整四专家 O 含原矩阵与门需要 10,493,952 个。这个比例只适用于单个投影。</p>
<p>部署时每个位置另作一次低秩读取 16,384 次乘加、两位专家共 16,384 次、调幅和路由共 12,288 次。合计约 45,056 次额外矩阵乘加。没有算归一化、非线性、访存和分发。训练参照实现仍可并行形成所有专家的小矩阵结果，再乘稀疏权重，没有把理论稀疏乘加当作训练时间。</p>
<p>前缀门的概率要依靠当前位置前面所有分数。增量生成每层、每条序列保存四个浮点数与长度。新请求和重新排序时需对应地重置、重排。当前代码验证同步等长批次，未验证服务端动态加入请求、量化和多机调度。</p></details>''')
def cost():
    sec('cost','09','哪些计算可以合并，哪些位置还得调用专家？','冻结真实模型 · 新网页与部署实测')
    swap()
    put('''<h3>第一种取舍　让大约一半的位置调用两位专家</h3>
<p>使用第七节的拟合矩阵。先完成可以预先合并的计算，再让评分较高的位置加上两位专家剩下的差值。每流取真实训练开头 256 篇拟合。选倍率另用 64 篇。最后仍在 65,536 个网页下词上比较。</p>''')
    d=frame('serve_results','means')
    rows=[]
    for b in 'vo':
        for k,n in [('top1','原单专家'),('rand50','同数量随机位置'),('fit50','按损失敏感度'),('merge','直接完全合并'),('mergecal','合并后再校准'),('cal1','单专家校准'),('cal2','双专家校准')]:
            x=one(d,block=b,mode=k)
            rows.append([b.upper()+'　'+n,f'{x.expert_count:.3f}',sg(x.full_all,6),sg(x.micro_rare_over_full,6),sg(x.full_common_eval,5),sg(x.full_tail_eval,5)])
    table('部署方式|每位置专家数|全体|低频|高热度问答|低热度问答',rows,'各自减去同一投影的原 Top-2 损失。低频按全部位置合并。高低热度问答沿用同批旧材料。同数量随机只作事后参照。')
    put('''<p>按敏感度触发，V 为 49.13%，O 为 50.89%。两块在四流都优于原始单专家。两块都满足预先定的相对损伤上限。低频最多允许多损 0.005，全部 0.001，热度问答各 0.01。比较对象限原 Top-2。</p>
<p>还要比较更便宜的选择。V 直接合并超出 0.001。合并再校准只多损 0.000632，低频与问答也过线，可以完全不调用专家。O 的同一做法多损 0.001426，超出上限。按敏感度触发仍要判断、搬运、分发，实际投影时间没有随调用次数减半。</p>
<p>真实网页单专家 V 四流的倍率为 0.5、0.75、0.75、1。O 为 0.5、0.75、1、0.75。和合成任务常选 2 形成了清楚的边界。网页短训没有人为安排常规恢复期，不能照抄合成倍率。</p>
<h3>第二种取舍　把确定的单专家修正离线并入投影</h3>
<div class="eq">Eₑ = W + γ Dₑ　　选中 e 时，计算 Eₑ x</div>
<p>每个位置只乘一张完整矩阵。需要保存四张候选矩阵和门。V 各位置在写缓存之前选。O 用读完的内容选。两块各复算 65,536 个目标。最大逐词损失差 0.000053，首选专家零变化。缓存复核中首选词未改变。</p>''')
    p=review('packed_summary')
    rows=[]
    for b in 'vo':
        for h in [1,8]:
            f=lambda k:one(p,block=b,batch=h,mode=k)
            x=f('pack')
            rows.append([b.upper(),str(h),f"{f('dense').sequence_ms:.2f}",f"{f('cal1').sequence_ms:.2f}",f'{x.sequence_ms:.2f}',pp(x.sequence_ms_cal1-1,2),pp(x.sequence_ms_dense-1,2)])
    table('投影|批量|Dense|分开算单专家|预合并|对分开算|对 Dense',rows,'单位 ms。56 词元预填，实际逐词使用 KV 缓存走 8 步。固定输入、含词表投影，28 层。每卡 5 轮取中位数，再取四卡中位。比例先在卡内算。')
    put('''<p>相同权重的两种实现可以直接比较。预合并比逐项算少用约 3% 至 4% 的时间，仍略慢于 Dense。这里的 Dense 是独立训练的质量对手。没有把预合并解释成无成本专家。</p>
<h3>第三种取舍　把低秩 O 的新方案放回 28 层</h3>''')
    wt=review('word_timing')
    rows=[]
    for k,name in [('dense','Dense O'),('read','普通路由 O'),('prefix','前缀门全矩阵 O'),('prefixCal','前缀门低秩 O'),('wordCal','前缀选路＋当前位置调幅 O')]:
        f=lambda h:one(wt,arm=k,batch=h)
        x=f(1);y=f(8)
        rows.append([name,f'{x.pre_ms:.2f}',f'{x.step_ms:.2f}',f'{x.seq_ms:.2f}',f'{y.seq_ms:.2f}',pp(y.seq_ms_dense-1,2)])
    table('方案|预填 · 批量 1|单步 · 批量 1|总计 · 批量 1|总计 · 批量 8|批量 8 对 Dense',rows,'同一硬件上的第二组独立计时，单位 ms。比较限本组。批量 8 是整批用时。')
    put('''<p>当前词位调幅的 O 方案逐词缓存和整段前向对齐。此项核对覆盖 512 个位置，无首选词或专家序列变化。真实全链路在这里比普通可学 O 略快，比 Dense 多约 2.6% 至 2.7%。普通路由和低秩路由用的稀疏算子不同。FP32、短前缀、单机的读数不代表实际服务吞吐。</p><p>复核包里的挂载接口另走了一次原生 Qwen3 推理。用第一条流已有的 64 个位置，整段和增量的首选词一致。对照四卡归档逐词损失，最大差 0.0000283 nat。退出后恢复原投影。</p></section>''')

def guard():
    put('''<h3>最后一步　保住旧问答到底需要调几处？</h3>
<p>刚才的新模型在网页上变好，在旧题上退步。退步会不会来自共享矩阵也在持续变化？保留最初的 O。把新增的共享改动和条件改动分成两项，分别试着关掉。整套模型不用重训。</p>
<div class="eq">输出 = 原 O 的输出 + s × 新增共享输出 + r × 专家修正</div>
<p>先读前三行。只给新增共享部分，网页有改善，旧题平均更差。只给专家改动，网页和两类旧题都平均更好。两部分都给，网页改善最大，旧题再度受损。两个小损失差不能相加。初始基座始终在。</p>''')
    g=review('guard_means')
    rows=[]
    for arm,k,lab in [('wordCal','shared','只保留新增的共享部分'),('wordCal','expert','只保留专家修正'),('wordCal','full','两个增量全部保留'),('wordCal','tied_web','纯网页选一个倍率'),('wordCal','split_web','纯网页选两个倍率'),('wordCal','tied_guard','带旧题保护，统一调'),('wordCal','split_guard','带旧题保护，分开调'),('read','split_guard','普通可学 O，分开调'),('prefix','split_guard','前缀全矩阵 O，分开调'),('dense','tied_guard','Dense O，统一调')]:
        x=one(g,arm=arm,mode=k)
        rows.append([lab,sg(x.web,6),sg(x.d_rare,6),sg(x.common,5),sg(x['tail'],5),str(x.streams_guard)+'/4'])
    table('同一候选的冻结对照与基线|全部网页|低频词|高热度问答|低热度问答|两类均过线',rows,'各自减去未改动基座。2,048 篇网页共 131,072 个下词，低频 25,436。高低热度各 80 个事实。每题两种证据顺序。')
    put('''<p>选择倍率时只看开发集。统一调，试 25 个等距点。分开调，各有 0、⅛、¼、½ 和 1 五档，合计也试 25 对。第一种选法只看开发网页。第二种先排除损害旧题的参数，再看网页。每类另用 80 个开发事实，允许各自平均多损 0.01 nat。最终推理不再需要旧题。</p>''')
    chart(12,'看前两行的绿色条。独立缩放保留了更多专家修正。这两行决定了均值。最后两行反向，差距小但保留原符号。')
    put('''<p>同样带旧题保护，分开调比统一调平均少损 0.005107 nat。四流配对区间 [−0.011258, +0.000346]。低频词合并少损 0.004849。两种做法都在四条流保住旧题。<b>分开调只赢了 2/4 条流，没有达到预定的 3/4。</b>在纯网页选参时，分开调平均还多损 0.000300。</p>
<p>对比其他架构，分开调的候选比同样分开调的普通 O 平均少损 0.00789，四流同向。只比较两种校准时，证据明显弱了。现在可以优先研究候选结构。暂时不用把两个独立倍率做成方法的必要条件。</p>
<details><summary>保护线测到了什么？</summary>
<p>正式旧题评估和选择倍率的题按段落分开。每类固定四个关系，每个关系十组段落。每组两个事实、双顺序，共用四条流。分开缩放后，按材料组在关系内重抽，高热度变化区间 [−0.04932, +0.00285]，低热度 [−0.06304, −0.01201]。区间只描述给定四条流时的题目差异。</p>
<p>部分评价题之前已用于别的诊断。这批网页未参与上述网页短训和选参。训练终点仍然只有四个。这里的老题保护使用了开发问答标签。纯文本方案只有两条流达标，不能宣称已经由预训练自动学会保护。</p>
<p>关掉一项时，另一项保持联合训练后的数值。模型可能在训练时已发生补偿。这里关闭的是整份新增 O，和第三节只换 X 的更新归属不同。</p></details>''')

def check():
    sec('check','10','下一次训练要排除哪种解释？','审核与研究判断')
    put('''<p><strong>我建议先复核条件写入，暂不扩大模型。</strong>网页上有一条能运行的线索。前缀决定选谁，当前词位决定用多大力。最强的竞争解释是，同样的低秩和调幅配普通门，甚至取消专家，也能得到相同结果。</p>
<h3>下一项实验只追一个问题</h3>
<p>在相同的 O 上，先让所有候选获得同一份八维读取、同样的更新尺度和同样的调参机会。比较三个选路方案，分别用前文累计、当前位置、恒定的共同输出。每种各有开、关当前位置调幅两版。再保留完整 Dense O 和普通 Top-2。恒定输出一版可折成一张矩阵，同时报告有效参数量下降。</p>
<p>先用独立训练流和没有看过的新材料。提前固定语言、关系、例外改写和质量门槛。按同样的有效下词数分叉。开发侧给所有方法同档的步长预算，覆盖当前最优边界外一档。先盲评纯文本训练，再给相同数量的旧题做一次统一缩放。分别记真实训练量和额外校准量。</p>
<p>只有当前调幅有收益，就保留调幅并去掉多余的门。若固定输出同样好，停止以专家分工解释收益。若前缀门和当前调幅的组合在新流、新关系、旧题保护与同质量训练词元上同时领先，再扩大层数。现在直接做多层训练，代价更大，也更难知道是哪一步改变了结果。</p>
<h3>提交下一轮前，逐项审核</h3>''')
    table('要核对的事|本轮证据|哪一种结果会改变行动',[
      ['公共的对象','词元频率、组合次数、方向强度、跨组实测帮助分别记。','控制空白或词元后差异消失，就先查格式。'],
      ['改变的计算','Q 和 K 改匹配。V 改证据送出的内容。O 改读完后的写回。','若正确证据没有被选中，回到 Q、K 做同题干预。'],
      ['更新是否真的等量','拼接更新量相等不保证接收位置等量。路由有重叠。','缩步复现保护时，优先采用简单步长。'],
      ['对照是否同样强','原本看好的两项合成方法和网页主候选都没获胜。候选从 21 种里发现。','用从未训练过的新流固定复核。跟每个样本同预算的调幅对照比。'],
      ['保留了什么知识','交换证据、跳过写入和不在校准集的旧题给出不同答案。','若只改善已见模板，停止推断知识泛化。补完整答案和闭卷题。'],
      ['代价和数据泄漏','常规恢复、校准集、路由状态、额外投影均入账。低热度来自外部代理。','推理只许读前缀。若没有同质量收益或真实时间优势，暂缓上线。']
    ],'',False)
    put('''<h3>哪些是前人的方法，哪一步仍可贡献？</h3>
<p><a href="https://proceedings.mlr.press/v306/huang26i.html">SD-MoE</a> 提供了前馈专家中的梯度分派参照。<a href="https://arxiv.org/abs/2404.19245">HydraLoRA</a> 已采用共同输入矩阵和多个输出矩阵。<a href="https://aclanthology.org/2022.emnlp-main.278/">Mixture of Attention Heads</a> 已研究如何选择注意力计算。单独提出这些结构不足以成为本工作的贡献。</p>
<p>根据条件缩放特征在 <a href="https://arxiv.org/abs/1709.07871">FiLM</a> 等工作中有先例。<a href="https://arxiv.org/abs/2505.06708">Gated Attention</a> 研究了对注意力输出加门。下一批损失如何调整上一步超参数，可对照 <a href="https://arxiv.org/abs/1703.04782">Hypergradient Descent</a>。本次只对更新归属做了一步近似。</p>
<p>值得独立检验的是三者的联系。大部分线索可以重复用。选择专家和决定输出强度可能需要不同长度的上下文。训练后遗忘还可能有一部分来自两条路径的相对强度改变。三句话是可被推翻的研究假设。尚无首创性或大模型普适性结论。</p>
<details><summary>证据强度、运行与失败记录</summary>
<p>主对比在结果前写定。后续方法和筛选基于已见结果推进。配对区间是探索性重抽，未作多重比较校正。报告的独立单位是世界、训练流、文档对或材料组。四个种子无法给出稳定总体置信度。观察到的损失差没有换算为大模型训练加速。</p>
<p>本次使用单机四张 RTX 5090 Reserved。共八次提交。七次正常结束。一次作业末期有一个进程误把浮点下溢的零权重判为失败。保留已核验的 75 个终点。按原数据和选参补足 9 个。失败过程和完整终点分别保存。其余方法及冻结诊断的 CPU 结果单列。</p>
<p>共核对 3,304 条训练分支的元数据与训练观测，其中 150 个终点抽样加载。这包括开发、次要控制与复用流的短训。不可当作 3,304 个独立实验。表包的 matrix.csv 列明 120 个组合与未测状态。部署核验固定批长，未验证动态服务。</p></details>
<aside><b>建议保留</b>　公共读取、当前位置的低成本写回调节、同题跳过写入的对照。<br><b>暂缓</b>　把公共输入到其他输出全部交给专家，把高能方向当作公共语义，把任一倍率或选路结果推到整网。</aside></section>
</main><footer>研究判断为本轮实验提出的建议。最终方法取舍由研究者决定。　<a href="#top">回到开头 ↑</a><br>2026 年 12 月 15 日　·　研究问题 12 / E01　·　图表、切换示例与实测数据可离线读取。</footer></body></html>''')

if __name__=='__main__':
    for f in [head,intro,definitions,who,motion,trial,places,recovery,natural,cost,check]:
        f()
    OUT.write_text('\n'.join(page),encoding='utf-8')
    print(OUT,len(page),OUT.stat().st_size)
