"""Assemble the offline H16 teaching report. The underlying measurements are immutable."""
from charts16 import *
import subprocess, re, urllib.parse
C=Path(os.environ['EV_CODE']);O=Path(os.environ['EV_OUT'])
ROOT=Path.cwd()
R=ROOT/'.research/runtime/1222_loop_evidence';R.mkdir(parents=True,exist_ok=True)
M=D.parent/'meeting_report';M.mkdir(parents=True,exist_ok=True)
LOG=L/'log.md'; H=L.parent.parent/'problem_anchors/10_loop_mechanisms/H16_loop_evidence/anchor_cn.md'
OLD=ROOT/'daily_research_reports/1221'
W=O.parent/'1220_pair/d384/src'
V=ROOT/'Projects/small_model/users/HengjieCao/code/loop'
BASE='base-15259';LATE='base-30518';NOM='nomix-30518'
def anchor(label,dest):
    if str(dest).startswith(('https://','#')):
        url=str(dest)
    else:
        name,mark,frag=str(dest).partition('#')
        path=Path(name)
        assert path.exists(),path
        url=urllib.parse.quote(os.path.relpath(path,D),safe='/.-_')+mark+frag
    return '<a href="'+esc(url)+'">'+label+'</a>'
def refs(*items):
    return '<p class="refs">'+ '　·　'.join(anchor(s,p) for s,p in items)+'</p>'
def src(stem,code,plan='protocol',case=BASE,extras=()):
    return refs(('测前约定',L/(plan+'.md')),('干预代码',C/(code+'.py')),('效应与区间',L/(case+'_'+stem+'.csv')),('原始数组',O/(case+'_'+stem+'.npz')),*extras)
def tag(s):return '<span class="tag">'+esc(s)+'</span>'
def flag(s,c='ok'):return '<span class="flag '+c+'">'+s+'</span>'
def block(head,text,c=''):
    return '<aside class="call '+c+'"><b>'+head+'</b><p>'+text+'</p></aside>'
def tbl(headers,items,caption='',style=''):
    v='<div class="scroll data '+style+'" tabindex="0"><table>'
    if caption:v+='<caption>'+caption+'</caption>'
    v+='<thead><tr>'+''.join('<th scope="col">'+str(h)+'</th>' for h in headers)+'</tr></thead><tbody>'
    for r in items:
        assert len(r)==len(headers)
        v+='<tr><th scope="row">'+str(r[0])+'</th>'+''.join('<td>'+str(t)+'</td>' for t in r[1:])+'</tr>'
    return v+'</tbody></table></div>'
def detail(title,content):
    return '<details><summary>'+title+'</summary><div>'+content+'</div></details>'
def unit(i,h,intro):
    return '<section id="'+i+'"><div class="kicker">'+intro+'</div><h2>'+h+'</h2>'
def graph(name,cue,source,legend='实测'):
    img=(D/(name+'.svg')).read_text()
    return '<figure id="fig-'+name+'"><figcaption><em>'+legend+'</em> '+cue+'</figcaption><div tabindex="0" class="scroll picture">'+img+'</div>'+refs(('SVG',D/(name+'.svg')),('PNG',D/(name+'.png')),('图源数据' if legend!='结构图' else '结构依据',source),('绘图脚本',C/'charts16.py'))+'</figure>'
def expr(a,b,c,d):
    return '<dl class="plan">'+''.join('<dt>'+q+'</dt><dd>'+s+'</dd>' for q,s in [('问题',a),('假设',b),('竞争解释',c),('反证条件',d)])+'</dl>'
def kvset(name,keys,p=5,case=BASE,factor=1):
    return [[s,ci(name,k,case,p,factor)] for s,k in keys]
def sel(name,items):
    return '<label>'+name[0]+'<select id="'+name[1]+'">'+''.join('<option value="'+str(k)+'">'+str(v)+'</option>' for k,v in items)+'</select></label>'
def note(s):return '<p class="quiet">'+s+'</p>'
def cbody(s):return '<p>'+s+'</p>'
def meta(file):return str(file.relative_to(ROOT)) if file.is_relative_to(ROOT) else str(file)
names_zh={'prize':'prize · 首条主样本','husbands':'husbands · 回退后概率更高','this':'this · 首条严格复核','Davies':'Davies · 姓氏再出现','baker':'baker · 职业二选一','coach':'coach · 分差与概率相反'}
cases={'Davies':'自然网页。前文只有一处同词。前 128 词的索引 122 曾写入 Davies。现在的输入截至索引 151 的 Mr。完整 L8 把正确词推到第一。','prize':'主网页首例。重读让 prize 胜过 award。只退回 prize 本身的权重，它仍第一。目标在截取的最后一位，严格字界子集排除了这条。','husbands':'严格主样本。把这个词的权重退回，正确概率反而提高。交换它与错位词的内容，第一名才改变。','this':'另一批首个严格选中例。词权重回退后从第一降至第二。它展示的是词元预测，无法用来论证实体绑定。','baker':'人造动作题。只比较 baker 与 priest。B 到 A 分差翻正，完整模型全词表仍排第 40。','coach':'人造动作题。只比较 coach 与 captain。加专家后分差翻正，coach 自身的绝对概率反而下降。'}
acts={'A':'A · 全部保留','B':'B · 复用 L7 两路读出','C':'C · 去掉 L8 专家','D':'D · 复用读出且去专家','E':'E · 跳过 L8','use7mass':'只退回目标词权重','add8mass':'只更新目标词权重','swap':'错换目标位置的两路值','swapF':'只错换融合值 F','swapv0':'只错换直读值 V0'}
def casepanel():
    return '''<div class="lab" id="case"><h3>切换已测样本与干预</h3><div class="controls">'''+sel(('样本','word'),[(k,names_zh[k]) for k in cases])+sel(('历史缓存','cache'),[('native','原值'),('solve','保存 K 并重建 F7'),('writer','保存写入输入并重算')])+'''</div>
    <p id="sampleIntro">选择样本和缓存，查看逐词干预的原始结果。</p>
    <blockquote id="inputText" lang="en">… Nick Davies … Mr ____</blockquote>
    <div id="sampleScores" aria-live="polite"></div><p class="quiet">这里显示已测的数值。操作只改最后待预测的位置。排名越小越好，分差为正确词减固定竞争词。正文和受控题使用不同的竞争词规则。</p></div>'''
p=[];add=p.append
add('''<header id="top"><div class="eyebrow"><span>H16</span> 机制研究　/　恒杰 V7 Base　/　冻结验证</div>
<h1>共享同一份 KV 后，<br>再算一轮增加了什么？</h1>
<p class="lead">L8 能把已保存的逐词证据重新组合，写进当前词的状态。最后一层即使沿用原来的更新，也能从这份状态里读到更强的答案倾向。这个效果能在职业线索上复现。模型能否由此形成新的关系，仍然未决。</p>
<p class="stamp">北京时间 2026 年 12 月 22 日　·　主模型 d384，第 15,259 步　·　第二次读数来自同一训练的第 30,518 步</p></header>''')
add('<nav aria-label="章节">' + ''.join(anchor(a,'#'+i) for i,a in [('answers','八问'),('story','真实改答'),('machine','架构'),('baseline','残差'),('stored','重建'),('question','换问题'),('process','加工'),('state','状态传递'),('tm','TokMix'),('decision','设计'),('speech','口述稿'),('audit','复查')])+'</nav>')
add(unit('answers','先给组会的八个答案','01　/　先读这里'))
answers=[
('额外一次循环增加什么？','在这个模型的 L8，增加了按当前状态重新配比的读出，以及这次读出经过门、投影和专家后的状态。动作题上，重读让正确职业相对竞争职业的分差平均增加 <b>0.369</b> 个 logit。','state'),
('什么早已存在？','姓氏已经在历史词位里。即使上一轮，八个头都已给它一定权重。在动作题上，L7 也能被外接读出器读对 259/384。能提取不等于已经用于正常预测。','story'),
('重读和加工各做什么？','重读改变了哪些位置贡献多少。加工还会改变当前状态和 L9 的反应。网页上复用两路读出、去掉 L8 专家、整轮跳过的平均增损依次是 <b>0.021、0.189、0.489</b> nat。这三项有交互。','process'),
('什么可以复用？','L7–L9 已共享记忆。用每个词保存的 K4、F4、K7 和 V0 可以近似重建 F7。最长输入 1,024 词元时，全体历史替换的平均增损为 <b>0.000230</b> nat。','stored'),
('什么仍须保留？','需要保持词位与内容的对应，并保留足以表示晚层状态的信息。给一块词只加同一修正仍有损失。用旧输入代替当前输入也明显伤害预测。不能据此说每个维度都必要。','baseline'),
('如何理解导师的粒度直觉？','看模型在多大范围内区分证据。换问题时，L8 更明显地改变一整条事实占多少，L9 对事实内部词位的分配也有作用。材料不足以支持普适的由粗到细顺序。','question'),
('可以请恒杰做什么选择？','先保留末次写入和末段加工，把需要长期保存的副本与需要重新读取的计算分开。优先比较相同词位的不同缓存表示。不要把一份共享缓存按三层重复计费。','decision'),
('最重要的未决项？','模型能否在不同人和不同事实之间形成可靠的新绑定？两个人物交换职业以后，动作题只有 <b>22/192</b> 对能在两种版本都答对。当前题组不能裁定新关系。','behavior')]
add('<ol class="answers">'+''.join('<li><div><b>'+anchor(q,'#'+where)+'</b><p>'+txt+'</p></div></li>' for q,txt,where in answers)+'</ol>')
add(block('先记住这一点','一份内容能从别处找回来，仍可能每次都要按当前问题读取。<b>是否保存副本、是否重新读取、是否继续加工</b>是三个独立的架构选择。'))
add(refs(('30 秒与 3 分钟口述','#speech'),('简版 Markdown',M/'loop_evidence.md'),('逐项记录',LOG),('代码和复算',L/'README.md')))
add('</section>')
add(unit('story','同一个姓氏，为什么第二次能答对？','02　/　从一条预测开始'))
add('''<p>一篇真实网页先写了 <strong lang="en">Nick Davies</strong>。经过一小段对人物的介绍，文本写到 <strong lang="en">Mr ____</strong>。模型现在只看到 Mr。原文下一个词元是带前导空格的 Davies。它在 8 个头的平均权重从 L7 的 6.12% 变成 L8 的 12.42%。这两个数是注意力权重，模型输出这个词的概率需要看最后的词表。我们截去了答案和后文，用真实的历史缓存重新解码。</p>''')
add(graph('overview','先沿左侧找到姓氏，再看中间两次读取，最后看右侧谁排第一。浅绿条再改一次缓存，检查能否保留这次改答。',L/'base-15259_case.csv','实测与路径'))
add(expr('只改前文这个位置，完整读出还会把姓氏排第一吗？','若该位置的重新加权参与了改答，退回旧权重会削弱正确词。','整轮只提高整体置信度。也可能推动改答的是别处的内容。','等量扰动别处同样伤害预测，或回退这个位置时预测不变。'))
add('''<p>在每个头里，只把位置 122 占的注意力份额改回 L7 的份额。其余位置维持 L8 的相对比例，让总和仍为一。L8 的输出门、专家和 L9 照常算。下表的分差统一取 Davies 减句点，句点是 E 条件下最强竞争词。</p>''')
add(graph('davies','左图看每个头的权重，右图看改变一个条件以后预测是否翻转。第 4、5 行分别检验必要性和充分性。',L/'base-15259_case_heads.csv','单例'))
add('''<p>完整 L8 的分差为 <b>+0.536</b>。退回这个词的份额后变为 <b>−0.175</b>，Davies 降至第二名，第一名改成句点。对同块另一个间隔 16 词元的位置做同幅写回扰动，分差仍为 <b>+0.488</b>。反过来，在 L7 旧读上只给姓氏恢复新份额，分差仍是 <b>−0.081</b>。这一个位置在该对照里很重要，单改它还不够。</p>
<p>把目标和错位词的值互换，仍沿用原来的权重，真词概率从 21.29% 降到 2.68%。只错换融合值中的初始值贡献时为 3.05%，只错换融合值中的 V7 贡献时为 20.53%。这里的新作用可以来自重新使用很早的词元证据。该现象不代表每个词都依赖这一来源。</p>''')
add(casepanel())
add(refs(('样本位置',L/'base-15259_case_meta.csv'),('增量重放的 150 行结果',L/'base-15259_case.csv'),('代码',C/'case16.py'),('选例规则',L/'cases.md'),('原始网页诊断',O/'base-15259_repeat_hold.npz')))
add('<h3>这条改答有多常见？</h3>')
add('''<p>事后筛出这样的英文目标词。它在历史中恰好出现一次，最近段未再出现。因为用了真词定位，这项诊断不能做在线策略。另一批更严格地排除可能断在半个词的位置，得到 839 篇、2,077 个目标。</p>''')
rep=[]
for key,lab in [('repeat_web','主网页'),('repeat_hold','另一批网页')]:
    for strict,ps in [('','普通字界'),('strict_','严格字界')]:
        r=rec(key,strict+'ce_use7mass');g=int(r['targets'])
        rep.append([lab+' · '+ps,f"{r['groups']} / {g:,}",ci(key,strict+'ce_use7mass'),ci(key,strict+'ce_vs_shiftEq'),f"{round(metric(key,strict+'corrected_use7mass')[0]*g)} / {round(metric(key,strict+'spoiled_use7mass')[0]*g)}"])
add(tbl(['筛选','文章 / 目标','退回的增损','比同幅错位多损失','恢复后纠正 / 损害'],rep,'单位为 nat/目标。按文章重抽后取损失和除以目标数。区间为逐项 95% 区间。'))
add('''<p>在这 2,077 个严格目标里，仅 <b>7 个</b>满足完整预测正确、E 与 B 均错、退回该词也错、等幅错位仍正确。把五项的对错全部反过来有 5 个。按顺序首个是 this，Davies 是第二个，因便于解释而选中。单看退回该词后再恢复的结果，纠正 14 个，损害 16 个。<b>平均真词损失改善，不保证第一名净增。</b></p>
<p>主网页预先指定的首例 prize 在回退后仍第一。更严格的 husbands 回退后从 11.77% 升到 13.16%。这些反例限制了我们的说法。可观察到的是某些重读确实改变了证据利用，还没有一个事前识别这些词的规则。</p>''')
add(src('repeat_web','target','p4_bridge',extras=(('复核批',L/'base-15259_repeat_hold.csv'),('统计',C/'target_stats.py'))))
add('</section>')


add(unit('machine','共用的是记忆，下一步仍能改变读法','03　/　从源码读到公式'))
add('''<p>以预测 Mr 后一个词为例。<strong>L</strong> 是展开后的计算层。L8 比 L7 多走一步。在这个模型里，阶段 C 用同一组主体投影算了 L7、L8、L9 三次，某些门和归一化仍各自独立。因此这里的 Loop 指一次展开计算。本文没有训练三个不同深度的模型，也没有把中途接输出头当作独立推理模型。</p>''')
add(graph('model','沿横向看 K 的下标。只有五次真正写入。下方左图沿深度融合，右图沿历史位置读取。',V/'v7_arch.py#L121','结构图'))
add('''<p>本地长训配置为宽度 384、8 个查询头、4 个 KV 头，每头 128 维。两个查询头共用一个 KV 头。序列上限 1,024。L0 用独立注意力，只有 V0，注意力分数带 12 的软截幅。L1–3、L4–6、L7–9 分成 A、B、C 三组。L4、L7、L9 看全部因果历史，其余只看含当前词的最近 256 个位置。<b>短文 160 词和语义题 137 词内，末三层可见域完全相同。</b>长文上直接比较不同窗口会把可见性变化带进来。</p>
<p>标成 V7 的架构版本与写在 L7 的原始值 §V_7§ 是两件事。当训练代码名还写着 d640 时，也以实际配置和权重形状为准。V6 在 L6 做末次写入，V7 Base 改在 L7。此处 stride 为 1，未做 U-Net 中段变短。辅助早退、降秩投影和额外词组查表都关闭。</p>''')
add(refs(('V7 真实前向',V/'v7_arch.py#L99'),('V6 投影与融合',V/'train_d3_v6_ceiling.py#L210'),('训练配置',W.parent/'run_base/config.json'),('权重摘要',L/'weights.csv'),('V7 默认宽度及变体',V/'v7_arch.py#L18')))
add(graph('unroll','同一份记忆接到三次计算。纵向看一次更新，横向看上一轮留下的状态怎样影响下一轮。图中乘号表示查询和相应键点积后再归一化。',W/'v7_arch.py#L121','结构图'))
add(tbl(['对象','哪些参数共享','每次实际变化的量'],[
['Attention','L0 单独。组内共享 Q、K、V、输出投影、Q/K 头归一化和低秩输出门。','两处输入 RMSNorm、每头查询尺度、两路门和 V0 通道系数按步设置。Q 每层重算。'],
['KV 写入','同组有共同的投影，但仅写入层调用 K/V 投影。','每个写入点另有融合门。L8 和 L9 不更新 K7 与 F7。'],
['TokMix','同词位的历史来源同时可供本轮两处混合。','Attention 与 FFN 侧各有独立的方向、来源偏置和增益，按步取参数。'],
['专家','A、B、C 各一套共享专家，L0 也用 A。另有全局共用的 224 个路由专家。','每步各有路由线性层和共享专家门。每个词位选择 3 个路由专家。均衡偏置跨步共享。'],
['输出','直接路和融合路各有一套跨步复用的输出归一化。最终词表头和词嵌入权重共享。','L9 完成后，最终 RMSNorm 加词表线性变换，给出 50,304 个分数。']
],style='words'))
add('<h3>一步里实际算了哪几件事</h3>')
add(r'''<p><b>第一步，取得本轮的输入。</b> §x_t§ 表示第 t 层完成后的当前词状态，§x_{-1}§ 是嵌入。记 §S_j§ 为同一词位上单位均方根归一后的 §x_j§。本轮已经有 N 个来源。下面的式子用于 L1 到 L9，注意力侧和专家侧各有一套参数。</p>
@@ M_t^{p}=N\sum_{j=-1}^{t-1}\operatorname{softmax}_{j}\left(\frac{(d_t^{p})^\top S_j}{\sqrt{384}}+b_{tj}^{p}\right)S_j,\qquad p\in\{a,f\}. @@
@@ u_t=\operatorname{RMSNorm}_{t,1}(x_{t-1}+\lambda_t^a M_t^a). @@
<p>这里混的是不同深度的同一位置。当前注意力的写回不会成为本轮 FFN 混合列表中的新条目，它会走残差加法。代码把 softmax 乘以来源数 N，再乘可学习增益。这会影响尺度。</p>
<p><b>第二步，在写入点保存逐词内容。</b> 在某个历史位置 i，原始值是 §V_{t,i}=W_Vu_{t,i}§。L7 的融合权重由该位置的 §u_7§ 生成，每个 KV 头有独立的来源权重，按五个来源做 softmax。取某一个头，有</p>
@@ F_{7,i}=\sum_{s\in\{0,1,2,4,7\}}\alpha_{s,i} V_{s,i},\qquad K_{7,i}=\operatorname{RoPE}_{i}\!\left(\operatorname{RMSNorm}_{K}(W_Ku_{7,i})\right). @@
<p>融合用的是原始 V 槽。直读的 V0 在融合里也有一份加权贡献。两路共享同一组位置权重。已经完成这个词的所有步骤后，原始中间槽可供本词融合的需求就结束了。它们曾经参与计算，不能把它们再各算一份常驻 KV。</p>
<p><b>第三步，在最后三个层重新读。</b> §r=(t,j,h)§ 代表层号、当前查询位置和查询头。§Q_r§ 来自对应层的 §u_t§，先做共享投影、头归一化与位置旋转，再乘每步每头的正尺度。只对可见位置做 softmax。</p>
@@ a_{ri}=\operatorname{softmax}_{i\in\mathcal V_r}\!\left(Q_r^\top K_{7,i}/\sqrt{128}\right),\quad R^0_r=\sum_i a_{ri}V_{0,i},\quad R^F_r=\sum_i a_{ri}F_{7,i}. @@
<p><b>第四步，写回、加工、交给下一步。</b> §g_t§ 是当前输入产生的逐头 sigmoid 门。§o_t§ 是秩 64 的通道门，§c_t§ 是直读通道的可学习系数。简写省略头拼接。FFN 是包含共享专家和选中专家的整个子层。</p>
@@ y_t=x_{t-1}+W_O\!\left[c_t\odot g_t\odot N_0(R^0_t)+o_t(u_t)\odot(1-g_t)\odot N_F(R^F_t)\right]. @@
@@ z_t=N_{t,2}(y_t+\lambda_t^f M_t^f),\qquad x_t=y_t+s_t(z_t)E_{\rm shared}(z_t)+\sum_{e\in{\rm Top3}} w_{te}E_e(z_t). @@
<p>选路分数做 sigmoid 后加负载偏置，选前三名。加权用去掉偏置的原分数在前三名中再归一。共享专家另有一个 sigmoid 门。专家函数是 SwiGLU。最终预测为 §\operatorname{softmax}(W_{\rm emb}N_f(x_9))§。</p>''')
add(refs(('TokMix 中的 N',W/'loop_l1_v4_explore.py#L122'),('逐步参数',W/'train_d3_v6_ceiling.py#L80'),('门与读取',W/'v7_arch.py#L121'),('路由和权重',W/'train_qwen3_vs_loop.py#L105'),('逐词等价实现',C/'stream16.py#L73')))
add('<h3>我们把“新增信息”用在哪一级？</h3>')
add(tbl(['层次','如何测','这次能说到哪里'],[
['① 变化','Q 的方向、长度、注意力和写回变化。','确实发生。没有直接的语义解释。'],
['② 可解码','同容量、独立表达训练的线性头。','动作题在 L8 更可读，较早已高于猜测。'],
['③ 能读取','接收方不变，换问题、换比例、换内容。','正确职业证据随读取方式改变。'],
['④ 有因果作用','其他条件不动，只替换读出或状态，最终分差或真词损失改变。','网页和受控题都见到，效应随任务而异。'],
['⑤ 形成新关系','须先能绑定两个实体，再证明一种此前无法有效利用的组合被形成并使用。','此模型在当前绑定题不过关。不能用 ① 至 ④ 代替。']
],style='words'))
add(block('为什么这里不用信息量来证明语义增长','输入、权重和运行方式固定，新的确定性步骤不会凭空引入外部事实。单个查询位置接收其他词的证据后，相对某个固定读出器，答案可能更容易提取。我们说“增加”，限定为本轮让已有证据对预测多产生了多少可控作用。向量能量、可解码性和因果作用各用一套检验。','light'))
add('</section>')
add(unit('baseline','四个局部均值，究竟补回了什么？','04　/　H1 · 限定版本被反驳'))
add(expr('旧量和新键已经保留后，剩下的读出是否集中在很少几个方向？','逐头预测再加四块均值后，固定 16/128 个方向可以同时保住九成剩余读出能量和九成预测收益。','很多有用的小差异分散在不同方向。简单预测器还可能漏掉跨头规律。','固定方向在独立文章上远低于九成。换强预测器后，如果残差损失接近零，就不能再用一个不稳的比值支持低维判断。'))
add(r'''<p>把前 128 个历史词元分成四段，每段 32 个。在一篇文章、同一个 KV 头、同一个块 g 内，先逐词估计 F7，再计算该块共同的预测偏差。<b>局部</b>指连续词位。这里没有在多个头之间平均，也没有事先按主题划分。</p>
@@ F_{7,i}=\underbrace{P(K_{4,i},F_{4,i},K_{7,i},V_{0,i})}_{\text{per-token prediction}}+\mu_g+\delta_i,\quad
\mu_g=\frac{1}{32}\sum_{i\in g}(F_{7,i}-P_i),\quad\sum_{i\in g}\delta_i=0. @@
<p>每个预测器只看该词自己的输入。已写入的 K4、F4、K7、V0 都是原有逐词张量。预测比较时保持其余缓存不变，回归参数、均值和方向系数如用于部署均需计费。先用 1,024 篇拟合标准化岭回归，系数 0.01。另用 512 篇校准均值和方向。K 先用已知位置逆旋转。主评的 1,024 篇文章，每篇只改前 128 个已完成位置，查询 128–159，预测 129–160。你可以把“每篇”理解成这篇已完成的前缀。后面的提问和答案均不参与均值。</p>''')
add('<h3>先看预测来源，再看修正</h3>')
modes=[('F4','仅 F4'),('K4F4','K4 与 F4'),('V0','仅 V0'),('K7','仅 K7'),('simple','K7 与 V0'),('joint','四项联合'),('fixed','联合加校准集固定偏差'),('doc','联合加一条前缀偏差'),('block','联合加四条块偏差'),('shift','四条块偏差循环错位'),('wrong','块均值正确，逐词差异错位'),('truth','完整逐词真值')]
add(tbl(['条件','F7 相对平方误差','历史读出相对平方误差','ΔNLL，nat/目标'],[[name,*[ci('store_web',t+k,nd=(3 if t=='loss_' and k in ['K7','F4','K4F4'] else 5) if t=='loss_' else 2,factor=(1 if t=='loss_' else 100)) for t in ['F_','R_','loss_']]] for k,name in modes],
        '32,768 个目标。前两列以百分数列均值与 95% 区间。读出只计算前 128 词的融合路贡献，固定原生 Q。损失让 L7–L9 自行响应。','dense'))
add(note('相对平方误差用整批误差平方和除以真值平方和。真值重放的损失在浮点噪声量级。ΔNLL 为干预损失减完整模型损失，越小越好。各置信区间以文章为独立单位。'))
add(r'''<p>从联合预测到四块均值，增损少了 0.00417。只加一条前缀偏差已经得到这段改善的 <b>80.2% [68.0%, 91.6%]</b>。这个比值等于“联合减一条”的均值除以“联合减四条”的均值。剩余约两成是这组嵌套对照中四块相对一条的边际收益。错位仍伤害预测。不能把这两成等同于语义主题或纯位置的占比。</p>''')
add(detail('为什么不能从联合最好推断四项都必需？',tbl(['相同的 128 维输入上限','增损及 95% 区间'],kvset('store_web',[('K4、F4','loss_K4F4128'),('K7、V0','loss_simple128'),('四项联合','loss_joint128')]))+
    cbody('逐头同时输入更多来源时，模型自由度也更多。把标准化输入在拟合集固定到 128 个主成分，四项联合落后于 K7 与 V0。这个结果说明选择子空间和容量都能改变排序。不能把预测器的失败当作表征不存在。')))
add(src('store_web','store',extras=(('拟合和选方向',C/'fit.py'),('复核网页',L/'base-15259_store_hold.csv'),('跨域',L/'base-15259_store_news.csv'))))
add(r'''<h3>块内平均差异为零，为什么这些差异还有用？</h3>
<p>把历史中“Nick”和“Davies”简化成两位置的示意。假设剩余向量为 d 和 −d。若各读一半，它们正好抵消。若权重为 0.2 和 0.8，读出的差异就是 −0.6d。这个算例只说明算术，真实姓氏样本不满足这组假设。</p>
@@ D_{r,g}=\sum_{i\in g}a_{ri}\delta_i=\sum_{i\in g}(a_{ri}-\bar a_{r,g})\delta_i. @@
<p>式子把“值的差异”和“读法的差异”连在一起。每个词的偏差很大，如果读取完全均匀也会抵消。偏差很小，一旦被集中读取，仍可能改变预测。这就是为什么要测实际 D，再接回词表。</p>''')
add(graph('rank','盯住灰带的 16 维。蓝点是三次读取中保住的差异能量，绿点是挽回的预测损失。两者的分母不同。',L/'base-15259_store_web.csv'))
add(r'''<p>按 KV 头用校准数据中 D 的二阶矩求主方向。对每个词的 §\delta_i§ 只保留这组固定方向上的投影。16 维留下原始逐词差异能量的 29.3%，真实读出差异能量的 <b>48.5%</b>，挽回块均值到真值这段损失的 <b>44.8% [35.9%, 54.0%]</b>。读出确实更集中，远未达到两个 90% 门槛。多余损失超过容忍量 0.00347 [0.00250, 0.00442] nat。</p>''')
rankNames={'D':'按实际读取选基','delta':'按原始差异选基','gradient':'按预测敏感方向选基','random':'固定随机正交基'}
add('<div class="lab"><h3>改变保留的方向数</h3><div class="controls">'+sel(('选基方法','basis'),rankNames.items())+sel(('维数','rankN'),[(k,str(k)+' / 128') for k in [16,1,4,8,32,64,128]])+'</div><div id="rankResult" aria-live="polite"></div>'+note('全部为已测条件。每头每个位置保留 k 个系数，另计预测器和块均值。选基只用独立校准资料，梯度也只来自校准语料。测试时的实际 Q 仅用于评估。')+'</div>')
add(detail('换方向、换文档、换层，会改变结论吗？',
    tbl(['16 维基','逐词差异能量 %','读出能量 %','挽回增损 %'],[[name,*[ci('store_web',m+'_'+k+'16',nd=1,factor=100) for m in ['delta_energy','Denergy','recovered']]] for k,name in rankNames.items()])+
    tbl(['基于实际 D 的 16 维','读出能量 %','挽回增损 %'],[[title,ci('store_'+split,'Denergy_D16',case,1,100),ci('store_'+split,'recovered_D16',case,1,100)] for title,split,case in [('另批网页','hold',BASE),('新闻正文','news',BASE),('后期另批网页','hold',LATE),('后期新闻正文','news',LATE)]])+
    cbody('更换选基方式没有恢复到九成。残差二阶矩和校准梯度分别是几何方向和局部任务敏感性，均不等于某种语义字典。测试文章若单独为未来问题求最优方向，会偷看未来。此处没有采用。')+
    cbody('同样使用各层自己的 K 和 V0、同样的历史位置和窗口，L4–6 与 L7–9 各读三次。扣四块后，固定读出的相对平方误差分别为 '+ci('store_web','d4_blockRall',nd=2,factor=100)+'% 与 '+ci('store_web','d7_blockRall',nd=2,factor=100)+'%。两组投影和融合来源数仍不同，这个比较不足以概括随深度单调演化的规律。')))
add(block('H1 的判断','逐头线性基线下，16 维足够的预测被反驳。接下来必须挑战基线。若跨头本来就可以恢复这些细节，为了压缩去学习一个额外残差字典，可能解决了错误的问题。','warn'))
add('</section>')


add(unit('stored','最重要的反证来自把四个头放在一起','05　/　追溯性假设 · 先检验能否恢复，再谈存储'))
add(expr('能否保留词位差异，同时免存一份独立的 F7？','四个键头由共同输入生成。联合恢复投影输入后，用 F4 修正中间来源，平均增损上界应小于 0.001 nat。','新键只负责定位。归一化丢掉的大小和多个中间来源足以让恢复失败。','矩阵不满足恢复条件，或者独立网页上平均增损的 95% 上界越过 0.001。'))
add('''<p>看回 Davies。假如只盯一个 128 维的头，它确实看不到完整的 384 维写入输入。四个头合起来，却是同一个输入经过四套投影后的四个观察。它们一共有 512 个通道。这带来一个比低秩更直接的问题。<b>先看表示之间是否可以互相恢复，再问剩余信息能不能压短。</b></p>''')
add(graph('rebuild','上图使用已经保存的四个张量。下图改存每层用于生成键值的输入，省去反求过程。两种实现都保留了每个历史位置。',C/'structure16.py','结构图'))
add(r'''<h3>第一步，键本身保留了多少内容</h3>
<p>直接把四头 K 拼起来做回归，和按真实生成过程求解，是不同的操作。L4 和 L7 都按词独立计算。下面省略词位和层的下标，§u§ 是经过输入 RMSNorm 的 384 维向量。</p>
<p>先按已知位置撤销键的 RoPE 旋转，再除去该组键归一化的非零通道增益。得到四个方向 §b_h§。原始投影还差每个头的尺度。把各方向放在对应的 128 行，其余行置零，组成四列矩阵 B。</p>
@@ W_K u=B s,\qquad W_K\in\mathbb R^{512\times384},\quad B\in\mathbb R^{512\times4}. @@
<p>左侧来自一个共同的输入。若 N 的列是 §W_K^\top§ 的零空间基，左乘 §N^\top§，得到只含四个比例的约束。</p>
@@ N^\top B s=0,\qquad G=(N^\top B)^\top(N^\top B),\qquad
\hat s=(G+\mathbf1\mathbf1^\top)^{-1}\mathbf1 . @@
<p>该解同时压小 §\|N^\top B s\|^2§ 与 §(\mathbf1^\top s-1)^2§。如果 §W_K§ 满列秩，小矩阵只有一条足够稳定的近零方向，且比例同号，就能确定相对尺度。再用左逆求输入方向。利用输入 RMSNorm 的增益 §\gamma§ 确定共同大小。</p>
@@ \tilde u=W_K^+B\hat s,\qquad \hat u=\tilde u/\operatorname{RMS}(\tilde u\oslash\gamma),\qquad \widehat V=W_V\hat u . @@
<p>忽略了输入归一化的小常数和舍入。这是近似。主权重中两层键矩阵的列秩都是 384，条件数约 37.8 与 50.2。只给各头相同尺度会使增损升到 0.06664。能否解出比例比天真拼接更重要。</p>''')
add('<h3>第二步，原始值近乎恢复，为什么融合值仍然有误差？</h3>')
add(r'''<p>在真实的 L4 融合里，扣除 §V_0§ 和 §V_4§，就能得到这个词原来混合 §V_1,V_2§ 的方式。把 L4 的权重记作 §\beta§，L7 的记作 §\alpha§。实际运行只用恢复出的写入输入重算值和权重。先写省略帽子的代数式。</p>
@@ R_4=\frac{F_4-\beta_0V_0-\beta_4V_4}{\beta_1+\beta_2},
\quad \widehat F_7=\alpha_0 V_0+\alpha_4 V_4+\alpha_7 V_7+(\alpha_1+\alpha_2)R_4 . @@
<p>如果输入恢复完全准确，所剩的误差恰好是</p>
@@ F_7-\widehat F_7=\frac{\alpha_1\beta_2-\alpha_2\beta_1}{\beta_1+\beta_2}\,(V_1-V_2). @@
<p><b>这给出了一个具体的机制解释。</b> 即使中间两份 V 很不相似，只要两次使用它们的相对比例一致，这个误差就会消失。若比例改变，误差还取决于两份值的差异、Q 是否读到这个词、写回方向及后续反应。相似性单独无法决定压缩。</p>''')
add(detail('怎样核对等式与数值误差',cbody('原始 V1、V2 和真实门只在恒等式核对中出现，不进入恢复器。主挑战集上系数绝对值均值约 0.01089。若 β1+β2 很小，浮点误差会被放大。首次按 FP32 最大坐标误差 0.0001 检查，有 5/1,024 篇超出，最大约 0.000149。保留失败，双精度抽核最大低于 3×10⁻¹³。主结果基于 FP32 前向，反求和比例拟合用双精度。仅舍入缓存输入得到的结果不等同整网 BF16。')+refs(('最初失败',O/'struct_attempt01.py'),('高精度复核',O/'precision.log'),('测前假设',L/'p4.md'))))
add(graph('storage','先看上图同一批挑战文章的四种恢复。下图把每个历史词都替换，横轴放大。看每条区间的右端是否越过虚线。',L/'base-15259_struct_challenge.csv'))
add(tbl(['挑战集干预','ΔNLL [95% 区间]'],kvset('struct_challenge',[
('每个 KV 头单独做四项预测','loss_joint'),('四头联合仿射预测','loss_crossall'),('四头仅用 K7 与 V0 做仿射预测','loss_crosssimple'),('只保留 V0、V7 并重归一两项权重','loss_two'),('上式恢复中间来源','loss_solve'),('缓存四项模拟 BF16 舍入后再求解','loss_b16'),('省掉相对尺度恢复','loss_unit'),('K7 在块内错开 16 词','loss_wrong')],6),'第 15,259 步，另取 1,024 篇 × 32，替换前 128 个已完成位置。只保留两端的区间跨过容许上限。这里的错位 K7 作用在恢复器输入，参见代码。'))
add('''<p>结构解的原始 V7、融合 F7、固定读取相对平方误差分别约为 <b>3.28×10⁻¹²、0.000477、0.000108</b>。平均每词损失接近原生，但逐词增损的绝对值平均有 0.00273，48/32,768 个位置第一名改变。114/1,024 篇的平均增损超过 0.001。拿掉技术排错触及的前 192 篇，余下 832 篇的区间上界约 0.000108。结果没有依靠这部分样本。</p>
<p>再对这个更强预测器留下的真正差异做 16 维检验，覆盖的读出能量只有 46.56%。基准损失已靠近零，计算“挽回百分之多少”会不稳定。<b>可恢复来自输入之间的结构约束。仍没有低维残差足够的证据。</b></p>''')
add(src('struct_challenge','structure16','p4',extras=(('后期',L/'base-30518_struct_challenge.csv'),('无融合对照',L/'nomix-30518_struct_challenge.csv'),('结构剩余',L/'base-15259_joint_challenge.csv'))))
add('<h3>恢复之后，L8 还读得到同样有用的东西吗？</h3>')
add(r'''<p>这个问题连接保存和使用。先替换历史 F7，再从 L7 重新算当前问题的状态、Q8 和读出。比较在同一份记忆下“沿用 L7”与“在 L8 重读”的差。前者比后者多损失多少，记为重读收益。真正要看的是替换前后这项收益的差。</p>''')
add(tbl(['语料与指标','原生重读收益','恢复后重读收益','变动 [95% 区间]'],[
['挑战网页 · nat','0.020654','0.020612',ci('joint_challenge','read_gap_solve',nd=6)],
['职业动作 · 分差','0.369122','0.369113',ci('joint_action_0','m_read_gap_solve',nd=6)],
['动作改写 · 分差',number(metric('joint_action_1','m_read_native')[0],6),number(metric('joint_action_1','m_read_solve')[0],6),ci('joint_action_1','m_read_gap_solve',nd=6)]
],'网页 1,024 篇共 32,768 个预测。职业每版 24 对、384 主问。网页容差 ±0.001 nat，职业容差 ±0.05 logit。'))
add('''<p>在动作题和改写题上，恢复后职业二选一各有 0/384 次翻转。原版问题指向差从 +0.07877 变为 +0.07872。保持词位对应时，恢复出来的 F7 仍支持原来的读法。把恢复值在块内错位，任务指向差转到约 −0.018。前面姓氏例子的重建结果也保留了第一名。</p>''')
add(src('joint_challenge','joint16','p4_bridge',extras=(('同题换问',L/'base-15259_joint_action_0.csv'),('表达改写',L/'base-15259_joint_action_1.csv'),('长前缀 A 条件',L/'base-15259_joint_long.csv'))))
add('<h3>哪一项目前仍不能直接省？</h3>')
add(tbl(['同为前 128 个历史位置','增损 [95% 区间]'],kvset('joint_challenge',[
('从 K4、F4、V0 线性预测 K7，补回头尺度','loss_normK_A'),('从同样三项预测 F7','loss_olderF_A'),('两者都预测','loss_both_A'),('保留 K7，按结构恢复 F7','loss_solve_A')],6),'同一挑战集。前面三组只用旧信息做跨头仿射预测，第四组多保留了当前键。'))
add('<p>再做更直接的反证。沿用旧的 L4 写入输入，套上 L7 的投影与融合门，在新的短文上只换 K、只换 F、同时换的增损分别为 '+ '、'.join(ci('live_fresh',k,nd=5) for k in ['loss_oldK','loss_oldF','loss_oldBoth'])+'。这里的替代 F 也用恢复式补中间来源，真实输入下的同式误差很小。<b>应保留能生成 L7 写入的逐词状态。</b>这两个反证只排除了特定旧输入和线性替代。不能推出任意模型都必须额外存同一份 K。</p>')
add('<p>独立训练的 NoMix 第 30,518 步将融合值简化为原始 V7。从 K7 回推它的增损为 '+ci('struct_challenge','loss_solve',NOM,7)+'。反向用原始 V7 还原 K7 的增损为 '+ci('joint_challenge','loss_inverseV_A',NOM,7)+'。同一输入产生的两份投影可以相互约束。不能把这种结构重复叫作“键天然比值重要”。</p>')
add(refs(('NoMix 正向',L/'nomix-30518_struct_challenge.csv'),('NoMix 反向',L/'nomix-30518_joint_challenge.csv'),('旧输入反证',C/'live16.py')))
add('<h3>从固定前缀走到真实的逐词缓存</h3>')
add('''<p>前 128 词替换仍可能低估最近词的重要性。为此另取完全不同的短文、长文。每一步只给截至当前的真实输入，所有更早位置的 F7 都用恢复值，当前词用原生值。因为 L7 完成 K 和 F 写入后，末三层不会再写新的 KV，给定相同真实前缀，可以把这项干预并行重放。另写了单词元增量程序核对。</p>''')
def live_rows():
    rows_=[]
    for ca in (BASE,LATE):
        for k,nm in [('fresh','网页 160'),('maxctx','网页 1,024'),('news','新闻 160')]:
            name='live_'+k
            base=ca+'_'+name
            n=next(row for row in data(base+'_tails') if row['method']=='solve')
            rows_.append([anchor(ca.split('-')[1]+' · '+nm,L/(base+'.csv')),n['n']+' / '+n['targets'],ci(name,'loss_solve',ca,6),ci(name,'loss_writer',ca,6),n['flips'],n['fixed']+' / '+n['hurt'],n['gt001']])
    return rows_
add(tbl(['步数与输入长度','篇 / 目标','存键并恢复','存输入并重算','第一名改变','纠正 / 损害','超限文章'],live_rows(),
    '单位为 ΔNLL，nat/目标，配对 95% 区间。均评末 32 个目标。后三列针对“存键并恢复”，超限为该篇平均增损大于 0.001。新闻与早期检验重用。','dense'))
add('''<p>新长窗的 95% 上界仍约 0.00048。38/8,192 处第一名改变，7 处纠正、7 处损害。短文目标中单个词的增损绝对值最高约 0.498。短长材料不同，不把差额解释成纯长度效应。两组均为教师强制续写，生成长答案时的累积偏移仍未知。</p>''')
add(src('live_maxctx','live16','p6',extras=(('尾部风险',L/'base-15259_live_maxctx_tails.csv'),('短文原始',O/'base-15259_live_fresh.npz'),('长文清单',L/'heldout.csv'))))
add('<h3>同样不单存 F7，简单的两端融合够不够？</h3>')
add('<p>在同一批 1,024 词元输入上，把所有历史词都这样替换。比较时保留当前词原值。只保留两端是指在最终写入点把 V0、V7 两个来源重归一。中间层仍执行。另给两个便宜的对照，检验能否直接用 F4 代替中间项。</p>')
simple=[('只留 V0、V7，重归一','two'),('只留 V0、V7，不重归一','omit'),('中间权重全给 F4','mean'),('先扣去 F4 中的 V0，再承接中间权重','beta'),('存键，恢复中间比例','solve'),('存写入输入，恢复中间比例','writer')]
add(tbl(['最后一份融合值的来源','比原生多多少','比存键恢复多多少'],[[n,ci('live_maxctx','loss_'+k,BASE,6),ci('live_maxctx','vs_'+k,BASE,6)] for n,k in simple],'同一批 256 篇，共 8,192 个目标。nat/词元。最后一列按文章直接配对求差。这是功能对照，未要求重算量相等。','dense'))
add('<p>最简单的两端做法比存键恢复多损失 0.002958 [0.001385, 0.004538]。用 F4 整体接替也未通过预设的 0.001 上限。<b>中间来源可以不用长期单独保存，但它们留下的组合仍有用。</b>这里刻画已经训练好的模型，不能推断从头训练两端架构的效果。</p>')
add('<p>平均通过不保证每篇通过。以存键恢复为例，256 篇中有 81 篇平均增损超过 0.001，1 篇超过 0.01。最大的逐词增损绝对值为 0.35448。上线前还需要事先约定可接受的尾部风险。</p>')

add(r'''<h3>到底省了哪些常驻张量？</h3>
<p>以一条输入长 T 的序列计，不跨请求共享。原生缓存中需要全长的是 K4、F4、K7、F7、V0。其余 K0、K1、F1、K2、F2 只保留最近 256 个。每个量每词各 4×128 个数。后面三次读取共用一份 F7，只能扣一次。</p>
@@ C_{\rm native}=512[5T+5\min(T,256)],\quad C_{\rm solve}=C_{\rm native}-512T,\quad C_{\rm writer}=C_{\rm native}-(3\cdot512-2d)T . @@
<p>式子单位为浮点元素。第二式存键后反求，第三式改存 384 维的归一化输入 §u_4,u_7§，代替 K4、K7、F7 三份。一次处理到当前位置时的计算仍在。未完成当前词的临时张量不计入下面的常驻数。</p>''')
def stream_table():
    a=data(BASE+'_stream_fresh');b=data(BASE+'_stream_maxctx')
    methods=['原生','四头反求','保留写入输入','V0 查词表','写入输入与查表']
    return [[name,*[number(int(r['bytes_each'])/2**20,4) for r in (x,y)],number((int(x['solver_bytes'])+int(x['shared_table']))/2**20,4)] for name,x,y in zip(methods,a,b)]
add(tbl(['逐词实现','160 词 MiB/条','1,024 词 MiB/条','额外固定 MiB'],stream_table(),'实测 FP32 常驻张量实际占用。固定项在一个模型实例中只计一次，求解矩阵用双精度。查表含每词 int32 ID。'))
add('''<div class="lab"><h3>改变请求数，看同一份缓存如何计费</h3>
<div class="controls"><label>词元数 <output id="lenOut">1024</output><input type="range" min="1" max="1024" value="1024" id="tLen"></label>
<label>并发序列 <output id="batOut">1</output><input type="range" min="1" max="32" value="1" id="batch"></label>
<label>元素字节<select id="bytes"><option value="4">4 · FP32 实现</option><option value="2">2 · 仅换算</option></select></label>
<button id="budgetReset" type="button">复位</button></div>
<div id="money" aria-live="polite"></div>
<p class="quiet">由张量公式换算。比较量为常驻缓存加额外常量，不含各方案相同的模型权重，也不含临时峰值。两字节只换算内存，求解矩阵仍双精度。其余长度与并发组合未经实测。</p></div>''')
add('''<p>把一条 1,024 词的序列从 12.5 MiB 改为 9.5 MiB，<b>这条序列的缓存少了 24%</b>。若反求，虽然单条少 2 MiB，求解器却要多约 4 MiB。单条总账反而增加。V0 可由词元 ID 找回，因为额外 n-gram 分支关闭，但预展开一张 50,304×512 的 FP32 表还要 98.25 MiB。也可即时投影，需计算。</p>
<p>短文前 16 篇逐词 32 步、长文前 8 篇逐词 8 步，每一步核对物理存储字节。五种模式与各自并行重放的第一名一致，NLL 最大平均绝对差为 2.13×10⁻⁶ 以内。这里比较的是同一方案的两种实现。<b>恢复方案和原生模型仍然会给出不同的答案。</b></p>
<p>代价很具体。当前参考代码在每个解码步展开整段历史。反求每个历史词仅主要矩阵运算约 93.5 万次乘加，还要两个四元求解。直接留输入也会重做投影。没有融合内核、吞吐、整机峰值、持续生成或重新训练的验证。在本地宽度上可把这件事当作内存与计算的可行性证据。</p>''')
add(refs(('逐词代码',C/'stream16.py'),('实测短文',L/'base-15259_stream_fresh.csv'),('实测长文',L/'base-15259_stream_maxctx.csv'),('原始单步结果',O/'base-15259_stream_maxctx.npz')))
add(block('给恒杰的适用条件','协作源码 V7 A 的默认 d 为 512，部分其他配置到 640。只要键总宽仍为 512，本次 d384 所用的 128 条额外约束在 d512 就消失。保留写入输入可以绕开反求，仍需在目标宽度和门控下验证 F7 近似误差。本轮结果不外推到这些模型。','warn'))
add('</section>')


add(unit('question','同一份历史，换一轮和换一个问题各改变什么？','06　/　H2 · 有限支持'))
add(expr('不改 K、V0、F7，能否仅靠改变权重让正确证据更有用？','有些问题需要重新分配同一段历史里不同词的贡献。','主要是注意力变尖了，或者输出的幅度变大了。','若沿用旧选择，只配平范数或锐度就能恢复预测，就撤回方向性解释。'))
add('<p>先让模型自由算一遍，记录当时真实的 Q7、Q8、Q9。再把读出送到同一个 L8，门、投影和输入固定为 L8 原生取值，后面的计算正常响应。Q9 来自未来的计算深度，只作诊断。所有查询都看不到待预测词。下面先用真实网页，再用可以改变问题的受控题。</p>')
add(tbl(['网页的同一批查询','L7 与 L8','L8 与 L9'],[[s,ci('bridge_web','g_'+k+'78',BASE,3),ci('bridge_web','g_'+k+'89',BASE,3)] for s,k in [('查询余弦','aqcos'),('历史首选位置相同的比例','hsame'),('前 128 词内权重总变差','htv'),('两条路的读出余弦','rcall'),('读到的逐词差异 D 的余弦','dc'),('经相同 L8 门和投影后的余弦','wc')]],'1,024 篇 × 32 个查询。头级量先在 8 个头上平均，写回按一个 384 维向量计算。总变差为条件概率差的绝对值之和除以二。'))
add(r'''<p>实际 Q 范数均值是 22.74、19.79、20.98。门的平均开度是 0.450、0.467、0.374。穿过同一 L8 门和投影后，三份写回向量的平均长度是 78.87、87.44、89.93。全部可见位置上 L7→L8 的权重总变差是 0.436。只看前 128 词并重新归一化后为 0.399。大幅移动也可能读回相近的内容。</p>
<h3>不同轮是否依赖同一份逐词差异？</h3>
<p>取第四节同一个逐头线性预测器，保留四块修正。§R_t§ 包括两路读出，§D_t§ 只在融合路上有值，表示前 128 词各自偏离块均值的读出之和。一次只在接收层拿掉这项。令 §\ell_8§ 表示把给定读出塞回 L8 后的最终损失。</p>
@@G_t=\ell_8(R_t-D_t)-\ell_8(R_t),\qquad D_t=\sum_{g=1}^{4}\sum_{i\in g}a_{t,i}\,\delta_i .@@
<p>若 Q8 更需要这些细节，预期 §G_8-G_7>0§。但不同读出有各自的起点。再用共同起点 §R_8-D_8§，分别塞回不同方向，检查要恢复的是否就是这一份细节。</p>''')
add(graph('bridge','左图把不同查询的读出送给 L8。右图让每一轮在本层读取，按六种顺序平均边际收益。注意两幅图的坐标范围不同。',L/'base-15259_bridge_web.csv'))
add(tbl(['比较','主网页 / nat','另一批网页 / nat'],[[s,ci('bridge_web',k,BASE,6),ci('bridge_hold',k,BASE,6)] for s,k in [('Q7 自己恢复 D7 的收益','ce_G7'),('Q8 自己恢复 D8 的收益','ce_G8'),('两者之差 G8−G7','ce_G8minus7'),('共同起点换 D7，逐头等长的损伤','loss_match7'),('共同起点换 D7，写回等长的损伤','loss_write7'),('同块错开 16 词，写回等长的损伤','loss_writewrong'),('随机方向，写回等长的损伤','loss_writenoise')]],'两批各 1,024 篇，各 32,768 个目标。前 3 行是恢复收益，末 4 行是相对完整 L8 的增损。'))
add('''<p>五组 Base 测量的 G8−G7 区间都跨零。换 D7 方向、配成相同写回长度仍有小损伤。两轮对细节的<b>平均需求量</b>可以接近，具体适配的<b>方向</b>却不同。后期 NoMix 在另一批网页的差为 +0.000977 [0.000335, 0.001611]。单组过零情况不同不能代替架构交互检验。</p>
<p>只在历史首选位置相同的头上把 D8 换成 D7，主网页平均增损 0.000396 [0.000097, 0.000686]。保持四块各自的总权重，退回块内比例，增损 0.001319 [0.000824, 0.001829]。保持块内比例，只退总权重，增损 0.000206 [−0.000049, 0.000448]。这些操作只改 D。<strong>选中同一个词，周围词的比例仍可能重要。</strong></p>
<p>把完整 Q7 调到 Q8 的范数或调到同一注意力熵，整份旧读的增损仍有 0.01942、0.01599。旧读可以靠尺度弥补一部分，不能全部补回。</p>''')
add(detail('为什么 Q9 在 L8 的恢复值是负的？','<p>把 Q9 读到的 D9 放进 L8 的 Q9 读出，收益为 −0.001855 [−0.002559, −0.001166]。原生路径上，把前三轮中的这份差异逐个恢复，按六种顺序平均，L7、L8、L9 分到的收益依次为 0.002146、0.002265、0.003250。第一个量是错层接收，第二个量允许每层在本来位置上工作。后者也不是“第九轮产生更多信息”的证明。</p>'))
add(src('bridge_web','bridge','p2',extras=(('另一批网页',L/'base-15259_bridge_hold.csv'),('新闻',L/'base-15259_bridge_news.csv'),('后期',L/'base-30518_bridge_hold.csv'),('NoMix',L/'nomix-30518_bridge_hold.csv'))))
add('<h3 id="behavior">先确认模型听得懂问题</h3>')
example=json.loads((O/'action_0.json').read_text())
add('<p>下面是原始受控题 254。省去了相同的 106 词元中性前缀。动作题不给出职业。职业问看 baker 相对 priest 的倾向，动物问仍检查<b>同一对职业</b>的倾向有没有减弱。</p>')
add('<blockquote lang="en">'+esc(example[254]['short'])+' ____<br>↳ '+esc(example[255]['short'].split('recently. ')[-1])+' ____</blockquote>')
add(r'''<p>每条历史有两段各 11 词元的事实。问题 9 词元。仅改提问名词，保留末位。固定两种问法、两种顺序、两种动物、对称的职业答案。每个职业词都出现在正确侧和竞争侧。明示题、动作题使用相同职业，职业内比较不受职业词频分布变化驱动。语义强弱、表达自然度和局部共现仍可能不同。</p>
@@ m=\log p(\text{correct job})-\log p(\text{other job}),\qquad I=m_{\rm job\ question}-m_{\rm animal\ question}.@@
<p>比较两个分数可消掉其余词的共同归一化。§m§ 增加表示更偏向正确职业。§I§ 增加表示这份偏向更取决于问了什么。也要另看正确职业的绝对概率。</p>''')
add(graph('roles','两候选答对和换线索后两题都对，分母不同。先找最下面的两个人物绑定条件，检查它有没有资格用来检验关系形成。',L/'base-15259_qual.csv'))
def qualrow(s,k,new=False):
    name=BASE+('_reserved_' if new else '_')
    allq={x['metric']:x for x in data(name+'qual') if x['split']==k+'_0'}
    r=next(x for x in data(name+'gate') if x['mode']==k and x['v']=='0')
    def count(f,key):
        e=allq[key]
        return f"{r[f]}/{e['targets'] if key=='acc' else r['pairs']}　[{float(e['lo'])*100:.1f}, {float(e['hi'])*100:.1f}]"
    def val(key):
        e=allq[key]
        return f"{float(e['est']):.3f} [{float(e['lo']):.3f}, {float(e['hi']):.3f}]"
    return [s,count('correct','acc'),count('both','pair'),val('m')]
add(tbl(['材料','单题对 / 总数 [区间 %]','双向全对 / 对数 [区间 %]','职业分差 m'],[qualrow('明示职业','direct'),qualrow('动作暗示','action'),qualrow('另一组职业','reserved',True),qualrow('两人明示','bind_direct'),qualrow('两人动作','bind_action')],'每行 24 组 × 16 题。每两个答案相反的版本组成一对，按职业词对成组重抽 5,000 次。'))
add('''<p>预先要求分差、单题正确率、成对正确率的 95% 下界分别超过 0、50%、25%。后者只作独立乱猜参考。两个人物互换动作、全部词不变，只有 22/192 对都答对。即使直给职业也没有改善成对数。<strong>我们能研究动作怎样推动职业词，不能用这套题判定模型如何完成了可靠的人物绑定。</strong>动词、名词共现和词表偏好仍可能帮助单人题。</p>''')
add(refs(('行为标准',L/'p3.md'),('正式材料记录',L/'stimuli.csv'),('生成器',C/'tasks.py'),('资格代码',C/'qualify.py'),('动作原句',O/'action_0.json'),('原始答案',O/'base-15259_native_action_0.npz'),('绑定答案',O/'base-15259_native_bind_action_0.npz'),('另一组职业',L/'base-15259_reserved_qual.csv')))


add('<h3>固定接收层，换成同义问题或无关问题的查询</h3>')
add('''<p>保持当前题全部记忆，给 L8 换两种查询。第一种来自同一问题的另一种措辞，如把 story 改为 report。第二种来自相同文章的动物问题。先算同义问题比错误问题多给了正确职业多少分差。再问这个差在使用 Q8 时是否比使用 Q7 更大。这样能直面另一种解释，即模型只是在给某个职业词普遍加分。</p>''')
add(tbl(['换入 L8 的对象','问题区分增量，Q8 减 Q7 / logit'],kvset('sem_action_0',[
    ('两路完整读出','m_q8minus7'),('查询范数配平','m_nq8minus7'),('各头权重熵配平','m_hq8minus7'),('只移植 D','m_d8minus7'),('只移植 D，逐头读出等幅','m_eq8minus7'),('只移植 D，最终写回等幅','m_wr8minus7')]),'同一批 384 道职业题，24 组。只移植 D 时，从原本的 R8−D8 起步。'))
add('<p>完整读出有问题选择性。只移植线性预测器剩余的块内差异时，结果随配平位置改变。<b>不能把问题选择性都归给预测不出的残差。</b>本例的早期词元、已预测部分、块间总量和问题末尾也都可能参与。</p>')
add(src('sem_action_0','semantic16','p3',extras=(('供体与等幅实现',C/'parts.py'),('统计',C/'parts_stats.py'),('改写',L/'base-15259_sem_action_1.csv'))))
add('<h3>把整条事实和事实里的具体词分开</h3>')
add(expr('问职业时，更有用的是指向整条职业线索，还是重排其中 “baked、bread” 一类词的权重？','换问题对整条事实份额的作用在 L8 较大，对词间比例的作用到 L9 会增加。','只有句子所在的位置起作用，换位置或换职业后效应会消失。','换职业和移动文本后，事实份额在 L8 不再占主导，或细节项在 L9 的增量消失。'))
add('''<p>在同一层，用问职业或问动物产生的 Q 读取接收题的 K。保持接收题的 V 和其他状态不动。把权重拆成六个可以独立互换的部分。两种接收问题各算一遍，最后平均。这里固定层号，和上表的跨层比较不同。</p>''')
add(graph('readout','蓝色看 11 词元的事实在历史中占多少，绿色看 8 个动作词元之间如何分。上下两组是不同职业集合。每组三行分别为 L7、L8、L9。',L/'base-15259_alloc_action_0.csv'))
fields=[('H　128 词历史与问题的总量','H'),('B　职业事实占全段历史的份额','B'),('C　动作对人名和句点的分配及后两者内部比例','C'),('W　8 个动作词元彼此之间的比例','W'),('O　职业事实以外的历史内部','O'),('R　问题内部','R'),('完整供体效应','total')]
add(tbl(['调换的部分','L7','L8','L9'],[[lab]+[ci('alloc_action_0',f'm_{t}{k}',BASE,4) for t in [7,8,9]] for lab,k in fields],'原职业，正确职业分差变化，logit。六项 2⁶ 种组合。按 720 种顺序平均每一项的边际贡献。行间有抵消，不能把一项除以总量当作信息占比。','dense'))
add('''<p>换成另外 24 对职业，L8 的 B 项为 0.16277，总效应为 0.17826。L9 的 W 项为 0.02388。原职业、另一组职业、换动作、明示、两组平移共六个条件，乘两次训练时刻，12/12 个条件中 L8 的 B 都大于其余项的有符号和。W 从 L7 到 L9 的点估计都增加。L9 减 L8 有 11/12 个区间全正，后期动作改写跨零。条件共享模型和语料，不能当作十二个独立种子。</p>''')
add(src('alloc_action_0','allocation','p5_allocation',extras=(('另一组职业',L/'base-15259_alloc_reserved_0.csv'),('后期改写',L/'base-30518_alloc_action_1.csv'),('移动句子',L/'base-15259_alloc_actionshift_0.csv'),('边际量复算',C/'alloc_stats.py'))))
add('<h3>如果问题不变，只换成上一轮的读法呢？</h3>')
add('''<p>仍然问职业。把 L8 分给职业事实的总量或里面的比例改回 L7，分别计算两种替换次序。总量更新和内部比例更新给职业分差 m 带来的贡献分别为 +0.14177、+0.21998。看问职业相比问动物的额外倾向 I，贡献却为 −0.01889 [−0.03289, −0.00639] 和 +0.06040 [0.04934, 0.07067]。某个动作可以让模型更偏向 baker，却未必更擅长区分该答职业还是动物。</p>
<p>再把范围缩到 8 个动作词元。只回退它们之间的相对权重，I 下降 0.04044 [0.03159, 0.04869]。另 24 组职业下降 0.07994 [0.05669, 0.10537]。把线索前移 9 个词元仍下降 0.04007、0.08348。用第一批的条件位置偏置代替新职业的真实比例仍损失 0.06273。<b>固定位置模板没有恢复本题的重读作用。</b></p>''')
add(block('两种比较怎样放在一起','同一层换问题，问 L8 怎样选择与职业更相关的那段话。同一问题把 L8 的词间权重退回 L7，问旧的读法能否适应当前接收状态。L8 可以靠改变整句权重响应问题，同时依赖本层已有的细读。前一个结果不能推出整句只存一个均值。'))
add(src('product_action_0','product16','p5_product',extras=(('八词干预',C/'core16.py'),('分差与选择性',L/'base-15259_core_action_0.csv'),('另一组职业',L/'base-15259_core_reserved_0.csv'),('平移后',L/'base-15259_core_reservedshift_0.csv'),('跨层接收',L/'base-15259_triple_action_0.csv'))))
add('<h3>回到真实网页，能说多远？</h3>')
add('''<p>真实网页没有职业槽的标注。对每个查询只换一个区间内部的比例。近段含当前位置和前 31 词，远段距当前位置 96–127 词。L8 比较 Q7→Q8，L9 比较 Q8→Q9，两次都用原本的接收层。下表比较后一次更新比前一次多带来多少 NLL 收益。</p>''')
matsets=[('主网页','web',BASE),('另一批网页','hold',BASE),('挑战网页','challenge',BASE),('新闻','news',BASE),('后期网页','hold',LATE),('后期新闻','news',LATE)]
add(tbl(['样本','篇 / 目标','近段','远段','远减近'],[[anchor(lab,L/(case+'_matched_'+n+'.csv')),rec('matched_'+n,'nearself',case)['groups']+' / '+rec('matched_'+n,'nearself',case)['targets']]+[ci('matched_'+n,k,case) for k in ('nearself','farself','gap_near_far')] for lab,n,case in matsets],'固定区间长度，nat/目标。负数表示本轮区间内部的更新增益变小。','dense'))
add('<p>远减近有稳定方向。只看远段，主步新闻的区间跨零。给同一近段做同一个 Q8→Q9 改动，送入 L8 让损失增加 0.01051，送入 L9 反而减少 0.00580。相同的局部读法在不同状态下效果相反。这里测到距离与接收状态，无法把远段直接命名为抽象语义。</p>')
add(src('matched_web','matched','p5_receiver',extras=(('多尺度分析',L/'base-15259_scale_web.csv'),('同一更新换接收层',L/'base-15259_receiver_action_0.csv'))))
add('</section>')


add(unit('process','复用旧读出，为什么仍然要算 L8？','07　/　把重读、加工和后续响应拆开'))
add(expr('如果沿用 L7 已经读到的内容，本轮剩下的工作还有多少用？','重读有增益，保留旧读出的写回和专家加工也有独立作用。','拿掉一整轮的损伤主要来自少了一次读历史，或者只是输出温度变了。','如果旧读加加工与跳层相同，或温度校准后两者不再有差异，就削弱加工解释。'))
add('''<p>回到 Mr 后面的姓氏。保留专家但沿用旧读，Davies 排第二。重读但去掉专家，排第四。两项都保留才排第一。把这五种路径施加到未经挑选的每一个网页目标上。旧读指门控和读出归一化之前的两条向量。除 E 之外都保留 L8 的当前门、归一化、输出投影和残差相加。E 令 L8 输出等于 L7 状态，保留 TokMix 槽位和原来的 L9。所有方法采用同一个最终词表头。</p>''')
add(graph('paths','从上到下读。B、C 各撤销一个操作。D 还有一次写回，E 连写回也去掉。横轴是相对 A 多付出的损失。',L/'base-15259_bridge_web.csv'))
paths=[('A','新读，保留专家'),('B','旧读，保留专家'),('C','新读，去掉专家'),('D','旧读，去掉专家'),('E','跳过 L8')]
cnt={r['before']:r for r in data(BASE+'_bridge_counts_web') if r['after']=='A'}
def readrow(k,s):
    a=cnt.get(k)
    return [k+'　'+s,ci('bridge_web','loss_'+k,BASE,5),ci('bridge_web','accuracy_'+k,BASE,2,100),a['corrected']+' / '+a['spoiled'] if a else '—',a['confidence_up']+' / '+a['both'] if a else '—']
add(tbl(['路径','增损 nat / 目标','全词表第一名正确率 %','恢复 A 纠正 / 破坏','已对仍对时增信 / 共'],[readrow(k,s) for k,s in paths],'1,024 篇 × 32 目标。增信指真实词概率变大。后两列是在相同目标配对计数，不是分别在五批数据上统计。','dense'))
add(r'''<p>E 换回 A 有 2,459 次从错到对，也有 949 次从对到错。B 换回 A 只净增 33 次答对。第一名少变和损失稳定改善可以同时成立。候选词不变也可以重新分配概率。<b>这里的错到对，是两种反事实路径经过同一 L9 后的比较。</b>未单独训练提前出口。</p>
<p>有专家时重读的收益为 0.02113。去掉专家后为 0.01120 [0.00808, 0.01415]。差中差为正。</p>
@@(\ell_B-\ell_A)-(\ell_D-\ell_C)=0.00993\quad[0.00816,0.01175].@@
<p>也就是说，在网页平均意义下，重读与专家加工会互相影响。不能把 B、C 的增损都算作整轮的互斥份额。</p>''')
add(refs(('全表',L/'base-15259_bridge_web.csv'),('配对计数',L/'base-15259_bridge_counts_web.csv'),('路径实现',C/'bridge.py'),('逐目标数据',O/'base-15259_bridge_web.npz'),('图中真实例子','#story')))
add('<h3>保留一次旧读写回，会怎样影响 L9？</h3>')
add('<p>现在只比较 D 与 E。两者都没有 L8 专家。D 还会用当前门和投影把旧读加回状态。把 L9 某一项增量固定为这道题 A 路径的值，其他计算照常。像这样固定一项，可以检查两条路径的差异有多少需要经过它才能表现出来。</p>')
add(tbl(['L9 的自由度','D 相对 E 的收益','A 相对 B 的重读收益'],[[s,ci('down_web','write'+k,BASE,5),ci('down_web','read'+k,BASE,5)] for k,s in [('', '正常响应'),('noA','固定注意力增量'),('noF','固定专家增量'),('none','两个增量都固定')]],'主网页 32,768 目标，nat/目标。固定的值来自同一题的 A，改变固定点也会改变测量值。'))
add('''<p>这里最容易过度解读。固定 L9 专家增量，D 相对 E 的收益从 0.28884 缩至 0.01654。改用 E 的专家增量，仍有 0.10013。干预起点影响分摊。为避免只讲一个起点，把 L9 专家前状态、共享专家输出含门、路由专家的计算输入、专家选择与权重做全组合，每项都在两端取值。按所有加入顺序求平均。</p>''')
add(tbl(['L9 中替换的对象','D 对 E','A 对 B'],[[lab,ci('response_web','DE_loss_'+k,BASE,5),ci('response_web','AB_loss_'+k,BASE,5)] for k,lab in [('H','到达专家前的残差状态'),('S','共享专家含门'),('I','路由专家的计算输入'),('G','专家编号和权重'),('FFN','后三项合计'),('total','四项总计')]],'同一批网页。正值表示帮助前一个条件。分摊依赖这里的四种切分，不是四个模块分别删去后的增损。'))
add('''<p>从 E 到 D，前三名专家集合的平均交集数除以 3 为 96.85%。相同专家接到不同输入，可以产生很不一样的输出。单换进入 L9 的当前状态有 0.28845 的收益，只换最新历史槽为 0.00327。对 A 与 B 的另一个对照，L9 专家合计 −0.00109，区间跨零。<b>后层会放大哪一项，要看前面改动的是整个写回还是只换读法。</b></p>
<p>在校准文章上分别拟合一项预测温度，再去评估文章上比较，D 对 E 仍有 0.16647 [0.15853, 0.17453]，A 对 B 仍约 0.02113。单独调词表偏好也能挽回一部分。无法用一个全局温度解释全部变化。仍可能存在随上下文改变的输出校准。</p>''')
add(src('response_web','response','p5_response',extras=(('固定实验原始数',O/'base-15259_down_web.npz'),('固定结果',L/'base-15259_down_web.csv'),('固定实现',C/'downstream.py'),('后期网页',L/'base-30518_response_hold.csv'))))
add('<h3>重新读到的有多少来自早期信息？</h3>')
add('''<p>先把 B 换回 A 的重读增量按<b>能否用旧缓存预测</b>来拆。再按<b>写入时的值来自哪一层</b>拆。同一个总收益，分两次做 16 种组合，按 24 种顺序求平均。P 和 D 在这里表示线性预测器与四块修正对应的两部分，不是第五节跨头反求后的残差。</p>''')
a1=[('直读 V0，所有位置','part_O'),('融合路前 128 词，预测加块均值','part_P'),('融合路前 128 词，块内剩余','part_D'),('融合路位置 128 到当前','part_T')]
a2=[('直读 V0','ce_direct'),('融合路里的 V0','ce_f0'),('融合路里的 V1、V2、V4','ce_mid'),('融合路里的 V7','ce_v7')]
add(tbl(['按位置和可恢复性','收益 / nat','按原始来源','收益 / nat'],[[v,ci('parts_web',k,BASE,6),w,ci('origin_web',j,BASE,6)] for (v,k),(w,j) in zip(a1,a2)],'左两列和右两列各自加总为约 0.02113。两套表不能相加。组间数值会随非线性交互略有变化。','dense'))
add('''<p>此处 V0 出现两次。直读的重算收益很小，经过融合的 V0 却贡献明显。在动作题上，四个来源依次贡献 0.02788、0.19754、0.00547、0.13822 个 logit。在网页上，把两条 V0 路径的写回扰动配成一样大，融合相对直读的差为 −0.000094 [−0.000569, 0.000362]。后期网页次序可能反过来。这限制了对两条路径的语义命名。</p>''')
add(src('origin_web','origins','p4_bridge',extras=(('分解一',L/'base-15259_parts_web.csv'),('实现一',C/'parts.py'),('原始一',O/'base-15259_parts_web.npz'),('动作贡献',L/'base-15259_origin_action_0.csv'))))
add('<h3>两轮都复用，能把单轮代价相加吗？</h3>')
add('''<p>只让 L8 沿用 L7，两路合计增损 0.02113。只让 L9 沿用 L8 为 0.03432。两轮都用 L7 却到 0.12851。超出两次单改之和的 0.07306 中，约 0.03281 来自 L9 的旧读从 L8 变成了更早的 L7。另有 0.04025 [0.03873, 0.04181] 来自前轮退回旧读后、后轮再刷新的收益更高。后轮用同一份原生新读仍看得到这项差异，无需假设它察觉了错误。</p>''')
add(tbl(['两轮都改','只复用直读','删除直读','只复用融合路'],[[anchor(label,L/(m+'_distance_'+k+'.csv'))]+[ci('distance_'+k,j,m,5) for j in ['loss_twiceV0','loss_twicezero','loss_twiceF']] for label,k,m in [matsets[x] for x in [0,1,3,4,5]]],'两层都用 L7 旧读。另一条路用实际当前查询。主网页与另一批各 32,768 个目标，新闻 16,384 个。ΔNLL，nat/目标。','dense'))
add(block('局部可省，不保证处处可省','直读的两次重算在两批主步网页上都满足预定的 0.001 nat 增损上界，换成新闻或后期权重就超限。先保留 V0 的贡献。若要减少读取计算，优先做固定复用与原生同质量对照，并看真实延迟。不要由此删除 V0，也没有证据支持 L8 整轮停算。','warn'))
add(src('distance_web','distance','p5_distance',extras=(('配对算法',C/'distance_stats.py'),('动作题',L/'base-15259_distance_action_0.csv'))))
add('</section>')


add(unit('state','L8 留下了一个可用的答案方向吗？','08　/　H3 · 能传递证据，新关系未决'))
add(expr('多做一次读取后，L9 收到的是答案证据，还是只收到下一次应该去哪里读的提示？','把另一职业的 L8 状态换进来，即使 L9 读出不变，职业分差仍会跟随状态改变。','状态只影响 L9 的查询。也可能任何同幅扰动都能让答案崩掉。','若作用只在 L9 依查询重读时存在，或等长无关替换有相同作用，就收回状态携带的解释。'))
add('''<p>例如原题给 David 的动作是烤面包。反事实题把这一句换成在教堂听忏悔。固定原题记忆，问同一个问题。若只换最后一个词位的状态，模型还会偏向 baker 吗？</p>''')
add('<blockquote lang="en">'+esc(example[254]['short'].split('week. ')[1].split(' According')[0])+'<br>↔ '+esc(example[246]['short'].split('week. ',1)[1].split(' According')[0])+'</blockquote>')
add('<h3>先区分能解码和已经用到</h3>')
add('''<p>在另一套明示职业的句子上，每层用相同容量的 48 类线性读出器拟合答案。再拿来读动作题的最后一个位置。拟合只用明示版的均值、标准差与标签，岭系数 0.01。两版有相同的职业词表。不能算未见职业迁移。</p>''')
def probe(t):
    r={a['metric']:a for a in data(BASE+'_probes') if a['split']=='directToAct0'}
    def per(k):
        x=r[k+str(t)]
        return f"{round(float(x['est'])*384)}/384　[{float(x['lo'])*100:.1f}, {float(x['hi'])*100:.1f}]"
    return ['L'+str(t),per('pair'),per('open')]
add(tbl(['状态','指定两职业答对 [区间 %]','48 个职业中第一 [区间 %]'],[probe(t) for t in (0,7,8,9)],'人造动作题 24 组。表中“第一”只针对外接读出器。'))
add('''<p>L7→L8，在两个职业中读对的比例多 18.23 个百分点 [11.98, 24.74]。L0 就有信号，曲线也不单调。原模型正常经过 L9，在两个候选里答对 303/384，在全部 50,304 个词中只有 17/384 个职业词排第一。<b>外接分类器读得出、本来的模型更偏向正确词、模型主动生成该词，是三种要求。</b></p>''')
add(refs(('探针实现',C/'probes.py'),('每层得分',L/'base-15259_probes.csv'),('原始读出',O/'base-15259_probes.npz'),('对照语料',O/'direct_1.json')))
add('<h3>直接在原模型里交换状态</h3>')
add(graph('carry','先读第一行重读的总收益。第二行是切换职业状态带来的对称效应。第三行属于第二行。后三行是重新计算过的对照，不能纵向相加。',L/'base-15259_carry_action_0.csv'))
add(r'''<p>把“原题”记作 0，只有职业变了的另一题记作 1。固定原题的 K7、V0、F7，甚至包括问题和末位的 KV。L7 及以前的 TokMix 历史全部保留。第一个开关 §i§ 决定 L9 残差、门、专家路径接到谁的状态，连同最新的 TokMix 槽。第二个开关 §j§ 只决定用谁的状态计算 L9 的查询，仍读原题记忆。</p>
<p>这次没有向模型额外输入答案。样本 254 的原生路径结果如下。四格都按 baker 减 priest 计分。注入的是整份当前状态，尚未分离某个神经元。</p>''')
with np.load(O/'base-15259_carry_action_0.npz') as raw:
    def mom(k):
        j=example[254]['t'];v=raw[k][254];return number(float(v[j]-v[j^1]),4)
    add(tbl(['传入 L9 的状态','用烤面包状态发查询','用教堂状态发查询'],[['烤面包',mom('A00'),mom('A01')],['教堂',mom('A10'),mom('A11')]],'该例在 A 中按行改变状态就翻转。完整 L8 的 baker 排全词表第 40。B 的分差为 '+mom('B00')+'。'))
add(r'''<p>对 A 到 E 各条路径分别做这四格。令 §m_{ij}§ 是格子里的分差。若改变职业状态会把分差从 +1 推到 −1，按对称交换记作 1 个 logit。除以二是为了不把正反两个方向重复计量。令 T 表示这种职业状态的作用，M 为换状态后仍留在接收题一侧的平均偏向。</p>
@@ T=\tfrac12(m_{00}-m_{11}),\quad M=\tfrac12(m_{00}+m_{11}),\quad m_{00}=T+M .@@
<p>再问 T 是通过新查询的读出，还是通过状态的其他作用。先动行再动列，以及先动列再动行，各算一次取平均。</p>
@@ \underbrace{U}_{\text{state path}}=\tfrac14(m_{00}-m_{10}+m_{01}-m_{11}),\qquad
\underbrace{Q^{*}}_{\text{L9 read path}}=\tfrac14(m_{00}-m_{01}+m_{10}-m_{11}),\qquad T=U+Q^{*}.@@
<p>这里 §Q^{*}§ 是一个测得的分差，不是查询向量。U 仍包括 L9 的门和专家等其他作用。M 也不是 KV 的信息量。这些是指定干预的对称分解。只对相同的有符号分差作加法。</p>''')
add(tbl(['条件','原题分差','状态作用 T','接收题项 M'],[[k+'　'+s,ci('carry_action_0','m_own_'+k),ci('carry_action_0','m_T_'+k),ci('carry_action_0','m_M_'+k)] for k,s in paths]+[['A 减 B　重读',*[ci('carry_action_0','m_'+q+'_AB',nd=5) for q in ['own','T','M']]]],'24 对职业，384 题。交叉使用同一问题的另一种动作。每题算相同干预，成组配对求差。','dense'))
add('''<p><strong>这个比较给出了整条证据链最关键的一步。</strong>原生分差从 B 的 1.089 升到 A 的 1.458。增加的 0.36912 中，T 的变化是 0.35856，M 的变化是 0.01056。原生条件的 M 本身还有 0.627 左右。接收记忆仍然有用，重读带来的那一部分变化主要随状态走。</p>''')
add(tbl(['重读 A 相对 B，换什么','状态效应之差 / logit'],kvset('carry_action_0',[('全部状态差 T','m_T_AB'),('仅经下一轮查询读出 Q*','m_Q_AB'),('其余状态作用 U','m_U_AB'),('把 L9 两次更新钳为原题 A','m_all_AB'),('另一职业，状态总范数配回原题','m_norm_AB'),('换动物，扰动长度与换职业相同','m_animal_AB'),('同义提问，扰动长度与换职业相同','m_par_AB')]),'前三行是同一个分解。其余四行分别重做实验。钳制时输出头前的归一化仍会响应。'))
add('''<p>同幅换动物或同义问题的变化很小，并非严格为零。把 L9 整个更新固定成接收题的 A 更新，差仍是 0.34607。因而不必靠 L9 再去寻找不同的证据才能得到大部分重读作用。固定值来自完整计算，只作因果诊断，不能直接省略 L9。</p>''')
add(tbl(['复核条件','重读的状态作用 ΔT','其中经 L9 读出 ΔQ*','问题选择性 I 的 ΔT'],[[anchor(lab,L/(case+'_carry_'+k+'.csv'))]+[ci('carry_'+k,f,case,4) for f in ('m_T_AB','m_Q_AB','I_T_AB')] for lab,k,case in [('原动作','action_0',BASE),('另一组职业','reserved_0',BASE),('同职业换措辞','action_1',BASE),('明示','direct_0',BASE),('后期动作','action_0',LATE)]],'每行 24 对职业，384 个职业问题和对应动物问题。另一组使用不同职业词，仍共享题型。P7 读过这些材料的其他试验，作为追溯性验证。','dense'))
add(src('carry_action_0','carry','p7',extras=(('状态效应复算',C/'carry_stats.py'),('职业题 254 与 246',O/'action_0.json'),('新职业原始数组',O/'base-15259_carry_reserved_0.npz'))))
add('<h3>反过来检验“专家加工出职业关系”</h3>')
sc={r['path']:r for r in data(BASE+'_scounts_action_0') if r['to']=='A'}
add(tbl(['换回完整路径','职业分差 m','正确词 log p','问题选择性 I','纠正 / 破坏'],[[lab,*[ci('sem_action_0',pre+'_'+k,BASE,4) for pre in ['m','logp','I']],sc[path]['corrected']+' / '+sc[path]['spoiled']] for lab,k,path in [('B→A　重读','read','B'),('C→A　专家','expert','C'),('E→A　整轮','whole','E')]],'同 384 道动作题。分差和 log p 均为换回 A 后减去原条件。末列按两个候选排名计。','dense'))
add('''<p>B→A 时，原本和最后都对的 280 题里有 193 题提高正确词概率，也确有 23 题改对、6 题反向。准确率净变化按词对重抽的区间跨零。C→A 时专家把职业分差平均压低，15 题改对也有 15 题改错。网页上删专家明显有损，这里却不能说它专门负责完成职业推断。</p>
<p>真实测出的反例是第 420 题。David 训练一支球队。C 里 coach 相对 captain 的分差是 −0.195，A 变成 +0.078。可 coach 的概率从 0.0856% 降至 0.0453%，只排第 304 位。它超过了一个竞争词，模型同时更偏向其他词。可在第二节切换到 coach 逐项查账。</p>''')
add(refs(('任务计数',L/'base-15259_scounts_action_0.csv'),('逐目标输出',L/'base-15259_case.csv'),('完整原始语义结果',O/'base-15259_sem_action_0.npz'),('切换到逐例面板','#case')))
add(r'''<h3>有没有形成此前不存在的新组合？</h3>
<p>把“烤面包或教堂”与“问职业或动物”交叉。先让 L8 门固定在接收题的当前计算方式，取新读出相对旧读出的写回增量 §w§。每个四联组求同时依赖线索与问题的一项。符号随题目方向翻转。</p>
@@J=\tfrac14(w_{++}-w_{-+}-w_{+-}+w_{--}).@@
<p>从真实增量中减掉对应符号的 J。问题选择性 I 在原动作上下降 0.02190 [0.00712, 0.03606]，其他职业下降 0.03315 [0.00579, 0.06245]。换动作描述却为 −0.02770 [−0.05900, 0.00294]。这项交互并不稳定。</p>
<p>原职业 J 的平方能量约 41.77% 落在旧状态、旧读写回及更新主效应所张成空间之外。只消除这部分相对于同幅随机扰动的额外损伤为 0.00027 [−0.00520, 0.00600]，另组为 −0.00099 [−0.01324, 0.00961]。离开旧空间的成分未显示稳定的特殊作用。J 的计算还使用了另外三道题，不能作为在线指标。</p>''')
add(block('H3 的判决','职业证据可以更易读、能传递、也能定向影响最终分差。校准和重做 L9 寻址都解释不完这些变化。已有局部关联被加强仍是很强的解释。多个人物互换没有通过行为门，不能据此宣称 L8 生成了新的绑定关系或多跳推理。','warn'))
add(src('cross_action_0','cross16','p5_cross',extras=(('另一组职业',L/'base-15259_cross_reserved_0.csv'),('反向改写',L/'base-15259_cross_action_1.csv'),('交互复算',C/'cross_stats.py'))))
add('</section>')


add(unit('tm','TokMix 把历史送到哪里？','09　/　核对论文、源码和新旧干预'))
add(expr('上轮留下的隐藏状态，主要帮助当前问题定向、选择专家，还是给已选专家提供输入？','在 L8，历史混合的局部作用更多经过专家输入，换题的指向更多来自当前状态。','主要作用是让查询找到对应历史，或重新决定哪些专家工作。','只改选路或只换注意力输入就产生与改专家输入等量的损伤，或历史供体比当前供体更能转移问题指向。'))
add('<h3>四种跨层连接保留的东西不同</h3>')
add('<p>'+anchor('Zhao 等的 Loop Residuals，第 2.3–2.4 节','https://arxiv.org/html/2611.31094v1#S2.SS4')+' 研究给预训练模型加入循环后，为什么继续增加循环的收益可能很快变小。直接对所有迭代状态做深度注意力，容易混淆邻近轮次，连接选择过早稳定，来源越多也越容易绕过中间轮。论文给每个来源加入循环与块的身份，并用前 W 轮限制来源。这里的 W 限制计算深度，和 V7 的 256 个历史词元窗口不同。</p>')
add(r'''<p>省略每个位置的下标，下面只比打分。LoopRes 在内容打分上加入由来源位置和读取者决定的结构分数。TokMix 则直接学习每一步、每个来源的偏置。</p>
@@ s^{\rm LoopRes}_{ts}=q_t^\top k_s+(q_t^{\rm loop})^\top k_s^{\rm loop},
\qquad s^{\rm TokMix}_{ts}=\frac{d_t^\top S_s}{\sqrt{384}}+b_{ts}.@@
<p>两者都让同一位置的早期状态重新参与当前子层。恒杰的实现另有直接残差、来源数缩放和可学习增益。这个配置会看到嵌入和所有已完成层的状态，没有相同的循环截窗。以上是公式上的相近，不能据此判断发明来源或套用论文的训练收益。</p>''')
add(tbl(['连接','跨过什么','留下什么，随后谁用'],[
[anchor('Loop Residuals','https://arxiv.org/html/2611.31094v1#S2.SS4'),'循环深度','同位置的子层或块输出，用内容与轮次身份取回，限定历史轮范围。'],
[anchor('TokMix',W/'loop_l1_v4_explore.py#L122'),'展开层','同位置的归一化状态。分别补到两次输入归一化之前。词处理完后，无需为旧词常驻这套列表。'],
[anchor('Value Residual，ResFormer','https://arxiv.org/html/2410.17897v1'),'值的来源深度','原论文把初层值送入后续层，针对注意力集中等现象。此处保存同一词的多个原始 V 候选，写成 F，且另有直读。'],
[anchor('跨层 KV 共享',V/'v7_arch.py#L121'),'多个读取步骤','同一历史词对应的 K 和值。L7 写入，L8、L9 用自己的 Q 取。一个位置可供新的词多次读取。']
],style='words'))
add('<p>在烤面包的题里，前文 bread 的值保存在它自己的词位。TokMix 处理的是当前末位 a 经过不同层得到的表示。这个 a 可能已含前文影响，但并不由 TokMix 再去检索 bread 的词位。</p>')
add(graph('tokmix','把历史混合向量换为与其等长的当前状态方向。先看前两行，再把专家侧分为只改输入、只改选路和只改共享门。',L/'base-15259_parts_web.csv'))
add(tbl(['只换 L8 的一处','主网页增损 / nat','另一批网页 / nat'],[[lab,ci('parts_web',k,BASE,6),ci('parts_hold',k,BASE,6)] for lab,k in [('注意力侧','tok_a'),('专家侧','tok_f'),('两处同时','tok_both'),('只换实际计算输入','tok_input'),('只换专家编号与权重','tok_route'),('只换共享专家门','tok_gate'),('输入减选路','input_vs_route')]],'每批 1,024 篇。固定另一条计算路径。三项局部效应不能直接加成专家侧。'))
add('''<p>在原 H15 的 512 篇、8,192 个目标上，输入和选路分别为 +0.003248 与 +0.000601。新主数据的配对差为 +0.00245 [0.00148, 0.00342]。旧记录与这次新数据支持同一方向。只是 L8 局部替换。仍不能说历史状态主要存词法细节，或其它层的路由都不重要。</p>
<p>再用上述动作题，固定接收端的门、K、V。只在产生 Q 的输入里换入同义句或动物问题，比较两种供体对职业分差的影响。替换当前残差时差为 +0.08318 [0.06210, 0.10346]，只换历史混合向量时为 −0.00193 [−0.00247, −0.00138]，整份输入换掉为 +0.08070。<b>在这个位置，当前状态更能决定问的是什么。</b>它已经经历之前的注意力、TokMix 与专家，不能说问题信息来自一个独立模块。</p>
<p>若历史混合替模型省下了重读工作，撤掉这条历史输入后重读的边际作用应增大。两侧换成当前方向后，主网页重读收益从 0.02113 变成 0.01818，减少 0.00295 [0.00230, 0.00358]。局部结果和这个预测相反。没有移除整个 TokMix 重新训练，也没有证明它能少算一次循环。对最终词表校准仅做了第七节的总路径诊断，未独立锁定 TokMix 的输出校准效应。</p>''')
add(src('parts_web','parts','parts',extras=(('另一批',L/'base-15259_parts_hold.csv'),('换问',L/'base-15259_sem_action_0.csv'),('H15 原表',L.parent/'1221_tokmix/ffn.csv'),('注意力入口',V/'v7_arch.py#L122'),('专家入口',V/'v7_arch.py#L152'))))
add('</section>')
add(unit('decision','给恒杰的设计判断与下一步','10　/　回到最重要的会议要求'))
MEET=OLD/'meeting_chat/meetings'
add('<blockquote>“都应该针对你们现在这个设计来做的……找到对应的这个理论基础和 insight。”<br><small>尚老师，'+anchor('12 月 21 日 KV 专项第二部分 13:20',MEET/'1221_KV.md#L352')+'。原话节选，省略口语重复。具体设计需求由恒杰定。</small></blockquote>')
add('<p>把导师的粒度直觉落实到三个可观察的操作。<strong>保存时</strong>，区分两份张量是否重复编码同一个词。<strong>读取时</strong>，区分整条事实与事实内部的词位权重。<strong>加工时</strong>，检验线索能否变成随当前状态带走的答案证据。粒度可以指这三个不同对象，需要分别测。更抽象的计算不要求历史位置也随之消失。</p>')
add(tbl(['设计选择','现有依据','据此可以做的决定'],[
['L7 是否要写','上一阶段的输入不能代替当前写入输入。当前 K 跨头却携带了大量同次 V 的来源。','保留末次写入的功能。先检验能否省去独立的 F7 副本。没有比较所有末写位置，不能称 L7 最优。'],
['是否把多个词合成一个位置','错位有损，块均值不足。模型会区分事实内部的词。','优先保留一词一位置的对应。以后测粗选细读，须计入细节与定位的实际存储。'],
['是否每一轮重读','融合路需要重新配比。两轮全复用增损 0.12851。直读有局部低成本窗口。','保留融合路的重读，优先考察 V0 直读间隔。相同预算先比固定策略，动态门尚无胜出证据。'],
['是否可以跳过 L8','即便读出不变，本轮写回与专家也会改变 L9 的响应。','保留加工。只省某项读取的策略和提前停止分别评估。'],
['TokMix 放在哪里','L8 换专家输入的损伤大于换选路。','优先保护专家侧的历史输入。不能据此删除查询侧，也未验证更换路由架构。']
],style='words'))
add('<h3>已有论文已经知道什么，我们多测了什么？</h3>')
add('<p>'+anchor('LowRAM，第 3.1 节','https://arxiv.org/html/2611.07025#S3.SS1')+' 讨论由键预测值，支持把解旋后的键设成强对照。'+anchor('GVA','https://arxiv.org/html/2609.13285v1')+' 研究主动建立 K 与 V 的映射关系。'+anchor('Residual Stream','https://arxiv.org/abs/2603.19664')+' 讨论保留隐状态并在需要时重建 KV。它们给第五节提供了替代解释与方案线索。本次在既有模型中核对了多头独立归一化、多个历史值权重和真实缓存下的近似误差。不能把“从键找回值”本身当作新的贡献。</p>')
add('<p>'+anchor('LoopKV','https://arxiv.org/html/2611.04137#A5')+' 给出不同循环间沿用已写入的键值、重新发起查询的先例。这能解释为什么共享仍有不同读法。这里进一步比较固定接收层的定向作用、状态交换以及不同缓存实现下那一作用能否保持。文献来自其他模型，只支持设计对照，不能替代本模型实测。'+anchor('前一轮文献与问题表',OLD/'kv_reads/index.html')+'保留更广的检索范围。</p>')
add(block('最值得下一步验证的问题','在恒杰实际准备采用的宽度下，能否在保持词位对应和答案证据的条件下，用更少常驻字节、可接受的重算代价实现同样的末段读取？先拿目标权重和实际缓存实现做等长逐步回放。比较原生、存输入重算、只改 F7 的廉价近似。看同一批长文预测损失、逐题翻转、峰值内存和延迟。若真实代价更高，保留原生实现。这个问题直接决定是否改缓存，比再扫一轮相似度或直接大训更省成本。'))
add('''<p>若组会优先追问“出现了什么新关系”，先用能通过交换人物后双向改答的权重或自然材料。同一词袋交换归属，要求模型既能分清人，又能随问题换答案，再重复第八节的交叉状态干预。当前权重在所测模板上连前提都未达到。继续在这些失败题上扫更多头，很难区分理解不足、表面捷径和真实的新组合。</p>
<p>目前还没有事前停止指标。离线优先用“保留旧读而允许本轮加工”相对完整执行的预测差，给每个决策标定代价。ΔNLL、用到未来轮的查询、成对反事实的 J 都不适合作在线门。单看 Q 余弦也不够，它没有考虑读到的值、写回方向和接收状态。</p>''')
add('</section>')


add(unit('speech','三种讲法','11　/　从汇报到教学'))
add('<h3>30 秒给导师</h3>')
add('''<blockquote>恒杰的 V7 最后三轮共享同一份 KV。我们发现，很多深层值可以逐词从已有缓存恢复，但下一轮还是要改变这些词的组合比例。真实网页里，沿用旧读出的损失只增加 0.021，跳过整轮却增加 0.489。交换职业线索后，变化主要跟着本轮状态走。所以我建议先省重复存储，保留细读和加工。形成新关系还没证实。</blockquote>''')
add('<h3>3 分钟组会</h3>')
add('''<div class="talk"><p><b>从设计提问。</b> 老师让我们解释恒杰当前的设计。V7 在第七层写完以后，接下来两次计算共用同一份 KV。我们想知道，缓存里是否还有重复的张量，共用记忆以后每一次计算又多做了什么。为此我们冻结同一份权重，始终让同一个末层输出答案。</p>
<p><b>先讲一个真实案例。</b> 网页前面写过 Nick Davies。后面到了 Mr，若第八层仍用上一步读到的内容，Davies 排第二，概率 7.6%。正常重读后，它排第一，概率 21.3%。只把前面那个姓氏的注意力份额拨回去，它又变成第二。只恢复这个词的份额却不够。说明这个词此前就存着，这次有用的是它与其他位置一起怎样被读。符合这么严格条件的例子很少，因此还要看总体。</p>
<p><b>把保存和使用分开。</b> 我们起初猜，去掉局部共同部分，剩下少量方向就够了。每头留十六维只挽回约四成半的损失。换一个问法，四个键头同出一个三百八十四维输入。利用这个映射和上一次融合的结果，反而能恢复大部分第七层融合值。最长一千零二十四词的测试上，增损约万分之二。换成直接存写入输入的实现，单序列常驻张量减少二成四，仍要付重算成本。</p>
<p><b>再看重读和加工。</b> 在三万多个真实预测上，沿用旧读出、撤掉专家、删掉整轮，分别增加约 0.021、0.189 和 0.489 的损失。两项都撤掉，旧读还会经过当前门和投影，这一次写回又会改变最后一层专家如何处理它。不能把整轮价值都算成找到了新内容。</p>
<p><b>最后讲语义边界。</b> 在二十四对职业里，我们只改人物动作，固定接收题的记忆，把另一职业的第八层状态换过来。重读带来的 0.369 分差增益里，状态交换对应 0.359。即使固定最后一层更新，仍有 0.346。说明这一轮已经把动作线索变成了影响答案的状态。但两个人物交换职业后，一百九十二对只有二十二对能两边都答对。下一个设计验证先保留位置和加工，检验真实目标宽度能否以合算的成本少存一份融合值。</p></div>''')
add('<h3>完整教学路线</h3>')
add('<p>'+ ' → '.join(anchor(k,'#'+t) for t,k in [('story','看姓氏翻转'),('machine','跟源码找共享对象'),('baseline','亲手切换残差秩'),('stored','复算四头约束和内存'),('question','分清换层与换题'),('process','对照 A 到 E'),('state','用四格表计算状态效应'),('tm','对齐历史输入'),('decision','再定设计')])+'。先预测每次只动一个地方会出现什么，再对照相邻的图和原数据。</p>')
add('</section>')
add(unit('audit','从组会原文到可复算记录','12　/　材料、分母、反证与边界'))
add(tbl(['优先级与原文','当时的问题','本次对应的检查'],[
[anchor('12 月 21 日 KV 专项',MEET/'1221_KV.md'),'第一部分 03:49、04:20 区分复用与长度。第二部分 05:44–07:12 讨论实际存储，11:39–12:13 关注能力，13:20 要求围绕恒杰设计解释。','缓存只计一份。机制结论先过行为门。'],
[anchor('恒杰汇报',MEET/'1221_CHJ.md'),'00:34、03:45、07:20 区分当前设计和序列变短的方案。','先固定 Base。未验证 U-Net 或选定末写点最优。'],
[anchor('21 日与睿钧对接',MEET/'1221_before.md'),'14:35 粗权重也能返回原词位。21:12、22:46、23:49 追问语义变化和实际节省。','区分每条事实占多少与内部怎么分，再核逐词存储。'],
[anchor('21 日 recipe',MEET/'1221_recipe.md'),'06:35、08:26、13:10、20:58、24:42 讨论训练效率和计算量。','未用冻结预测差推算训练效率。'],
[anchor('18 日主讨论三部分',MEET/'1218_main.md'),'第一部分 12:45–21:21 从度量到循环与层组合。第二部分 03:29–06:37 讨论粒度。第三部分 07:05 要验证。','先找可操作的差异，再谈策略。'],
[anchor('18 日 Routing 与 KV',MEET/'1218_KV.md'),'04:58、08:06–14:22 强调位置，15:11–16:39 要从已有模型做验证。','固定原模型，按词位对齐并作错配。'],
[anchor('17 日与睿钧对接',MEET/'1217_before.md'),'01:00 方向相似时精确数值仍可能重要。','实际恢复和预测都要测。']
],style='words'))
add('<p>查阅了本地上述七份转写。未找到 19、20 日与睿钧的独立对接原文。指定的 1220-KV压缩及Policy研究、1221-KV压缩理论分析和实验两个外部对话没有返回完整正文。可用材料限于本对话可见摘录、本地会议与项目记录。三项假设和门槛依本次委托及测前记录，不写成导师原话。</p>')
S=L.parent/'1221_loopstudy'
add('<h3>保留的旧证据和被修正的解释</h3>')
add(tbl(['原记录','原来发现什么','本次推进或收回什么'],[
[anchor('V6 与睿钧的局部修正',L.parent/'1221_link/result.md'),'固定估计键，原预测、加整段、加四块的增损约 0.34391、0.24223、0.21722。','V7 给现有 K7 强对照。四块的大部分收益此前一条整体偏移也能解释。'],
[anchor('S1 / S2',S/'facts.csv'),'Base 第 6,000 步第一词表，单线索 64 组、1,024 题。重读给证据分差 +0.231 [0.202, 0.261]。时间绑定不够可靠。','沿用通过的行为检验原则，未把旧模板失败当作无语义。'],
[anchor('S2r',S/'transfer.csv'),'16 组等长线索 256 题，交换重读增量定向影响 0.570 [0.430, 0.707]。','固定接收记忆，交叉换状态和下一次读出。'],
[anchor('S5r',S/'cross.csv'),'第一词表 4,096 条。旧读的 I 为 0.232，错误问题的 Q8 为 0.066。','同题旧读可胜过异题新读。现在拆可见区间、接收层和任务条件。'],
[anchor('S6',S/'confirm_effects.csv'),'2,048 篇、32,768 个目标。复用 V0 直读 +0.00036、复用融合路 +0.02369、跳层 +0.50199。','本次是新文档，每篇 32 目标。跨域与后期限制了固定连续复用。'],
[anchor('S8',S/'generalization.csv'),'48 组，职业与物品各 1,536 问。四选一净变化为 +81 与 −9。','重读的作用随材料变。当前职业二选一不可外推到全部语义任务。'],
[anchor('S9',S/'branch_scales.csv'),'短段等幅后两路 KL 差 0.000041 [−0.000012, 0.000099]。','区分原生作用量、同幅的额外方向作用。'],
[anchor('H15',L.parent/'1221_tokmix/ffn.csv'),'旧数据专家输入局部损伤大于专家选择。','用新文章复核，进一步区分当前状态与混合历史的换问效果。']
],style='words'))
add(refs(('前期资料包',OLD/'meeting_chat/01_discussion.md'),('同题与证据',OLD/'loopstudy/index.html'),('TokMix',OLD/'tokmix/index.html'),('主题与位置',OLD/'topic_position/index.html'),('旧研究记录',S/'log.md'),('S1–S10 数值核验',O/'prior_verify.log'),('H15 核验',O/'h15_verify.log')))
add('<h3>样本、范围与复查</h3>')
labmap={'pilot':'技术重放','fit':'预测器拟合','cal':'固定方向与校准','web':'主网页','hold':'另一批网页','news':'跨域正文','challenge':'结构反证','long':'中等长度','fresh':'逐词替换新短文','maxctx':'逐词替换新长文'}
add(tbl(['使用位置','来源或分片','样本数','每篇取词元数','首尾行索引'],[[labmap[r['split']],r['shard'],r['documents'],r['tokens'],r['first']+'–'+r['last']] for r in data('documents')+data('heldout')],'DCLM 与 XSum 测试正文。行索引有短文跳过。输入长度为取词元数减一。语义任务另按职业词对分组。'))
add('''<p>V7 Base 和 NoMix 均为本地已落盘的 d384。核到完整第 30,518 步，未声明是远端当前最新进度。同一模型的主步和后期来自同一训练轨迹，种子 42。三个权重文件各 139 个张量，严格装载。仅在已授权的本机空闲设备上冻结推理和局部拟合。没有启动训练、修改长训或远端提交。</p>
<p>只使用当前可见的历史，短文查询索引 128–159，各预测下一词，原生模型同一位置作参照。完整 logits 复原的平均绝对误差不超过 1.66×10⁻⁶。改变未来词后，前段查询状态平均绝对差不超过 7.89×10⁻⁶。用 FP32 显式重放，不能保证和训练混合精度内核逐位相同。496 词历史的长窗不是共同可见域，仅有完整路径，不补造旧读。</p>
<p>文档先在篇内聚合，受控题以不重复职业词对为单位，除特别注明的比例统计外，给整组等权。主区间按组配对重抽 5,000 次取 2.5% 和 97.5% 分位。表中均为逐项区间，探索性子项未做多重校正。同一文章上的 8 个头、多个词、不同干预和两个时刻都不增加独立样本数。前缀去重不能证明与预训练内容完全无重合。</p>
<p>原始文件检查了 254 个压缩数组包、19,328 个数值数组，另核 30 项预先保存的文件摘要。6,792 个自然文本前缀含拟合和技术样本，和 13,675 个旧前缀不重叠。旧实验另核 237 份数组与 7,403 个域，H15 两个时刻各 19 项。</p>
<p>独立脚本未导入生成或统计实现，复算 592 项主要效应，最大绝对误差小于 5×10⁻¹¹。163 项用 8,000 次重抽复核。主网页连续复用 V0 的下界从 +0.000005 到 −0.000002，两个上界都在 0.001 以下。仅保留预定的预算判断，不声称它的真增损严格为正。没有对所有数组的每个字段独立重做前向。旧材料修正、数值检查失败、键名修复、检查器早先误读长窗的过程见记录。</p>''')
add(refs(('研究问题',H),('测前协议',L/'protocol.md'),('日期记录与失败',LOG),('数据分片',L/'documents.csv'),('独立复核集',L/'heldout.csv'),('测前文件摘要',L/'frozen_checks.csv'),('重放检查',L/'replay.csv'),('独立复核表',L/'crosschecks.csv'),('只读复核脚本',C/'audit16.py'),('核验输出',O/'verification.log'),('测前原件与公式格式核对',L/'format_checks.csv'),('排版后核验',O/'review_formatted.log'),('恢复与复算',L/'README.md')))
def links(paths):
    return '<ul class="files">'+''.join('<li>'+anchor(esc(p.name),p)+'</li>' for p in sorted(paths))+'</ul>'
add(detail('各轮测前记录、失败与代码',links(L.glob('*.md'))+links(C.glob('*.py'))))
add(detail('逐项结果表、两次训练时刻及 NoMix',links(L.glob('*.csv'))))
add(detail('原始数组索引与摘要',refs(('每个文件的 SHA-256 及数组数',L/'arrays.csv'))+links(O/r['file'] for r in data('arrays'))))
add('''<p class="quiet">报告、图和可切换的已测数字都嵌在本页。离开工作空间后仍可离线阅读。打开原数组和源文件需要原工作空间及执行盘，论文链接需要网络。当前结论为 AI 分析稿，科研判断由星宇与课题组确认。</p></section>
<footer>H16　·　冻结机制研究　　<a href="#top">返回页首 ↑</a></footer>''')
def bundle():
    ranks={}
    for basis in rankNames:
        ranks[basis]={}
        for k in (1,4,8,16,32,64,128):
            ranks[basis][k]={}
            for key in ['delta_energy','Denergy','recovered','loss']:
                ranks[basis][k][key]=list(metric('store_web',key+'_'+basis+str(k)))
    return dict(cases=cases,acts=acts,meta=data(BASE+'_case_meta'),records=data(BASE+'_case'),basis=rankNames,rank=ranks)
if __name__=='__main__':
    (R/'report-body.html').write_text('\n'.join(p))
    (R/'ui.json').write_text(json.dumps(bundle(),ensure_ascii=False,allow_nan=False))
    subprocess.run(['node',str(C/'build16.cjs'),str(R),str(D)],check=True)

