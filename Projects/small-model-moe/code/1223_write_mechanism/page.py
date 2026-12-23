"""Build the self-contained meeting copy from local estimates and verified SVGs."""
from draw import *
import base64,hashlib
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(e)+'</td>' for e in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def fig(name,caption):
    return '<figure><div class="scroll">'+(D/(name+'.svg')).read_text()+'</div><figcaption>'+caption+'</figcaption></figure>'
def ci(k,tag='fresh',c='full-1000',dig=4):
    m,l,h=a(k,tag,c)
    return f'{m:.{dig}f} [{l:.{dig}f}, {h:.{dig}f}]'
def nv(k,tag='fresh',c='full-1000'):
    return f'{a(k,tag,c)[0]:.4f}'
def head():
    fonts=next(Path('/data/250010109/tools/paperdraw').glob('5de*/fonts'))
    css=''.join('@font-face{font-family:Lexend;font-weight:'+str(num)+';src:url(data:font/ttf;base64,'+base64.b64encode((fonts/('Lexend-'+face+'.ttf')).read_bytes()).decode()+')}' for num,face in [(400,'Regular'),(600,'SemiBold'),(700,'Bold')])
    return '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>同一阶段，重写 KV 的价值在哪里发生变化？</title><style>'''+css+'''
*{box-sizing:border-box}html{background:#f2f6f8;color:#172f40;font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif;line-height:1.78;font-size:17px}body{max-width:1150px;margin:0 auto;padding:18px 32px 5rem}header,section{background:white;border-radius:12px;margin:18px 0;padding:32px 40px}header{border-top:5px solid #00786a}h1,h2,h3{line-height:1.45;margin:5px 0 15px}h1{font-size:clamp(25px,3.3vw,38px)}h2{font-size:25px}h3{font-size:20px;margin-top:26px}p{margin:12px 0}p,li,summary{max-width:53em}.kicker{color:#00695d;font:600 15px Lexend,Arial;letter-spacing:.06em;margin:0 0 15px}.lead{font-size:20px;font-weight:600}strong,summary,a{color:#00695d}a{margin-right:16px;text-decoration-thickness:1px;text-underline-offset:4px}small,figcaption,.hint{color:#4c6270;font-size:15px}figure{margin:16px 0 22px;padding-bottom:10px;border-bottom:1px solid #d7e3e7}svg{display:block;width:100%;min-width:785px}table{font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse;font-size:15px}td,th{border-bottom:1px solid #dce6ef;padding:9px 12px;text-align:right;white-space:nowrap}th{background:#edf5f5;color:#1d5353}td:first-child,th:first-child{text-align:left}summary{cursor:pointer;font-weight:600}details{margin:15px 0;padding:12px 16px;background:#f5f8f9}.scroll{overflow:auto}blockquote,.formula{padding:14px 21px;background:#eff7f4;border-left:4px solid #00786a;margin:18px 0}.formula{font-family:Georgia,serif;font-size:20px}.nav{margin-top:18px}.smallnav{font-size:14px;color:#49606d}code{white-space:normal;overflow-wrap:anywhere}li{margin-bottom:10px}
@media(max-width:650px){body{padding:4px 9px}header,section{padding:20px 16px}html{font-size:16px}.lead{font-size:18px}h2{font-size:21px}figure:before{content:"可左右滑动查看完整图";font-size:12px;color:#647987}}
@media print{body{max-width:none;padding:0}header,section{padding:8px;margin:0}figure,table{break-inside:avoid}svg{min-width:0}section{break-before:page}.nav{display:none}.scroll{overflow:visible}}
</style></head><body>'''
def core():
    s=head()+'''<header><p class="kicker">LOOP TRANSFORMER &nbsp; / &nbsp; 23 DEC 2026 &nbsp; / &nbsp; H19</p>
<h1>同一阶段，重写 KV 的价值在哪里发生变化？</h1>
<p class="lead">L6 读到的差异比 L5 大，换用旧内容却损失更小。差距在写回隐状态时出现，控制写回幅度后仍保留一部分。</p>
<p><strong>目的</strong>　解释恒杰 V7 中，已有记忆能否满足下一轮计算。要决定能否共享，先分清跨阶段的投影匹配、阶段内的内容更新，以及每轮对写回结果的依赖。</p>
<p class="hint">组会主讲第 1、2 节。第 3 节回应睿钧关于重合方向的提问。第 4 节回答能否直接改架构。图中增损是干预后的损失减原始损失，单位为 nat／预测目标。越大表示这次改动越伤预测。</p>
<nav class="nav"><a href="#stages">01 现象与投影</a><a href="#mechanism">02 读取与写回</a><a href="#spectrum">03 谱与词频</a><a href="#adapt">04 训练对照</a><a href="#limits">05 假设与复算</a></nav></header>
<section id="stages"><p class="kicker">01 &nbsp; / &nbsp; OBSERVATION</p><h2>换读上一轮 KV 的代价，仅在中段稳定下降。</h2>'''
    s+=fig('stage','横轴是正在读取的层 L。每个点单独让这一层读前一轮的 K 和融合值 F。纵轴是相对原模型的平均负对数似然增量，用对数轴显示。每段第一个点也换了投影组，判断阶段内趋势请只看后两个点。')
    s+='''<p>V7-Full 是恒杰架构的逐轮写入对照。L0 独立，A、B、C 各含三轮，同段共用 K/V 投影参数。原始 Base 在 L0、L1、L2、L4、L7 写入。Full 每轮有真实的写入，因此可以固定读者的 Q，测试换旧记忆会损失多少。每次保留所有层、原始 V₀ 直读、历史槽和当前窗口，后续网络自然重算。</p>
    <p>以中段为例，让 L5 读 L4 的 KV，增损 0.0944。让 L6 读 L5 的 KV，只增损 0.0139。换完一轮后，原生 V 仍可被后续融合使用。这里度量的是当前读取对更新的依赖。</p>'''
    s+=table(['同段前后两次换读的增损差','原 384 篇，95% 区间','新 256 篇，95% 区间'],[[lab,ci(k,'main'),ci(k)] for lab,k in [('A　L2 减 L3','2minus3_dn_KF'),('B　L5 减 L6','5minus6_dn_KF'),('C　L8 减 L9','8minus9_dn_KF')]])
    s+='''<p>只有 B 的差值在两批材料上都明确大于零。横向比较三个中间读者 L2、L5、L8，损伤为 0.0368、0.0944、0.0140，中段最高。浅到深单调递减的解释不成立。</p>
    <h3>跨阶段时，保留本阶段投影比只保留最新输入更有效。</h3>'''
    s+=fig('projection','在同一读者上换写入输入或投影。输入取投影前经过 TokMix 和归一化的状态。新投影含本阶段 K、V 矩阵和 K 归一化参数。双旧组仍保留本轮的融合权重。')
    s+='''<p>把 L6 的投影前状态送给 L7 的写入器，比把 L7 的状态交给 L6 的写入器少损失 0.0657 [0.0576, 0.0743]。这与旧 d160 结果同向。旧模型的 97.98% 来自 31 篇、每篇 255 目标、三颗权重的另一种结构，不能移作 V7 的恢复率。</p>'''
    s+=table(['读者，256 篇','旧输入＋新投影','新输入＋旧投影','两者都旧'],[[case+' · L'+str(t)]+[nv(f'{t}_dn_old'+v,c=c) for v in ['U','P','UP']] for case,c in [('Full 1,000','full-1000'),('Base 61,036','base-61036')] for t in (4,7)])
    s+='''<p class="hint">Base 没有写 L3、L6。只借两层真实存在的写前状态和所属阶段的投影参数。新输入配旧投影属于模型训练时未必见过的组合。反向差大支持接口匹配的重要性，无法量出哪一层有多少新增知识。即使 Full 在 L7 用旧输入配新投影，增损仍为 0.0045 [0.0026, 0.0063]，超过原定 0.001 容忍线。</p></section>
    <section id="mechanism"><p class="kicker">02 &nbsp; / &nbsp; MECHANISM</p><h2>只换被读取的内容，L6 的读出变化更大，写回变化却更小。</h2>'''
    s+=fig('read','看每幅图里 L5 与 L6 的高低顺序。左图是融合值被注意力加权后的向量差，中图是经过归一化、门和输出投影后，写回残差流的向量差。两图各取绝对均方根，维数和尺度不同。右图是对下一词预测的影响。')
    s+='''<p>在新 256 篇上，L5 与 L6 只换 K 的增损差为 0.00285，单换 F 则为 0.08315。只换 F 时，当前 Q、K 和注意力分配完全相同。两项会交互，不能把它们相加来分摊总损失。原 384 篇和新 256 篇中，分别有 219、145 篇同时满足 L6 的读出变化更大、预测损伤更小。</p>
    <p>在另取的 512 篇上，L6 相对 L5 的读出变化多 0.0134 [0.0107, 0.0162]，写回变化少 0.2145 [0.2089, 0.2201]。这一结果排除了“L6 读出变化的绝对量更小”作为完整解释。归一化、门控和输出投影合起来改变了两层的大小关系，各自占多少仍未知。</p>
    <details><summary>如何从相同权重算出不同的读出？</summary><p>先固定同一个读者 t。记 a 为该层注意力矩阵。只把 Fₜ 换成上次的 F，门前读出之差恰好是 a(Fₜ₋₁ − Fₜ)。换到另一层时，a 和两份 F 都会变化。将真实 Q 换成同头、同词位、同范数的异文 Q 作诊断，新 256 篇中 L5 的读出变化由 0.3052 变成 0.2945，L6 由 0.3197 变成 0.3334。真实查询相对参照的确在 L6 有所减弱，但真实差值绝对量仍更大。异文 Q 只用于读出诊断。</p></details>
    <h3>给两层完全相同的写回扰动，放进 L5 仍更伤预测。</h3>'''
    s+=fig('swap','先在每个词位记录用旧 F 引起的两份写回误差。把较长的一份缩至较短者的长度。红色始终使用 L5 的方向，绿色始终使用 L6 的方向。每次从原生轨迹出发，只在指定位置加一份误差。')
    s+='''<p>等长后，各层用自身方向的差距从 0.07857 降至 0.02801 [0.02279, 0.03323]。固定 L5 方向，放在 L5 比放在 L6 多损失 0.02490 [0.02221, 0.02769]。固定 L6 方向，仍多损失 0.01396 [0.01193, 0.01589]。</p>
    <p>同在 L5，换方向有 0.01405 的差距。同在 L6，差距 0.00310，区间包含零。接收位置和方向有交互，双差为 0.01095 [0.00761, 0.01424]。接收位置还包含当时状态、专家与剩余计算深度。异层误差可能偏离正常轨迹，不能据此给方向命名某种语义。</p>
    <h3>在一篇真实网页里，变化落在哪个词上？</h3>
    <blockquote lang="en">… many borrowers are finding themselves in a spiral of <b>debt</b></blockquote>
    <p>只看同一个真实目标 <b>debt</b>。完整模型给它 29.54%。只把 L5 的 F 换成 F4，降至 19.82%。只把 L6 的 F 换成 F5，仍有 29.14%。这个例子说明预测概率如何变化，不能据此断言模型学会了债务关系。</p><p class="hint">事后选例。DCLM 分片 269，第 10080 行，词位 104，从零计。原模型为 Full 第 1,000 步。汇总统计包括全部文章。</p>
    <h3>L5 更依赖新值，L9 更依赖重新分配历史值的权重。</h3>'''
    s+=fig('parts','仅改当层的融合结果 F。在 L5，只加入新值更接近完整更新。在 L9，只调整历史比例的增损为 0.000008 [−0.000221, 0.000226]。')
    s+='''<details><summary>只重配旧值，代码到底做了什么？</summary>
    <p>设 B 为上轮融合值，T 为本轮完整融合值，g 是新 V 的权重。只加入新 V 时，旧来源保持上一轮的相对比例。只重配时，把 g 按上一轮比例退给旧来源。</p>
    <div class="formula">F<sub>insert</sub> = B + g(V − B)<br>F<sub>reweight</sub> = T − g(V − B)</div>
    <p>两项相对 B 的向量变化相加等于 T−B。L5 和 L9 在本批新样本给新 V 的平均份额分别约 58.4% 和 2.5%。因此 L9 对删除新增项的耐受，也可能来自门本来就分得少。此处未删除 K9，未省下前面各层的 V，不能推断整轮可以省去。L5 与 L9 的选择是检查全部层后用于讲解的对比。</p></details></section>'''
    return s
def rank(f):
    v=[r for r in tab(f) if r['group']=='difference' and r['mode']=='matched']
    assert len(v)==35 and v[0]['split']=='1234'
    return 1+sum(abs(float(r['mean']))>abs(float(v[0]['mean'])) for r in v),point(v[0])
def sections():
    s='''<section id="spectrum"><p class="kicker">03 &nbsp; / &nbsp; SPECTRUM</p>
    <h2>重合度能预测复用代价吗？低频目标提供一条线索。</h2>'''
    s+='''<p>先在逐轮写入的 Full 上把几何和预测配起来。每一层单独比较文章，取这篇文章前后两份 K 各自最主要的八个方向，计算重合度。若越重合越能换用旧 K，重合度与单换 K 增损的相关应为负。第 1,000 步，九个层内 Spearman 相关在两批中都介于 −0.100 和 +0.098，方向也不全一致。这一粗指标不足以给文章排序。它不能排除个别头或个别方向很重要。</p>
    <p>因此转向成熟 Base，问一个更具体的问题。让同一个读者 L9 少用两组不同的方向，低频词的预测损伤会不会不同？这项检验更换了模型和干预，不能用来归因前一节的 L5、L6 差异。</p>'''
    s+=fig('frequency','右移表示削弱较重合的四维更伤预测，左移表示削弱较不重合的四维更伤。蓝色为高频，红色为低频，绿色为两组之差。Matched 使用按原模型预测难度分箱后配平的分布。')
    s+='''<p><strong>与睿钧的连接。</strong> 他在 12 月 23 日会前 05:43 提出，先弄清跨层重合的方向是什么，再看 Q 读取了什么。侧边复做发现，固定在 K2，同科两组题比跨大类的两组题多重合约 11 个百分点。对同一批题比较 K1 与 K2，同科组却没有比混合组更重合。题材相似和跨层延续是两个不同问题。</p>
    <p>本轮沿用侧线固定方向。在成熟 Base 中，L9 实际读 K7。先在独立的 512 道题上，分头比较 K4 和 K7 的前八个主方向。把 K7 这八维按与 K4 的对齐程度分成前四与后四。换成新网页，每次只削弱一组方向，并让两次注意力分配移动相同的总量。比较真实目标的预测损伤。</p>
    <p>未匹配难度前，低频 895 个、高频 7,963 个目标，方向效应的低频减高频差为 −0.04427 [−0.05925, −0.02909]。两组原始 NLL 为 5.593 和 1.834，难度相差很大。</p>
    <p>在相同难度区间重新加权后，保留低频 682 个、高频 7,939 个目标。平均原始 NLL 为 3.400 和 3.416。削弱较不重合的四维，低频词比削弱较重合四维多损失 0.04033。高频词则少损失 0.01742。两组差为 −0.05775 [−0.07600, −0.03955]。</p>'''
    r1,v=rank('spec_estimates.csv')
    r2,u=rank('common_estimates.csv')
    s+=f'''<p><strong>最强反驳。</strong> 把同一八维穷举为 35 种四四划分。按匹配后两组差的绝对值，原分法排第 {r1}，未进测前约定的前二。事后进一步让所有划分移动的注意力总量也完全对齐，双差为 {u[0]:.5f} [{u[1]:.5f}, {u[2]:.5f}]，排第 {r2}。排名只作描述。这些方向对高低频预测的作用有差别，但没有凭此识别出唯一的分法。</p>
    <details><summary>如何定义重合、等量和低频？</summary><p>每个 KV 头分别取 RoPE 后 K 在题干前 20 个词位的未中心化前八维右奇异空间。对两组基的交叉矩阵再作奇异值分解，把 K7 的八维按主角余弦排序。这里的后四维仍属于前八维。它们不等于能量最小的方向。测文章时，逐查询、逐头先将两侧在可见前缀上的中心化 K 扰动范数配平，再单独缩小移动更多的一侧，直到 TV 即注意力差绝对值之和的一半相同。位置和内容仍可能不同。</p>
    <p>词频按训练加原验证的词元频表，前 50% 累计频次定义为高频，末 5% 定义为低频。中间目标不列入组差。原生 NLL 每 1 nat 分箱，10 以上合并。各组至少 20 个目标的箱才保留。前九个箱有支撑，每箱权重取两组目标数较小者再归一化。匹配不能消除词形、上下文、词元切分等差异。512 篇与写回交换相同，但模型和干预不同。没有操纵训练过程，不能外推到共同成分是否妨碍长尾学习。</p></details></section>'''
    s+='''<section id="adapt"><p class="kicker">04 &nbsp; / &nbsp; DESIGN</p><h2>固定同一个读者，退回两轮比退回一轮更伤。</h2>'''
    s+=fig('distance','每个末层分别读前一轮或阶段第一轮的 KV。三个读者的两种处理都保留其余层和历史槽，损伤参照本层原生读取。')
    s+='''<p>L6 读 L4 比读 L5 多损失 0.0393 [0.0331, 0.0457]。L9 读 L7 比读 L8 多损失 0.0118 [0.0069, 0.0166]。若每段后两轮都改读首轮，A、B、C 三个阶段分别增损 0.2333、0.1775、0.0552。相邻差异不足以支持每段只写一次。此处尚保留后续融合所需的原 V 槽。</p>
    <h3>在 L5 和 L8，逐轮写入与稀疏写入模型的依赖顺序相反。</h3>'''
    s+=fig('tracks','同一步、同一批文章、同一读者，分别换成前一轮的 K 和 F。每对都相对各自原生计算。Full 是同一个模型，三个 Sparse 分别为只额外写 L2、L5 或 L8 的三组模型。')
    s+=table(['替换位置','稀疏 500','Full 500','稀疏 1,000','Full 1,000','稀疏 3,000','稀疏 6,000'],[[f'L{t}']+[nv(f'{t}_dn_KF',c=c) for c in [f'{arm}-500','full-500',f'{arm}-1000','full-1000',f'{arm}-3000',f'{arm}-6000']] for arm,t in [('base',2),('l5',5),('l8',8)]])
    s+=table(['稀疏减 Full','第 500 步','第 1,000 步','两步间变化，95% 区间'],[[f'L{t}']+[ci(kind+'_dn_KF',c=f'{arm}_{t}') for kind in ['vsD500','vsD1000','did']] for arm,t in [('base',2),('l5',5),('l8',8)]])
    s+='''<p>预测“越稀疏就越依赖保留的写入”没有普遍成立。L5 的两模型差距向负方向扩大，L8 则向正方向扩大。Full 同时改变历史槽数量、门参数与后续读取机会。不同模型对每次写入的依赖会变化，仅凭这些对照不能断定是 Q、融合门中的哪一项学会了适应。</p>
    <h3>真实训练成绩另算</h3>'''
    data=tab('train.csv');fullstep=max(int(r['step']) for r in data if r['full'])
    s+=table(['训练步','累计有效目标','A 加写 L2','B 加写 L5','C 加写 L8','Full'],[[r['step'],f"{int(r['trained']):,}"]+[f'{float(r[k]):.6f}' if r[k] else '尚无对应评估' for k in ['base','l5','l8','full']] for r in data if int(r['step']) in {500,1000,fullstep,3000,6000,int(data[-1]['step'])}])
    s+='''<p>各行对齐同一批 1,047,552 个验证目标，表中是原始 NLL，越低越好。A/B/C 均为五个写点，写入表分别为 01247、01457、01478。三组把同样数量的写入分配到不同位置，后续可用的原 V 来源也会随之变化。StageFirst 的写入表是 0147，截至本次核查未见验证分数，无法给出多写一次对重训的净收益。一次训练的相邻权重不构成独立重复。</p></section>'''
    return s
def close():
    return '''<section id="limits"><p class="kicker">05 &nbsp; / &nbsp; TESTS AND LIMITS</p><h2>哪些假设得到了支持？</h2>
    <p><strong>H1　同一阶段内，越到后面，沿用上轮 KV 的损伤越小。</strong> 如果末轮损伤反超中间轮，普遍递减就站不住。Full 第 500 步的新 256 篇中，A 段 L3 比 L2 多损失 0.00925 [0.00094, 0.01863]。第 1,000 步 A 段差值不稳定。B 段两个训练时点方向一致。实际加写的重训收益仍需单独比较。</p>
    <p><strong>H2　换用旧 F 的代价变小，源于注意力读出变化的绝对量变小。</strong> 如果读出变化增大而损伤下降，单用读取量解释就会失败。L5、L6 提供了该反例。等长交换将判断推进到写回方向与接收位置。尚未定位具体专家或语义。</p>
    <p><strong>H3　稀疏训练会使模型越来越依赖保留的额外写入。</strong> 如果同位置相对 Full 的依赖差距没有普遍扩大，统一的适应解释就应收窄。L5 与 L8 方向相反。用更多训练时点检查这一差异，优先对齐固定历史来源的对照。</p>
    <h3>组会追问　同一阶段的写回为什么还能差这么多？</h3>
    <p>同一阶段共用输出投影，但不会共用全部输入与门值。这里的“写回”指注意力把结果加回隐状态，“写入 KV”指产生一份供注意力读取的记忆。两者在代码中是两个操作。</p>
    <p>固定某层的 Q、K，把注意力矩阵记为 A，原读出为 r，旧内容引起的读出差为 e。把这一层的归一化、门和输出投影合记为 G。只换 F 时，直读 V₀ 的贡献不变。</p>
    <div class="formula">e = A(F<sub>old</sub> − F)<br>δh = G(r + e) − G(r)<br>ΔNLL = ℒ<sub>remaining</sub>(h + δh) − ℒ<sub>remaining</sub>(h)</div>
    <p>h 是原生注意力写回后的状态，剩余网络的其他输入沿用对应轨迹。读出差相近，不保证归一化之后的方向和长度相近。同一个写回误差交给两处剩余计算，也不保证预测损失相近。这两步分别对应第 2 节的测量和交换实验。</p>
    <p><strong>与侧边对话的分工。</strong> 语言结构和投影谱都可能使 K 的主方向重合。本轮投影互换测的是训练好的模型依赖哪套投影。要区分重合的起源，仍需对照真实与随机输入、原始与拉平奇异值的投影。当前最清楚的贡献是追踪差异如何影响预测。</p>
    <h3>研究决策</h3><p>先保留跨阶段投影。对同阶段共享，优先检查旧内容造成的误差如何进入隐状态，再测剩余计算如何影响预测。保留低频词这条独立检验，不靠总体重合度设共享阈值。以后若要调整 V7，先在相同训练进度比较只写各段首轮的对照与加写 L5 的模型，再用全写但限制历史来源的模型，区分当轮更新与长期供后续融合的作用。</p>
    <h3>分析和复核顺序</h3><ol>
    <li>核对训练源、写入层、因果窗口与原生重放。位置 t 用真实的下一词 t+1 计分。输入 128 个词元，局部窗口 256，因此各层理论可见长度一致。无新训练。</li>
    <li>原主测 384 篇共 12,288 个目标，新增 256 篇共 8,192 个目标，写回与频率扩展另用 512 篇共 16,384 个目标。以文章为独立单位做 5,000 次配对重采样。全部区间均为逐项 95%，不校正多重比较，不覆盖不同训练种子的变异。前缀去重不能排除所有训练语料重复。</li>
    <li>Full 的两个权重来自一次早期训练。Base 第 61,036 步用于复核跨阶段投影和谱，不存在可直接干预的原生 L5/L6 两次独立写入。结果不证明三轮最优、训练提速、语义绑定或低频学习受到干扰。</li>
    <li>技术记录保留一次未通过的前缀检查。改变尾部词元时，专家分组改变了浮点矩阵形状。原生和重放的最大偏差均为 0.00011444。固定行数、同批配对两种核验都得到零差，评分时未改变原生计算。</li>
    </ol><p class="hint">资料定位　12 月 21 日 KV 专项第一部分 03:49、05:55 及第二部分 13:20，12 月 23 日会前对接 05:43、07:22。项目主记录 H19 / 1223_write_mechanism。查 paired.csv、cross.csv、spec_estimates.csv、common_estimates.csv、example.csv 和 train.csv。上一轮的学科与主空间检查见 1223_k_overlap。统计和图均来自同名代码目录。研究解释供组会讨论。</p></section></body></html>'''
if __name__=='__main__':(D/'index.html').write_text(core()+sections()+close())
