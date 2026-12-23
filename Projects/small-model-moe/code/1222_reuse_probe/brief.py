"""Offline reading copy. All estimates are taken from the checked CSV files."""
from reuse_figures import *
def table(headers,rows):
 def row(cols,tag='td'):
  return '<tr>'+''.join(f'<{tag}>{s}</{tag}>'for s in cols)+'</tr>'
 return '<div class="scroll"><table><thead>'+row(headers,'th')+'</thead><tbody>'+''.join(row(x) for x in rows)+'</tbody></table></div>'
def sections(s,keys):
 return '　'.join(f'<a href="../../../{L}/{k}_{s}.csv">{v}</a>'for k,v in keys)
def t(r,k='delta'):return fmt(r,k,5)
def cell(r,k=''):return fmt(r,k[:-1] if k else 'delta',5)+' <small>'+ci(r,k)+'</small>'
def val(r,k,d=5):return f'{float(r[k]):.{d}f}'
def high(s,g):return f"{int(point(s,g)['targets']):,}"
def pct(v):return f'{float(v):.2%}'
def avg(s,a,site,k,start=None):
 rs=[float(r[k])for r in tab('p1_blocks',s) if r['arm']==a and r['site']==site and (start is None or int(r['start'])==start)]
 return sum(rs)/len(rs)
def bars(s,k,site):
 a,b=[[float(r[k])for r in tab('p1_blocks',s) if r['arm']==arm and r['site']==site]for arm in ['base','reuse']]
 return f'{sum(y>x for x,y in zip(a,b))}/{len(a)}'
def off(s,arm):return find(tab('p0_offsets',s),group=3,effect=arm)
def fx(s,name,g=3,w='p2_cross',m='nll'):return find(tab(w,s),group=g,effect=name,measure=m)
def rd(s,m,j):return find(tab('p2_reads',s),group=5,measure=m,layer=j)
def mod(s,m):return grad(s,m,'p3_module')
def split(s,m):return grad(s,m,'p3_split')
def direct(s,g,source='H'):return grad(s,g,source=source)
def cos(s,mod='all'):return find(tab('p3_grad',s),high='H',module=mod,metric='contribution')
def series(rows,names):
 return table(names,rows)
def report(steps,intro,verdict):
 s=steps[-1]
 spec=['0–50% · H','50–80%','80–95%','95–99% · T','99–100%','全体']
 def mainrow(g):
  r=point(s,g)
  return [spec[g],high(s,g),val(r,'base'),val(r,'reuse'),cell(r),t(point(s,g,'mass')),t(point(s,g,'within'))]
 def blk(site,a,label,at=None):
  z=lambda k:avg(s,a,site,k,at)
  return [label,a.title(),pct(z('center_top8')),f"{z('center_erank'):.1f}",pct(z('held_top8')),pct(z('in_b0')),pct(z('in_b3')),pct(z('out_b0')),pct(z('out_b3'))]
 def row3(label,r):return [label,cell(r,'base_'),cell(r,'reuse_'),cell(r)]
 def short3(label,r):return [label,t(r,'base'),t(r,'reuse'),cell(r)]
 def byfreq(q):
  r=point(q)
  return [f'{q:,}',t(point(q,5)),t(point(q,0)),cell(r),t(point(q,k='mass')),cell(point(q,k='within')),t(point(q,4))]
 def window(q):return find(tab('p0_common512',q),group=3,measure='nll')
 def rank(m,k):
  r=point(s,k=m)
  return [k,val(r,'base'),val(r,'reuse'),cell(r)]
 def mr(arm,tag):
  return [f'{arm} · {tag}',cell(fx(s,arm+'_'+tag,5,'p2_effects')),cell(fx(s,arm+'_'+tag,3,'p2_effects'))]
 def md(j):
  z=lambda key:rd(s,key,j)
  return [f'L{j}',f"L{ {3:2,6:5,9:7}[j] }"]+[val(z(k),'base',3)+' → '+val(z(k),'reuse',3)for k in ['gate','direct_write','fused_write','direct_read_cos','fused_read_cos']]
 def rnk(name,title,metric='within_top1'):
  a=find(tab('p2_ranks',15259),condition=name,measure=metric)
  z=float(a['estimate'])
  return [title,f"{int(a['hits']):,}",f"{z:.3%}",f"[{float(a['lo']):.3%}, {float(a['hi']):.3%}]"]
 def hcase(k):
  r=mod(s,k+'_T')
  return [k]+[t(mod(s,k+'_size'),a)for a in ['base','reuse']]+[t(mod(s,k+'_H'),a)for a in ['base','reuse']]+[t(r,a)for a in ['base','reuse']]
 def note(t):return '<p class="call">'+t+'</p>'
 def links(q):
  return f'<p><b>{q:,} 步</b>　'+sections(q,[('p0','分组'),('p0_offsets','偏置'),('p0_common512','同样本'),('p1','谱'),('p1_blocks','分段'),('p2_cross','交叉切换'),('p2_effects','逐层'),('p2_reads','两路读出'),('p3_grad','梯度'),('p3_step','一步'),('p3_split','目标拆分'),('p3_module','共享专家'),('p3_ratio','收益比例')])+'</p>'
 p1header=['测点','模型','拟合前八','有效秩','复核前八','输入 H','输入 T','目标 H','目标 T']
 nrow=int(point(s)['n_rows'])
 per=int(rd(s,'gate',3)['n_rows'])
 pp=int(direct(s,'delta_T')['n_pairs'])
 def counts(q,key):
  r=read(O/f'base{q}_finite.csv')
  return sum(int(t[key])for t in r if t['source']=='H'and t['eta']=='0.01')
 a=fig1(steps);b=fig2(s);z=fig3(steps)
 html=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>V7 读出复用与低频词预测</title>
<style>
*{{box-sizing:border-box}}html{{background:#f2f5f8;color:#152841;font:17px/1.78 system-ui,"Noto Sans CJK SC",sans-serif}}body{{max-width:1130px;margin:0 auto;background:white;padding:4%}}a{{color:#2655a4;text-underline-offset:4px}}h1,h2,h3{{line-height:1.42;letter-spacing:-.02em}}h1{{font-size:clamp(1.85rem,4vw,2.4rem);margin:.35em 0}}h2{{border-top:2px solid #dae5ec;padding-top:1.1em;margin-top:2.2em;font-size:1.48rem}}h3{{margin-top:1.6em;font-size:1.16rem}}p{{max-width:53em}}nav{{display:flex;flex-wrap:wrap;gap:.4em 1.1em;margin:1em 0}}b,.key{{color:#006961}}.key{{font-weight:700;letter-spacing:.05em;font-size:.9rem}}.call{{max-width:none;background:#eaf7f4;border-left:4px solid #00796f;padding:14px 18px}}.subtitle,small,figcaption{{color:#485e74}}small{{font-size:.89em;display:block}}.scroll,figure{{max-width:100%;overflow-x:auto;margin:1.2em 0}}figure svg{{display:block;width:100%;height:auto;min-width:865px}}figcaption{{font-size:.9rem}}table{{font-size:.88rem;font-variant-numeric:tabular-nums;border-collapse:collapse;width:100%;white-space:nowrap}}td,th{{padding:9px 12px;text-align:right;border-bottom:1px solid #e0e6eb}}td:first-child,th:first-child{{text-align:left}}thead{{color:#17385d;background:#e9f0f6}}tbody tr:nth-child(even){{background:#f6f9fb}}details{{border:1px solid #dce8f0;padding:.75em 1em;margin:1em 0;border-radius:6px}}summary{{cursor:pointer;color:#2655a4;font-weight:650}}.equation{{padding:.8em;text-align:center;background:#f4f6fb;font-weight:600}}@media(max-width:680px){{html{{font-size:16px}}body{{padding:1rem}}.scroll,figure{{border-right:2px solid #e1e8ee}}}}@media print{{html{{font-size:13px}}figure svg{{min-width:0}}table{{white-space:normal;font-size:10px}}td,th{{padding:4px}}figure,table{{break-inside:avoid}}}}
</style></head><body>
<header><div class="key">LOOP TRANSFORMER　 /　V7 D384　 /　{len(steps)} 个同步检查点</div>
<h1>复用直读结果怎样影响低频词预测？</h1>
<p class="subtitle">Base 与 Reuse 从相同权重出发。主对照取第 {s:,} 步，累计 {s*130944:,} 个有效训练目标。每种架构各一个种子，均为 42。</p>
{note(intro)}
<nav><a href="#p0">P0 低频收益</a><a href="#p1">P1 主要方向</a><a href="#p2">P2 读出与权重</a><a href="#p3">P3 高频更新</a><a href="#data">核查数据</a></nav>
<p>两版都在 L0、L1、L2、L4、L7 写入 KV。区别仅在 L3、L6、L9 的 V₀ 直读支路。Base 用本层注意力权重读取 V₀，Reuse 沿用 L2、L5、L7 已经读出的门控前向量。当前层依然计算 QK、重读融合值 F，并运行本层门控和专家。因此本对照只能检验读出复用，不能决定多久写一次 KV 或跨阶段复用 KV 的边界。</p>
<p>把词表按训练词频从高到低排列，按累计出现次数分五组。高频 H 为前 50% 出现次数对应的 153 个词元，较低频 T 为 95%–99% 对应的 17,758 个词元，最稀有的 1% 另列。按真实下一个词所属组评分。全文损失为平均负对数概率 NLL，单位为 nat，越低越好。差值默认 Reuse 减 Base。方括号给出配对 95% 重抽区间。</p></header>
<p>在线验证中，从 6,000 到 15,000 步的 19 个共同评估点，H 全部更差，T 全部更好。总体均值差为 −0.000010，Reuse 在其中 10 个点更好。观察窗口是看过数据之后选定的。各点共用文本，也来自同一条训练轨迹。<a href="../../../{L}/online_to_15000.csv">逐步数据</a></p>
<h2 id="p0">P0　模型把更多概率分给低频组，还是更会在组内选词？</h2>
<p>举例说明。假设一个词属于 T 组。模型分给 T 的概率从 4% 升到 5%，该词在 T 内的份额仍是 10%，其总概率就会从 0.4% 升到 0.5%。预测损失下降了，组内排名没变。</p>
<div class="equation">−log p(y | x) = −log p(G | x) − log p(y | G, x)</div>
<p>G 是答案 y 所在的词频组。第一项把该组所有候选词的预测概率相加再取负对数。第二项仅在组内重新归一化，衡量给定正确组之后的选词能力。两项相加精确等于原损失。</p>
<figure>{a}</figure><figcaption>每个训练点从上到下依次为 T 的总损失、组概率项和组内项。基线为零。三个点复用相同的验证行起点，早期两点取 512 行，主对照取 {nrow} 行。窄屏可横向滑动。</figcaption>
{note(verdict[0])}
{table(['训练步','全体','H','T','T 组概率项','T 组内项','最稀有 1%'],[byfreq(q) for q in steps])}
<h3>主对照的五组原始均值</h3>
{table(['累计词频','目标数','Base','Reuse','总差值','组概率项','组内项'],[mainrow(g) for g in range(6)])}
<details open><summary>组内准确率、排名与不同验证行</summary><p>排名越小越好。Top 项报告正确比例，增量为 0.01 代表一个百分点。并列第一按命中计。</p>
{table(['T 组指标','Base','Reuse','差值'],[rank(k,u) for k,u in [('rank','全词表平均排名'),('top1','全词表 Top 1'),('top5','全词表 Top 5'),('within_rank','组内平均排名'),('within_top1','组内 Top 1'),('within_top5','组内 Top 5')]])}
{table(['步数','原验证行 T','相同 512 行 T','完整复核行 T','每八行重抽 T'],[[f'{q:,}',cell(point(q,panel='seen')),cell(window(q)),cell(point(q)),cell(point(q,block=8))] for q in steps])}
</details>
<h3>固定的词频偏好能解释多少？</h3>
<p>为 Base 的五组词各加一个固定 logit 偏置，拟合时匹配 Reuse 在原 1,024 行上的平均预测组概率，不看正确答案。组内相对顺序完全不变。再到不同验证行复核。表中只看 T 的组概率项。</p>
{table(['步数','原差距','只加固定偏置','剩余差距'],[[f'{q:,}',cell(off(q,'Reuse-Base')),cell(off(q,'offset-Base')),cell(off(q,'Reuse-offset'))] for q in steps])}
<p>{verdict[1]} 剩余差别还可能来自上下文、词类或置信度。这里没有识别特定语义。</p>
'''
 html+=f'''
<h2 id="p1">P1　深层表征是否减少了对主要方向的依赖？</h2>
<p>在每层、每版模型内部独立找出方差最大的八个方向。对每个 256 行区段，前 128 行拟合均值和方向，后 128 行复核。每四个位置取一个。前八占比指投影的平方和除以该组的总平方和。有效秩越低，说明方差越集中。下表对 L7–L9 和各个区段等权平均。不同模型用各自的方向，不能由占比推断方向相同。</p>
{table(p1header,[blk(site,arm,label) for site,label in [('residual','层末残差'),('attention','注意力写回')] for arm in ['base','reuse']])}
{note(verdict[2])}
<p>“输入 H”按当前读入的词分组。“目标 H”按下一词分组。它们可能给出相反判断。复核样本上，Reuse 的残差前八占比在 {bars(s,'held_top8','residual')} 段高于 Base，注意力写回为 {bars(s,'held_top8','attention')} 段。各段共享同一个训练种子。</p>
<details><summary>先定的前 256 行及跨训练步复核</summary>
{table(p1header,[blk(site,arm,label,0)for site,label in [('residual','层末残差'),('attention','注意力写回')] for arm in ['base','reuse']])}
{table(['步数','残差 · Base','残差 · Reuse','写回 · Base','写回 · Reuse'],[[f'{q:,}']+[pct(avg(q,a,k,'held_top8'))for k in ['residual','attention']for a in ['base','reuse']]for q in steps])}
<h3>阶段 C 的参数谱</h3>
{table(['矩阵','B 前八占比','R 前八占比','B 有效秩','R 有效秩'],[[m]+[pct(find(tab('p1',s),layer='C',site=m,arm=arm)['raw_top8']) for arm in ['base','reuse']]+[val(find(tab('p1',s),layer='C',site=m,arm=arm),'raw_erank',1)for arm in ['base','reuse']] for m in ['Q','K','V','O','shared_W2']])}
<p>矩阵占比使用平方奇异值，未做中心化。原始 CSV 另含逐层测量和 A、B 阶段参数谱。参数谱不衡量模型在特定输入上的实际读取。要验证公共方向如何影响学习，仍需直接干预方向。</p></details>
<h2 id="p2">P2　切换一次读出，能否复现训练后的模型差异？</h2>
<p>在相同的 {nrow:,} 行文本上交叉使用两套训练权重和两种直读规则。以 B 和 R 表示 Base 和 Reuse 权重。原生 B 每次新读，原生 R 在三层沿用旧读出。下表每一行保留其中一个条件。</p>
{table(['比较条件','所有目标','T 组','T 组概率项','T 组内'],[[lab,cell(fx(s,k,5)),cell(fx(s,k)),t(fx(s,k,m='mass')),cell(fx(s,k,m='within'))]for k,lab in [('R_on-B_off','两套原生模型 · R 减 B'),('B_on-B_off','B 权重 · 复用减新读'),('R_on-R_off','R 权重 · 复用减新读'),('R_off-B_off','两边新读 · R 减 B'),('R_on-B_on','两边复用 · R 减 B'),('train_x_rule','复用效应之差 · R 减 B')]])}
{note(verdict[3])}
<figure>{z}</figure><figcaption>同一套权重只改直读规则。蓝色为 Base 权重，绿色为 Reuse 权重。两种权重下的组内效应之差从 −0.00052、−0.00120 到 −0.00376。各点来自同一对训练轨迹，不能断言随训练必然增强。</figcaption>
<p>用 B 权重切换规则的影响，加上两边复用时的权重差，恰好等于原生差距。另一条路径也成立。这是对已训练模型的分解。权重差还包含同一种子下训练轨迹的分化。</p>
<h3>复核 148 个净增命中</h3>
<p>事后检查。只在 41,956 个 T 目标中比较组内第一名。前四行是原始命中，后四行是同一批目标中前一条件减后一条件得到的净增命中。差值可以包含一些词变对、另一些词变错。</p>
{table(['权重与规则','命中或净增','准确率或差值','95% 区间'],[rnk(name,title)for name,title in [('B_off','B 权重 · 新读'),('B_on','B 权重 · 复用'),('R_off','R 权重 · 新读'),('R_on','R 权重 · 复用'),('B_on-B_off','B 权重 · 复用减新读'),('R_on-R_off','R 权重 · 复用减新读'),('R_off-B_off','两边新读 · R 减 B'),('R_on-B_on','两边复用 · R 减 B')]])}
{note(verdict[7])}
<h3>两条支路都能复用吗？</h3>
<p>仅在复核前 {per} 行做逐层切换。oldF 保持各自原生直读规则，把三处融合值 F 的注意力读出改为早先的结果。两条路都保留当前门控。正值代表相对各自原生规则受损。</p>
{table(['权重与切换位置','所有目标增损','T 增损'],[mr(arm,tag) for tag in ['at3','at6','at9','oldF']for arm in ['B','R']])}
<p>同一子集上，把三个直读位置同时切换，B 增损 {cell(fx(s,'B_on-B_off',5,'p2_effects'))}，R 增损 {cell(fx(s,'R_off-R_on',5,'p2_effects'))}。逐层数值不要求相加。oldF 干预测量依赖程度，替换后的分布可能不同于训练。</p>
<details><summary>门控、实际写回大小与当前读出和旧读出的余弦</summary>
{table(['当前','来源','直读门均值','直读写回范数','融合写回范数','直读余弦','融合余弦'],[md(j)for j in [3,6,9]])}
<p>箭头从 B 到 R。门值在头间平均，范数是输出投影后每个词位的 L2 长度再平均。余弦在同一种模型内比较两次未经门控的读出。支路的方向可能抵消，输出大小无法直接换算成预测收益。</p></details>
<h2 id="p3">P3　高频更新为什么会伤到低频词？</h2>
<p>每次取一批样本，仅用 H 组的目标计算梯度，沿负梯度走欧氏长度 0.01 的一步，再在另一批样本上测 T 的损失变化。最后恢复全部权重。主对照使用 {pp} 个互不重叠的批对，每批四行、每行前 512 个词。接收批共 {counts(s,'eval_H'):,} 个 H 和 {counts(s,'eval_T'):,} 个 T 目标。各批对等权。</p>
<figure>{b}</figure>
<figcaption>从上到下依次为完整高频损失、把高频目标数抽到与 T 相同、仅提高高频组总概率、仅训练高频组内选词。每一组单独归一到同样长度。横轴大于零表示低频预测受损。各模型图上区间来自各自的批对，配对差异见下表。</figcaption>
{note(verdict[4])}
{table(['更新或接收指标','Base','Reuse','Reuse 减 Base'],[
 short3('H 更新后 H 损失',direct(s,'delta_H')),short3('H 更新后 T 损失',direct(s,'delta_T')),
 short3('其中 T 的组概率项',direct(s,'delta_Tmass')),short3('其中 T 的组内项',direct(s,'delta_Tin')),
 short3('匹配数量后 H 对 T',direct(s,'delta_T','equalH')),
 short3('T 更新后 H 损失',direct(s,'delta_H','T')),short3('T 更新后 T 损失',direct(s,'delta_T','T'))])}
<p>同样步长对两模型的 H 改善可能不同。以 T 平均增损除以 H 平均降损，两者单位相同。下表由已经得到的效果换算，只作尺度检查，没有强制两次更新得到相同 H 收益。</p>
{table(['训练步','Base 每单位代价','Reuse 每单位代价','代价差'],[short3(f'{q:,}',find(tab('p3_ratio',q),subset='all')) for q in steps])}
<h3>进一步区分高频组的两个更新目标</h3>
{table(['对 T 的影响','Base','Reuse','配对差'],[row3(k,split(s,m))for k,m in [('只提高高频组概率','Hm_to_T'),('只优化高频组内选词','Hi_to_T'),('两种干预的差','Hm_minus_Hi_to_T')]])}
<p>这两种更新分别使用自己的梯度范数。数值不能直接相加。两组在每个输入下都争夺总和为 1 的概率，但某批高频目标的更新是否在另一批文本上损害 T，仍取决于模型如何泛化这次更新。</p>
<details><summary>同批梯度的余弦可以精确分解</summary>
<p>把同一批文本上的 H 和 T 梯度分别拆为组概率项和组内项。四个内积统一除以两个完整梯度的范数乘积，加和等于原余弦。负值表示这两部分在同批更新上的方向冲突。负余弦与另一批样本的损伤需要分别验证。</p>
{table(['高频梯度 × 较低频梯度','Base','Reuse','差值'],[short3('完整余弦',cos(s))]+[short3(k,split(s,m))for k,m in [('组概率 × 组概率','Hm_Tm'),('组概率 × 组内','Hm_Ti'),('组内 × 组概率','Hi_Tm'),('组内 × 组内','Hi_Ti')]])}
{table(['参数组对完整余弦的贡献','Base','Reuse','差值'],[short3(m,cos(s,m)) for m in ['shared_expert','routed_experts','QK','VO','tokmix','tied_embedding','gates_norm','router']])}
</details>
<h3>只保留共享专家上的更新</h3>
<p>把完整一步按参数拆开，shared 保留共享专家及其门控的那部分，other 保留其余参数。两份更新保留各自实际长度，不重新归一。表中 H 和 T 均在另一批文本上测量。</p>
{table(['更新部分','B 步长','R 步长','B 对 H','R 对 H','B 对 T','R 对 T'],[hcase(k)for k in ['shared','other','all']])}
<p>对 T 的“共享专家减其余参数”为 Base {cell(mod(s,'diff_T'),'base_')}，Reuse {cell(mod(s,'diff_T'),'reuse_')}。完整增损减去两份单独增损的余项分别为 {t(mod(s,'interaction_T'),'base')} 和 {t(mod(s,'interaction_T'),'reuse')}。</p>
{note(verdict[5])}
<details><summary>三个时间点的同口径复核</summary>
{table(['步数','批对','H 对 T · B','H 对 T · R','损伤差','B 组内更新对 T','R 组内更新对 T'],[[f'{q:,}',direct(q,'delta_T')['n_pairs'],t(direct(q,'delta_T'),'base'),t(direct(q,'delta_T'),'reuse'),cell(direct(q,'delta_T')),t(split(q,'Hi_to_T'),'base'),t(split(q,'Hi_to_T'),'reuse')] for q in steps])}
<p>仅首两对设半步技术检查。所有参数都在内存副本中恢复。局部梯度探针没有模拟训练中的动量、预条件和专家优化，因此不能据此断言真实训练提速或受阻。</p></details>
<h2>这次对照能决定什么？</h2>
{note(verdict[6])}
<p>如果要继续检验公共方向的作用，优先在同一批样本上保持高频组概率项不变，再比较抑制实测公共方向与移除等能量随机方向后，另一批低频目标的组内选词损失。只有特定方向的干预稳定改善组内项，才值得推进“公共表征干扰低频辨别”这条解释。</p>
<h2 id="data">数据与复核入口</h2>
<p>主对照每个模型的普通验证行 0–1023，复核行 1024–2047。每行 1,023 个因果预测目标。早期两个点的复核用 1024–1535 行，逐层干预用前 128 行。梯度检查从 2048–4095 行中无放回抽取。按行或批对配对重抽 3,000 次，种子 122223。没有跨训练种子区间，也未校正多个比较。验证行可能来自同一文章。</p>
<p>同一 FP32 参考实现重放，自检原始前向与因果性。3,000 和 6,000 步对齐训练日志的 BF16 验证，整体平均差的绝对值低于 0.0001。第 15,259 步按同步权重重放，不用第 15,000 步的在线指标代替。P0 偏置、谱分段复核、扩大交叉切换样本和 P3 两项分解为早期结果后添加的诊断。</p>
<p><a href="../../../{L}/protocol.md">事先约定</a>　<a href="../../../{L}/log.md">执行与验收</a>　<a href="../../../Projects/small-model-moe/code/1222_reuse_probe/">源代码</a>　<a href="../v7_reuse/frequency_trends.html">此前在线曲线</a></p>
<p><a href="../../../{L}/reproduction.md">复核步骤</a>　<a href="../../../{L}/p2_ranks_15259.csv">四种组合的命中数</a>　<a href="../../../{L}/p2_top.md">事后命中对照的约定</a></p>
{''.join(links(q) for q in steps)}
<p class="subtitle">图和主要数据已内嵌，可离线阅读。原始 CSV 与脚本链接需要访问项目目录。CSV 组号 0–4 按词频由高到低，5 代表全体。</p>
</body></html>'''
 (out/'index.html').write_text(html)
