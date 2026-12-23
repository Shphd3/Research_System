"""Short projection decks. One measured result and its test per page."""
from reports21 import *
def decks():
    A=[
    ('A1_web','解释恒杰中段共享 KV 的代价','在每轮写入的模型里，L6 读 L5 比再退到 L4 损失更小',
     'H3 的起点','若旧记忆足够，固定 L6 后，读 L4 或 L5 应当没有差别。',
     '只改 L6 读哪份缓存。查询、窗口、V0 直读和后续计算规则不变。',
     '每篇看末 32 个预测目标。右图比较同一读取层，排除了 L5 和 L6 本来就不同的干扰。',
     '网页上确实有更新收益。下一步要分清是定位变了，还是读到的内容变了。','web.csv'),
    ('A10_mix','分开“读哪里”和“读到什么”','在这批网页上，换新融合值的收益大于换新键',
     'S9 的预测','如果只改旧值的比例就够，保留当前权重、把新值 V5 换成 V4 应无损。',
     '左图交叉搭配 K4、K5 和 F4、F5。右图固定 K5，将 F 的更新拆成加入新 V5 和重配旧值。',
     '第 6,000 步，保留新权重，只把 V5 换成 V4，187/256 篇损失增加，平均多损失 0.03543 nat/目标。',
     '要保留的功能包括重配旧值和使用新值。还没测过这两种功能能否由更便宜的写法实现。','web_mix.csv'),
    ('A2_time','先检验模型是否认识题意','Base 能分学科，但何时能分考点取决于问法',
     'P0 的预测','如果测到稳定能力，同题改写和换答法后，首次观察到的时点应当接近。',
     '同一题分别问数学还是物理、代数还是微积分、矩阵还是多项式。主卷 256 个题族，各有两种措辞。',
     '第 3,000 步，考点相对排序正确 173/256，两题都对仅 7/256。第 15,259 步主问法的考点命中才首次过线。',
     '拿掉列表，第 1,000 步就能过线。打乱题干词序，第 3,000 步仍排对 173/256。关键词本身可能提供大量线索。','timing.csv'),
    ('A4_prompt','检验新写入是否专门改善考点判断','两个检查点上，换成等长指令都会让考点分差收益变号',
     'H3 的预测','若新写入优先保住考点，两个问法都应得益，难度配平后也应保留优势。',
     '题干和评分答案相同。将考点名称列表换成等长指令。两步、两种问法下，原模型均通过能力检查。',
     '先看右图。第 6,000 步，读 L5 相比读 L4，列名称提高 0.0414 nat，等长指令降低 0.0605。左图命中变化均跨零。',
     '第 3,000 步列名称多答对 24/512，换指令少答对 22/512。不能把一个问法的收益拿来定写入间隔。','format_effects.csv'),
    ('A3_probe','备查 · 外接读出和模型行为','F1 到 F2 的学科相对优势，主要来自考点读出下降',
     'H1 的预测','若学科相对更易读，学科准确率的变化应大于考点。反向就推翻这一预测。',
     '先在一批题的第一种措辞上拟合分类器，读另一批题的第二种措辞。之后对调两种措辞。',
     '学科 +0.39 个百分点，考点 −5.86。相差 6.25 [2.73, 9.96] 个百分点。只看末词时，差的区间跨零。',
     '简单词袋也有 82.03% 的考点读出率。不能从可读性断言模型形成了新的抽象。','probe_deltas.csv'),
    ('A6_case','备查 · 第 8 题，两种措辞','只换题干的 KV，没有让这道题改对',
     'S1 的预测','如果纠正来自题干位置的更新，单独替换它们应该把答案推向矩阵分析。',
     '一个五维到三维的映射，秩为二，问零空间维数。这里只问考点是矩阵还是多项式。',
     '措辞甲只改题干仍是负分差。只改题干外就变正。提示位置可以读取题干，也可能携带题意。',
     '这是一道示例。全卷 256 个题族里，两个措辞同时由错转对有 6 族，同时转错有 2 族。','examples.csv')]
    A.insert(3,('A11_pair','同一输出头 · 不用外接分类器','数学题排得比物理题更像数学，仍可能两道都答数学',
     'P0 的竞争解释','若答错来自学科区分消失，数学题和物理题的相对排序也应变差。',
     '横轴是物理题偏向数学的分数，纵轴是数学题偏向数学的分数。斜线上方排对，左上绿色区才是两题都对。',
     '第 6,000 步，排序对 253/256。单题对 311/512。从另一些题估计平均偏好，校正后是 465/512。',
     '线性映射题得 +1.116，耦合摆题得 +0.117。它给两题都选数学。校正结果不能算成原模型自己答对。','field_pairs.csv'))
    A.insert(3,('A12_gain','H3 · 同一读取层的两类判断','第 6,000 步，更新一次 KV 增强考点分差，但没有同步提高学科分差',
     'H3 的预测','如果新写入额外支持考点，考点的收益应为正，且高于学科。只出现相对差还不够。',
     '始终固定 Full 的 L6。按完整模型分差配平。对比读 L5 与读 L4 的正确答案优势，正数代表提升。',
     '第 3,000 步，配平后考点区间跨零。第 6,000 步，考点 +0.0567，学科 −0.0382，差 +0.0949 nat。',
     '橙色为测后核查。扣掉名称偏好变化，考点仍多 0.0495，学科变化的区间跨零。不能说改善考点牺牲了学科。','matched.csv'))
    B=[
    ('B1_bags','睿钧会前提议 · 区分两种重合','同层换题能看出同科优势，同包换层看不到这个优势',
     '重合假设','若同科让记忆跨层更稳定，同科包的 K1、K2 应更接近。',
     '每包八题，每题取前 20 个词元。逐头比较前八个主要方向。两批分别有 512 和 256 题。',
     '上面固定 K2 换题，同科优势约 11 个百分点。下面固定题包换层，优势变成略低于零。',
     '同科题在同一坐标里相似，不能由此推断这些题在下一次写入时更适合沿用旧 K。','bag_summary.csv'),
    ('B2_spectrum','区分题材相似和投影影响','没有共同题意的两组噪声，经过同一投影也能出现重合',
     '竞争解释','若相似性全由语义决定，固定输入只调平投影的奇异值，不应系统改变重合。',
     '保留矩阵主方向和总平方和，只调整各方向被放大的强弱。分开看真实输入和独立噪声。',
     '64 对独立噪声，重合从 33.98% 到 12.79%。真实输入也下降，调平后仍有明显重合。',
     '参数偏好能贡献几何重合。不能把两者的差直接换算成语义占比。','noise.csv'),
    ('B3_read','检查真实 Q 用了什么','配平注意力改变量后，未看到高低重合方向分别负责学科和考点',
     'H2 的预测','削弱高组应更伤学科，削弱低组应更伤考点。两级同向就不支持这项分工。',
     '在 L2 最后一个提问位置，削弱 Q 和题干 K 沿每组四个方向的内积，保留两条 V 路径。',
     '完整去除时高组改动更大。把改动量拉齐后，两级分差损伤的组间差都跨零。仅覆盖一个查询位置。',
     '方向有多像和模型是否用到它，需要分别测量。再看实际换回旧系数的代价。','effects.csv'),
    ('B8_repair','备查 · 从相似度到写入需求','高重合方向的更新对两类判断的作用随训练改变',
     'S6 的预测','如果只有低重合方向承载考点更新，补回它对考点的帮助应更大。',
     'Full 的 L6 保留 F5，从 K4 开始，只补回 K5 在一组方向上的变化。两组注意力移动量相同。',
     '学科上，补高组比补低组在第 3,000 步更有利，第 6,000 步却少恢复 0.00357 nat。考点上也看不到低组稳定占优。',
     '写入位置不能只按方向重合决定。方向相同，每个词在这个方向上的系数仍然可能改变。','shares.csv')]
    B.insert(3,('B6_signal','把几何重合和实际代价连起来','重合少的文章，沿用旧 K 的损失并没有稳定更大',
     '写入判断','若主空间变化足以指示哪些文章应写入，重合越低，换旧的损失应越大。',
     '相同 256 篇网页，先用前 96 个位置算重合。保持新 F，改读旧 K，测末 32 个预测目标。',
     '横轴是秩相关。Full 第 6,000 步为 −0.063，去均值后为 +0.002。四行的区间都包含零。',
     '同科重合是可靠的分组现象。要判断能否复用，还要看实际查询如何读取各位置的系数。','shares_signal.csv'))
    return [('A',A[:7]+[B[2]]+A[7:]),('B',B)]
CSS="""
*{box-sizing:border-box}body{margin:0;font:24px/1.53 'Noto Sans CJK SC',sans-serif;color:#14283f;background:#fff;-webkit-print-color-adjust:exact}
@page{size:1520px 855px;margin:0}
article{width:1520px;height:855px;position:relative;padding:35px 48px 0;break-after:page}article:last-child{break-after:auto}
header,.foot{display:flex;align-items:center;gap:24px}
header{font-size:22px;color:#3657b5}b.tag{border-radius:6px;color:white;background:#14283f;font-size:17px;letter-spacing:.07em;padding:6px 14px}
header small,.foot{color:#506378}header small{margin-left:auto;font:600 19px Arial}
h1{font-size:40px;letter-spacing:-.015em;line-height:1.36;margin:17px 0 19px}
main{display:grid;grid-template-columns:1034px 1fr;gap:34px;align-items:center;border-top:2px solid #d9e2eb;padding-top:16px;height:560px}
main>div{border:1px solid #d9e2eb;border-radius:12px}
svg{display:block;width:100%}
aside{font-size:22px}aside b{font-size:19px;color:#00796f}aside p{margin:4px 0 19px}
.note{background:#e8f4f1;border-left:6px solid #00796f;position:absolute;top:732px;left:48px;right:48px;padding:12px 21px;color:#073f45;font-size:23px}
.foot{position:absolute;bottom:22px;left:48px;right:48px;justify-content:space-between;font:18px Arial}
"""
def make(tag,blocks):
    ss=[]
    for j,(name,purpose,title,h,hyp,go,measure,note,source)in enumerate(blocks,1):
        f=(R/(name+'.svg')).read_text()
        ss.append(f"""<article><header><b class="tag">V7 LOOP &nbsp;/&nbsp; {tag}</b><span>目的　{purpose}</span><small>12.23　 ·　{j:02} / {len(blocks):02}</small></header>
<h1>{title}</h1><main><div>{f}</div><aside><b>{h}</b><p>{hyp}</p><b>1　怎么测</b><p>{go}</p><b>2　怎么看</b><p>{measure}</p></aside></main>
<div class="note">{note}</div><div class="foot"><span>H21 / E21　 ·　V7 d384　 ·　Frozen checkpoints　 ·　{source}</span><span>{name}.svg</span></div></article>""")
    p=Z/f'brief{tag}.html'
    p.write_text(f'<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><title>组会简报 {tag} · V7 读取与写入</title><style>{CSS}</style><body>'+''.join(ss)+'</body></html>')
if __name__=='__main__':
    for t,b in decks():make(t,b)
