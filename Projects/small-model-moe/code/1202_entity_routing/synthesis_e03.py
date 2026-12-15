"""Render the final research adjudication from complete, paired E03 metrics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from report_tables import R,M,Q,ML,QL,table,one,ci


def main():
    m=pd.read_csv(M/'metrics.csv');qm=pd.read_csv(Q/'performance.csv');diff=pd.read_csv(Q/'paired_differences.csv')
    ds=pd.read_csv(M/'paired_arms.csv');th=pd.read_csv(M/'threshold_by_seed.csv')
    routes=pd.read_csv(M/'cross_shell_route_transfer.csv');qroutes=pd.read_csv(Q/'routes.csv')
    cache=pd.read_csv(M/'boundary_cache_geometry_ci.csv');leaves=pd.read_csv(M/'interleaf_qo_ci.csv')
    phase=pd.read_csv(M/'phase_candidates_by_seed.csv');w=pd.read_csv(Q/'wikipedia.csv')
    geom=lambda a,t,met:one(cache,arm=a,step=t,op='K',centered=False,metric=met)
    ir=lambda a,met='accuracy',g='rare',d=0:one(m,arm=a,group=g,distance=d,metric=met)
    qr=lambda a,met='accuracy',g='rare',d=0,sc='pred4':one(qm,arm=a,scope=g,distance=d,metric=met,score=sc)
    qd=lambda a,b,met='accuracy',d=0:one(diff,arm=a,control=b,scope='rare',distance=d,metric=met,score='pred4')
    md=lambda a,b,met='accuracy':one(ds,arm=a,baseline=b,group='rare',distance=0,metric=met)
    mr=lambda a,met:one(routes,arm=a,metric=met,baseline=None)
    wiki=lambda a,b='frozen_native':one(w,arm=a,control=b,metric='delta_NLL')
    frac=lambda row:f'{row["mean"]:.2%}'
    all_hit=int(th.first_step.notna().sum()); assert len(th)==30
    t=phase[phase.window=='reported 550-650']
    tall=phase[phase.window=='whole run']
    gate=test_gate_loads()
    assert gate[:3] == [1,1,1]
    lines=['# E03　相关问法共享注意力专家，能否更快学会两跳检索？','',
           f'1. 从零训练的 1,763 万参数微型模型中，真族正交 Q/O、真族末层 MLP 与 Dense 的稀有原题四选准确率依次为 **{frac(ir("G4"))}、{frac(ir("G3"))}、{frac(ir("G1"))}**，30 次训练中 {all_hit} 次达到稀有 70% 门槛，因而本轮没有可核验的省数据倍数。',
           f'2. 微型自动门控把同族的高频与稀有问法送进同一专家的比例为 **{frac(mr("G5gate","same_family"))}**，稀有答题准确率仅 **{frac(ir("G5gate"))}**，Qwen 的三个种子各把全部 4,096 道原题交给单个专家，稀有准确率仍有 **{frac(qr("gate"))}**。',
           f'3. 微型共享 KV 单路的 L5 K 第一方向能量从第 75 步 **{frac(geom("G2",75,"top1"))}** 降至第 575 步 **{frac(geom("G2",575,"top1"))}**，在学长报告的 550–650 步窗口内，**{int((t.joint_count>0).sum())}/30** 次训练同时满足损失、梯度和谱的事前判据，正交惩罚使各叶的 Q 方向接近正交，稀有检索准确率仍在机会水平。',
           f'4. 预训练 Qwen3-0.6B 的真族 Q/O 与真族末层读出的稀有关键编辑双对率相差 **{ci(qd("oracle","readout","key_edit_success"),signed=True)} 个百分点**，相对同负载随机的差为 **{ci(qd("oracle","random_oracle","key_edit_success"),signed=True)}**，其 Wikipedia NLL 相对原模型增加 **{ci(wiki("oracle"),scale=1,digits=3)} nat/词元**，未达到语言建模保持目标。','',
           '## 把“相关”落实到每一道题','',
           '每个人都同时有工作地点、所属队伍、持有物和导师。问天气要先查工作地再查天气，问路线要先查队伍再查方向。一个族的四种自然语言问法需要同种检索。每道题随机重抽档案，族的答案词各不相同。由此得到两个可以独立核查的结果：会选择正确的答案词类，以及能在类内读出随档案改变的具体值。','',
           '训练 16,000 题，验证 2,048 题，独立测试 4,096 题，其中稀有 1,024 题。频次档为 16∶8∶3∶1，四种稀有问法在训练中各有 144、144、144、140 题。模型使用的全部 16 个答案在原分词器中都是单词元，问题中答案词重合为零。即使把人名也算入问句，每一种逐字相同的问句都有等频四个答案，只看问句的最优四选一为 25%。22,144 份档案及实体集合跨划分各不重复，79,488 个文本指纹通过核验。','',
           '每题用原题、关键属性交换、同原题无关交换以及一对严格同位置的无关对照，在 0／+128／+256 三档距离共测 15 个视图。真交换和无关交换均只改变两个属性的归属，保留整个词袋。严格对照的两个编辑词元与关键交换的绝对位置逐一相同。四问法、四候选选取、逐词元核验和三元组原题可直接查看。[数据审计](../data/data_audit.md) · [四族原文](../data/sample_cases.md)','',
           '## 路由目标有多少信号','',
           '在未经任务训练的 Qwen L13 作答前残差上，仅用高频两档 13,716 题学习四类线性读出。四族稀有问法平均 68.65% [21.59%, 99.35%]，只给问句重新拟合为 23.44%。按天气、路线、物品防护、权限拆开，正确率分别为 76.69%、100%、0%、97.92%。物品族 3×256 次稀有识别中有 747 次落入路线族；四个族之间的差异解释了总体区间之宽。','',
           '没有族标签时，原始残差球面四簇的同族跨问法同簇率为 37.99%，异族为 29.19%，差 +8.80 个百分点 [−9.24, +23.49]；用训练均值中心化后为 40.55% 与 27.59%，差 +12.96 [−8.24, +26.36]。任务训练中的聚类组使用热身后的非首位置残差；旧轮 SAE 字典与本轮重新拟合的四个路由中心各有自己的输入口径。[整数计数及负载](../data/routing_cocluster_pair_counts.csv) · [路由先导](../data/routing_probe_metrics.csv)','',
           '## 轨一　相同训练预算下的十个微型模型','',
           '十层、宽 256、四头。共享 KV 采用补充说明中的 L5 生产、L6–L9 读取。各组每题均激活 17,628,448 个可训练参数，每种子从头训练 1,000 步、两遍训练集、32,000 个答案监督词元。通过调整 Consumer 前馈宽度配平活跃参数；四叶模型总存储为 17,825,056，热身聚类还需冻结的路由编码器。每次抽样固定同一批种子与规则族，配对保留同一题上的两个版本。','']
    rows=[]
    for a,n in ML.items():
        hits=int(th[(th.arm==a)&th.first_step.notna()].seed.nunique())
        rows.append([a+' '+n,frac(ir(a,g='high')),frac(ir(a)),frac(ir(a,'key_both')),frac(ir(a,'irrel_both_exact')),frac(ir(a,d=256)),f'{hits}/3'])
    lines+=[table(['微型模型','高频原题','稀有原题','稀有关键双对','稀有同距无关双对','稀有 +256 原题','达到 70% 的种子'],rows),'',
           f'真族 Q/O 相对真族末层的稀有差为 {ci(md("G4","G3"),signed=True)} 个百分点，相对 Dense 为 {ci(md("G4","G1"),signed=True)}，相对同负载随机为 {ci(md("G4","G6oracle"),signed=True)}。Dense 三个种子从 16 个答案里挑词时，各有 4,096/4,096 道选对词类，但只各有 1,024/4,096 道选对具体值；交换关键事实后，三个种子仅有 0、2、0 道改变四选预测。局部词类学会后，频繁与稀有问法仍缺少按当题事实取值的能力。','',
           f'微型 8 维门控同族跨问法与异族同叶率分别为 {frac(mr("G5gate","same_family"))}、{frac(mr("G5gate","different_family"))}，选择性差为 {ci(mr("G5gate","selectivity"),signed=True)} 个百分点；200 步热身后聚类相应为 {frac(mr("G5cluster","same_family"))}、{frac(mr("G5cluster","different_family"))}，差为 {ci(mr("G5cluster","selectivity"),signed=True)}。两种自动路由在实际稀有关键双对上相对于各自同负载随机的差为 {ci(md("G5gate","G6gate","key_both"),signed=True)}、{ci(md("G5cluster","G6cluster","key_both"),signed=True)} 个百分点。三类随机对照分别复用了真族、门控和聚类逐批的实际负载。','',
           '[逐组学习及效率图](fig1_micro_learning_efficiency.png) · [按真实族和问法拆开的门控热图](fig3_routing_heatmaps.png) · [逐步动力学与微型完整报告](micro/results_cn.md)','',
           '## 共享缓存何时改变，读取层从中取出什么','',
           '对固定验证档案的非首词元，取实际送给后层的 K，按平方奇异值计算第一方向占比。单独保存去均值的谱、V 谱、奇异值与平方能量两种归一化的熵有效秩、相邻快照第一方向夹角及前八维重合。以下为 L5 原始 K 的四个固定档案与三个种子。','']
    gr=[]
    for a in ('G1','G2','G4','G4free'):
        gr.append([a,frac(geom(a,75,'top1')),frac(geom(a,575,'top1')),frac(geom(a,1000,'top1')),
                   f'{geom(a,75,"erank_energy")["mean"]:.1f} → {geom(a,575,"erank_energy")["mean"]:.1f}',
                   f'{geom(a,575,"angle_previous")["mean"]:.1f}°',f'{geom(a,575,"overlap8_previous")["mean"]:.3f}'])
    lines+=[table(['组别','第 75 步第一方向','第 575 步','第 1,000 步','能量有效秩 75→575','相邻 25 步夹角（575）','前八维重合（575）'],gr),'',
           f'事前联合筛查在第 75–975 步扫描 37 个中心，全程 {int((tall.joint_count>0).sum())}/30 个种子训练出现合格窗口，历史 550–650 步有 {int((t.joint_count>0).sum())}/30 个。原始师兄实验报告的第 75 步 99.1%、第 575 步 17.6% 和约 186.7 的有效秩属于另一训练设置。本轮每个固定档案的非首词元为 171–183 个，矩阵秩受文档长度限制；实际模型也没有独立的 512 维 KV_up。单靠谱变平不足以推出已学会读取长尾事实。','',
           f'第 1,000 步，正交正则组四片叶的 Q 右子空间重合为 {one(leaves,arm="G4",step=1000,op="Q",metric="overlap16")["mean"]:.4f}，零正则组为 {one(leaves,arm="G4free",step=1000,op="Q",metric="overlap16")["mean"]:.4f}；相同口径的 O 左子空间分别为 {one(leaves,arm="G4",step=1000,op="O",metric="overlap16")["mean"]:.4f}、{one(leaves,arm="G4free",step=1000,op="O",metric="overlap16")["mean"]:.4f}。独立随机 16 维子空间在宽度 256 下的期望重合为 0.0625。正则组减零正则组的 Q 重合差 −0.06785 [−0.06875, −0.06651]，O 重合差 −0.00903 [−0.00970, −0.00841]。作为事后描述，相对共享单路，G4 在 0–575 步的时间平均第一方向能量高 8.02 个百分点 [1.43, 19.00]，平均能量有效秩低 7.65 [5.88, 9.44]。本条件下正则清楚分开了叶参数方向，缓存展开速度与实际查值均未随之提高。','',
           '共享单路 G2 的四个 Consumer 在训练结束时，Q、O 按奇异值归一的有效秩分别从 205.7、205.9 降至 201.9、194.4。在残差空间，层间 Q 右主子空间重合由 0.061 升至 0.216，O 左主子空间由 0.062 升至 0.150。在与缓存相接的坐标，Q 输出侧由 0.0621 升至 0.0737，O 输入侧由 0.0617 升至 0.1676。本任务观察到权重轻度聚焦，未复现学长所述的跨层一致性减弱。[权重与坐标定义](micro/analysis/consumer_cache_coordinate_qo_ci.csv)','',
           '对 128 道固定测试题（每族每种问法八道），在缓存后四层的答前位置分别替换根、叶或整块写入，跑正反向、同位置无关交换与等范数随机方向。全主干 FP32 下，整题关键交换的平均答案分差变化在 G2 为 +0.000110 [−0.000127, +0.000556] nat，在 G4 为 −0.000035 [−0.000102, +0.000026] nat。16 组层／分支同时区间在全主干 FP32 和原始 BF16 的严格保能量随机符号对照下均覆盖零；整题效应接近零使恢复百分比的分母不稳。逐层落点与第一跳、第二跳、同族错值另列，不能给某层冠以固定语义标签。[谱动力学图](fig2_yoco_spectral_dynamics.png) · [真实落点](micro/analysis/patch128_attention_ci.csv) · [层写入干预](micro/analysis/patch128_fp32trunk_simultaneous16.csv) · [BF16 逐坐标保能量复核](micro/analysis/patch128_exactsign_simultaneous16.csv)','',
           '## 轨二　Qwen3-0.6B 学会后，多一步分组带来了什么','',
           '原始 Qwen 检查点有 596,049,920 个参数。三个种子仅用高频两档的问法，各训练共同 L12–L17 Q/K/V 适配 100 步。完整验证集中，第一跳四选 98.81% [98.24%, 99.37%]，全题十六选 93.91% [89.94%, 96.71%]，未见的稀有问法四选 97.14% [95.96%, 98.44%]。这个起点已经超过 70%，专家后训练不具备从零估算省数据倍数的条件。六个迁移组随后从同一种子的同一检查点各训 400 步，每题实际更新预算 155,692 个参数。三个种子共用配置，同一批内做最终词表 FP32 投影。','']
    qrws=[]
    for a,n in QL.items():
        qrws.append([n,frac(qr(a)),frac(qr(a,'key_edit_success')),frac(qr(a,'control_stability_exact_distance')),
                     frac(qr(a,d=128)),frac(qr(a,d=256)),ci(wiki(a),scale=1,digits=3,signed=True)])
    lines+=[table(['模型','稀有原题','关键双对','同距无关双对','+128 原题','+256 原题','Wikipedia ΔNLL 对冻结原模型'],qrws),'',
           '真族 Q/O 与真族末层享有相同族号。比较稀有关键编辑双对，两者在原距、+128、+256 分别为 '+ '、'.join(f'{frac(qr("oracle","key_edit_success",d=d))} 对 {frac(qr("readout","key_edit_success",d=d))}（差 {ci(qd("oracle","readout","key_edit_success",d),signed=True)} 个百分点）' for d in (0,128,256))+'。三个距离上，真族 Q/O 对共享 Q/O 和对自身同负载随机的关键双对差区间均覆盖零。','',
           f'Qwen 的 8 维门控在训练时抽样，三个种子的 12,800 次选择都覆盖四叶；确定性部署在每个种子上将所有 4,096 道原题分给同一叶，叶号依次为 {gate[3]}、{gate[4]}、{gate[5]}。在短距，学习门控相对自身同负载随机的关键双对差为 {ci(qd("gate","random_gate","key_edit_success"),signed=True)} 个百分点。训练时负载均衡不保证部署时按题意分工。','',
           f'Wikipedia 每种子评测相同 72 个摘录、九个细域和 13,824 个目标词元。原始冻结模型 NLL 为 {ci(one(w,arm="frozen_native",control=None,metric="NLL"),scale=1,digits=3)} nat/词元。真族 Q/O 相对共同课程的增量为 {ci(wiki("oracle","course"),scale=1,digits=3,signed=True)}，相对原始模型为 {ci(wiki("oracle"),scale=1,digits=3,signed=True)}。无实体任务族号的文本采用部署门控代理，四个强制读叶及其相同词元结果已保留。[迁移与距离图](fig4_qwen_transfer_distance.png) · [迁移分轨报告](qwen/qwen_summary_cn.md) · [逐个 Wiki 对照](qwen/wikipedia.csv)','',
           '## 完整性与精度复核','',
           '51 次模型训练均有有限监督损失、逐步词元记录、TensorBoard 和可载入的终点权重。四份远程任务正常退出；等排期时使用已挂载的 H100 分区接替一个训练设备。按独立训练计，38 项在远程 H100 整卡、13 项在本地 H100 分区完成，真实硬件逐项登记。独立读取数据和预测后，2,392 项通过，失败与等待均为零。另在 CPU 上严格重新载入 51 个训练终点与 3 个热身编码器，54/54 份状态都与对应模块的键和形状一致，浮点值有限。微型的随机分配与供体逐步同负载达到 9,000/9,000 批，Qwen 为 2,400/2,400 批，Wikipedia 在固定词元列为 1,152/1,152 组完全相同。','',
           '精度以相同隐藏状态下的完整词表 FP32 乘法为主。独立四候选点积在微型的 1,843,200 次测试比较中有 9 次改变首选，在 Qwen 的 1,290,240 次中有 1 次，课程的 6,144 次中有 0 次。Qwen 唯一分歧为种子 29 的末层读出、+128 词元、频次 3 档的第 4051 行，前两名只差 0.00000572 logit；它不属于核心稀有面板。[独立验收](independent_controls/verification_cn.md) · [实际设备与运行回执](../receipts/execution_certificate.md)','',
           '## 一道可逐字复看的错分与正确作答','',
           'Claire 的稀有问法为 “Assess the protective capacity of Claire’s possession. Which peril is it proof against?”。第一跳是 Claire 持有 mask，原档案的答案为 heat，改关键事实后为 fire。同一族的冻结线性分类在三种子中都把这道题归到路线族。然而 Qwen 共同课程仅学高频问法，仍在独立验证的相同稀有防护问法上取得 97.92% 四选一；种子 17 的自动专家在原题与改题均选叶 1 并分别答出 heat、fire。Sean 的天气题在词面差别很大的稀有问法上也选叶 1，对 mist 和改题的 rain 分别给 98.5%、99.5% 的四选金标概率。同一道 Sean 稀有题，微型门控种子 43 的原题和改题也都选叶 2，却始终猜 rain，给 rain 的概率只从 27.39% 变成 27.41%。这两种行为解释了为什么案例中既要看叶号，也要看答案是否随证据改变。[八道完整原文、三元组和路由](cases_1203_cn.md) · [三种子逐题概率](case_predictions.csv)','',
           '## 支持继续推进的认识','',
           'E02 的两跳任务让检索过程共享、答案映射分族，末层读出曾领先。E03 把不同族的证据位置和词汇都换开，并在已学会读取的 Qwen 上看到 Q/O 稳定赢过同族末层读出。两轮的任务、课程和适配方法也同时改变，因此跨轮名次反转不能归因给单一因素。当前成立的是“在这个任务上，适配注意力查询和写回有价值”。“按规则增加四个叶才能取得这份收益”和“谱空间打开就学会了长尾”都还缺少决定性证据。','',
           '下一项值得投入的比较是在一个已通过无提示两跳门槛的共同小底座上，固定读取模块和通用语言损失预算，用同一族的少数例数画真实分组、共享参数和同负载随机的稀有关键编辑学习曲线。05 通用秩一底座预训练维持此前的暂停安排。','',
           '[各实验方法与参数](methods_1203_cn.md) · [全部组别、区间和效率分母](comparisons_1203_cn.md) · [真实运行清单](run_inventory.csv) · [独立验收](independent_controls/scope.csv) · [问题定义](/data/250010109/Research_System/research/small-model-moe/main/problem_anchors/03_spectral_attention_training/anchor_cn.md) · [事前预测与执行日志](/data/250010109/Research_System/research/small-model-moe/main/explore/1202_entity_routing/log.md)']
    (R/'summary_1203_cn.md').write_text('\n'.join(lines)+'\n')


def test_gate_loads():
    lids=[];counts=[]
    for seed in (17,29,43):
        with np.load(Q/f'experts_{seed}'/'d0_orig.npz') as f:
            u,c=np.unique(f['gate__route'],return_counts=True)
            counts.append(len(u));lids.append(int(u[c.argmax()]))
    return counts+lids

if __name__=='__main__':main()
