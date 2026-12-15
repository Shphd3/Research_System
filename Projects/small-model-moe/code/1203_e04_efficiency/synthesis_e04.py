"""Resolve the four decisions after both the original and person-balanced checks."""
from pathlib import Path
import json
import math
import os
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
from report_e04 import R,Q,B,BL,MAIN,FORM,CODE,ARMS,NAMES,MN,SEEDS,main,ratio_text,cost,fmt,pct,cond

def read(p):return json.loads(p.read_text())
def interval(x):
    return f'{100*x.paired_drop:+.1f} pp [{100*x.low95:+.1f}, {100*x.high95:+.1f}]'
def micro_repair_section():
    d=R/'micro_gate_repair'
    collected=pd.read_csv(d/'validation_curves.csv')
    stat=pd.read_csv(d/'paired_ci.csv')
    old=pd.read_csv(B/'gate_training_vs_deployment.csv').sort_values('seed')
    lines=['### 微型模型的自动门控为何在部署时只选一个叶','',
           '原门控在全程 64,000 道训练题上的负载熵接近 2 bits。按 32 题逐批检查，三个种子整批只选一个叶的比例为 '+ '、'.join(f'{n:.2%}' for n in old.one_leaf_batches/old.training_batches)+'。固定末步偏置后，在原有 4,096 题部署的熵为 '+'、'.join(f'{max(0,h):.3f}' for h in old.test_entropy_bits)+' bits。','',
           '三个模型各有 2,048 个不同的答前输入表征，经过八维 tanh 后仅剩 6、3、5 种输出。仅重估四个常量偏置，在原验证集上仍合不到 1.5 bits。补充复验在训练参考前缀上标准化门控输入，用 FP32 打分，继续采用确定性 Top-1。每组各训练 2,000 步，门控与随机组读取相同的额外校准前缀。','',
           '| 补充模型 | 末次部署熵，种子 17 / 29 / 43（bits） | 所有验证点最低熵 | 稀有关键双对 [95% CI] | 同族跨外壳选择性 [95% CI] |','|---|---|---:|---|---|']
    for label,arm in [('G5','G5gate'),('G6','G6gate')]:
        allrows=collected[(collected.arm==arm)&(collected.family==-1)&(collected.group=='all')]
        h=allrows[allrows.step==2000].sort_values('seed').entropy_bits
        rare=cond(stat,step=2000,group='rare',arm=label,metric='dual')
        sel=cond(stat,step=2000,group='all',arm=label,metric='rule_selectivity')
        lines.append('| '+MN[arm]+' | '+' / '.join(f'{v:.3f}' for v in h)+f' | {allrows.entropy_bits.min():.3f} | {rare["mean"]:.2%} [{rare.lo:.2%}, {rare.hi:.2%}] | {100*sel["mean"]:+.2f} [{100*sel.lo:+.2f}, {100*sel.hi:+.2f}] pp |')
    difference=cond(stat,step=2000,group='rare',arm='G5-G6',metric='dual')
    selectivity=cond(stat,step=2000,group='all',arm='G5-G6',metric='rule_selectivity')
    budget=pd.read_csv(d/'repair_acceptance.csv').query('arm=="G5gate"').sort_values('seed')
    speed=cond(pd.read_csv(d/'rare075_cost_ratios.csv'),control='G6gate',proposed='G5gate',measure='rare')
    return lines+['',f'修复门控减去逐批同负载随机，跨问法族选择性增加 {100*selectivity["mean"]:+.2f} pp [{100*selectivity.lo:+.2f}, {100*selectivity.hi:+.2f}]，末次稀有关键双对差为 {100*difference["mean"]:+.2f} pp [{100*difference.lo:+.2f}, {100*difference.hi:+.2f}]。两个训练臂均需额外读取无标签校准前缀，各种子分别 {", ".join(f"{v:,}" for v in budget.extra_reference_tokens)} 个词元。本补充在原有验证集上测量，前表的 4,096 道新盲题只用于最初联合封存的 21 份权重。','',
                  f'在同一验证曲线的 75% 门槛上，学习门控用 455 次稀有曝光，匹配随机用 572 次，随机÷学习门控为 {speed.lower:.2f}× [{speed.ci_lower:.2f}, {speed.ci_upper:.2f}]。这一区间仍覆盖 1。','',
                  '[微型门控复核与逐题案例](micro_gate_repair/gate_repair_cn.md) · [配对效果与选择性](micro_gate_repair/paired_ci.csv) · [原门控训练及部署分布](micro_pilot/analysis/gate_training_vs_deployment.csv)','']
def full_report():
    gate=read(Q/'person_audit/person_gate.json')
    person=pd.read_csv(Q/'person_audit/person_paired_intervals.csv')
    final=person[(person.split=='confirmation')&(person.step==600)&(person.distance==0)]
    raw=main().splitlines()
    start=raw.index('## 一、稀有题怎样计一次成功')
    headings=raw[:start];rest=raw[start:]
    extra=['## 先核对模型是否读了问句里的人','',
           '原版档案中的无关记录多写了一次被问人的别名。删去整个问句，只取背景中最高频别名，训练 16,000/16,000、验证 2,048/2,048、测试 4,096/4,096 全部认出目标人。给出规则族再解析两张必要表能恢复每个答案；只知道人物、规则族和四个选项，各划分恰有 25% 单题正确。这个构造会高估模型选择人物的证据。','',
           '另抽 1,024 个治理决策用的独立开发档案及另 1,024 个盲确认档案。锁定共享 Q/O 第 600 步，比较只改问句人名、或保留问题和事实但把无关记录中的高频别名改指错误人物。开发差值至少 10 个百分点且配对 95% 区间下界大于零可触发四人版完整重训。','']
    for kind,txt in [('query_edit','改问另一人'),('noise_wrong','改无关频数')]:
        g=gate['comparisons'][kind]
        extra.append(f'- 开发集{txt}。原题 {g["orig_accuracy"]:.2%}、修改后 {g["modified_accuracy"]:.2%}，原题减修改后 {100*g["paired_drop"]:+.2f} pp [{100*g["low95"]:+.2f}, {100*g["high95"]:+.2f}]。')
    extra+=['','| 同一组冻结权重，独立确认 | 原题准确率 | 同档改问另一人 | 两人都答对 | 固定问句、错误人物成为最高频 | 换人损失与配对 95% 区间 |',
            '|---|---:|---:|---:|---:|---|']
    for a in ARMS:
        x=cond(final,arm=a,comparison='query_changed');noise=cond(final,arm=a,comparison='noise_wrong_retention')
        extra.append(f'| {NAMES[a]} | {pct(x.before)} | {pct(x.after)} | {pct(x.both)} | {pct(noise.after)} | {interval(x)} |')
    extra+=['','第二跳必要交换检验最终代码，改问人物检验第一跳选择谁，两项均保留全文及原人物与新人物概率。估计按种子、题族及各外壳内的整份档案重抽 1,000 次。[结构审计](../data_qwen_person_audit/historical_shortcut.csv) · [开发门禁](qwen/person_audit/person_gate.json) · [所有检查点、三距离、盲确认与逐组区间](qwen/person_audit/person_paired_intervals.csv)','']
    extra+=['逐字例中，原问 Will，档案通过 belt 给出 BB。问题只换成 Lisa 后，两跳变成 King → LL。种子 17 的共享 Q/O 仍给旧 BB 95.1%、新金标 LL 0.1%。真族叶 1 给 LL 87.7%，自动叶 3 给 LL 96.5%。即使在整体表现较好的共享模型里，个别问题也会保留前一个人物的答案。[换人原文、预测与逐叶概率](qwen/person_audit/person_query_stress_cn.md)','']
    repaired=R/'qwen_balanced_people';transfer=Q/'balanced_transfer'
    clean=gate['requires_clean_replication']
    extra+=['## 四人档案检验同一个问题','',
            '每个背景有四个人，每人经过各自两跳得到四个不同的合法答案。对同一族、同一背景分别问四个人。为保持最小编辑，用两种互不干扰的第二跳换码生成四种表状态，保留每种状态下的四个人，共 16 道题形成一个独立的档案组。原题和反事实题分别按“背景＋族”查答案，准确率上限都是 25%；按“逐字问句＋有序选项”查答案也为 25%。训练 16,000 道来自 1,000 个独立档案组，确认 4,096 道来自 256 组，分组整体留出。[独立数据证书](../receipts/clean_panel_verified.json)','']
    if clean:
        q=read(repaired/'qualified_courses.json')
        frame=pd.read_csv(repaired/'analysis/world_thresholds.csv')
        rat=pd.read_csv(repaired/'analysis/world_ratios.csv')
        ep=pd.read_csv(repaired/'analysis/qwen_endpoint_paired.csv')
        meta=pd.read_csv(repaired/'analysis/qwen_wiki_paired.csv')
        w=pd.read_csv(repaired/'wiki_by_domain.csv')
        w=w[(w.split=='test')&w.arm.isin(ARMS)].groupby(['seed','step','arm'])[['delta_nll_sum','n']].sum()
        wk=w.delta_nll_sum/w.n
        ent=pd.read_csv(repaired/'routing_entropy.csv')
        en=ent[(ent.arm=='gate')&(ent.scope=='all')&(ent.distance==0)]
        h=en[(en.split=='test')&(en.step==600)].sort_values('seed').entropy_bits
        minimum=en[en.split.isin(('test','validation'))].entropy_bits.min()
        starts=[q['seeds'][str(s)]['independent']['confirmed'] for s in SEEDS]
        def ratio(c,p,mode='within_budget_throughout'):
            r=cond(rat,control=c,proposed=p,mode=mode,unit='rare_exposures')
            if r.observed:txt=fmt(r.lower)+'×'
            elif r.lower==0 and np.isinf(r.upper):txt='未能估计'
            elif np.isinf(r.upper):txt='>'+fmt(r.lower)+'×'
            else:txt='<'+fmt(r.upper)+'×'
            return txt+f' [{fmt(r.lo95)}, {fmt(r.hi95)}]'
        headings[2]=f'1. 四人物去捷径复制从原始预训练权重重做高频共同课，三个种子的独立起跑双对为 {"、".join(pct(x) for x in starts)}，固定 13,824 词元的 Wikipedia 全程有 {int((wk>.05).sum())}/{len(wk)} 个种子×臂×步点超 +0.05，最大 {wk.max():+.3f} nat/词元。'
        headings[3]=f'2. 四人版达到 75% 稀有关键双对且此前各观测合规的稀有曝光倍率为 **共享÷真族 {ratio("shared","oracle")}，匹配负载的随机÷真族 {ratio("random_oracle","oracle")}**，方括号是配对重抽 1,000 次的 95% 区间。'
        headings[4]=f'3. 四人版确定性门控末步的部署熵为 {"、".join(f"{v:.3f}" for v in h)} bits，全部预定观测的最低值 {minimum:.3f}，共享÷自动 {ratio("shared","gate")}，配自动负载的随机÷自动 {ratio("random_gate","gate")}。'
        extra+=['独立人物门禁触发后，从原始 Qwen3-0.6B-Base 重做高频共同课，使用独立输出目录；随后同一种子下的六臂用相同权重、题序与回放训练。下表列出四人复制的正式结果。','',
                '| 去捷径复制 | 达标稀有曝光 | 专家阶段达标词元 | 含共同课达标总词元 | 600步稀有双对 0 / +128 / +256 | 末点 Wiki ΔNLL |',
                '|---|---:|---:|---:|---|---:|']
        for a in ARMS:
            def one(unit):
                x=cond(frame,arm=a,mode='within_budget_throughout',unit=unit)
                return ('' if x.observed else '>')+cost(x.cost)
            v=[cond(ep,scope='four',arm=a,minus=None,frequency=1,distance=d,view='key_edit').value for d in (0,128,256)]
            w=cond(meta,arm=a,minus='frozen_native')
            extra.append(f'| {NAMES[a]} | {one("rare_exposures")} | {one("post_prefix_tokens")} | {one("all_prefix_tokens")} | {" / ".join(pct(x) for x in v)} | {w.value:+.3f} [{w.lo95:+.3f}, {w.hi95:+.3f}] |')
        extra+=['','未加语言约束时，共享÷真族为 '+ratio('shared','oracle','behavior')+'，配真族负载随机÷真族为 '+ratio('random_oracle','oracle','behavior')+'。四人版保留成组问句、种子和任务族的配对。独立单位为同一组表状态下的全部问句。[四人版成本及区间](qwen_balanced_people/analysis/world_ratios.csv) · [各架构逐题族结果](qwen_balanced_people/checkpoint_metrics.csv)','',
                '![Counterbalanced learning curves](fig1_qwen_data_efficiency_curves.png)','','![Counterbalanced routing and language budget](fig2_router_entropy_and_wiki_budget.png)','']
        rest=[x.replace('](fig1_qwen_data_efficiency_curves.png)','](qwen/fig1_qwen_data_efficiency_curves.png)').replace('](fig2_router_entropy_and_wiki_budget.png)','](qwen/fig2_router_entropy_and_wiki_budget.png)') for x in rest]
    else:
        data=pd.read_csv(transfer/'transfer_paired.csv');rt=pd.read_csv(transfer/'transfer_behavior_ratios.csv')
        extra+=['独立开发差值未触发重新训练。冻结原六组权重，直接在完全配平的新档案上复核十个原距离检查点，以及末步的同位无关交换与两档长距离。这里的训练成本来自原版三人档案，四人档案仅用于确认。','',
                '| 同一训练权重 | 初始稀有双对 | 80步稀有双对 | 600步关键双对 0 / +128 / +256 | 600步同位无关双对 |',
                '|---|---:|---:|---|---:|']
        for a in ARMS:
            def point(t,d,edit='key_edit'):return cond(data,step=t,distance=d,edit=edit,arm=a,minus=None).estimate
            vals=[point(600,d) for d in (0,128,256)]
            extra.append(f'| {NAMES[a]} | {pct(point(0,0))} | {pct(point(80,0))} | {" / ".join(pct(x) for x in vals)} | {pct(point(600,0,"matched_ctrl_edit"))} |')
        for a,b in [('shared','oracle'),('random_oracle','oracle'),('shared','gate'),('random_gate','gate')]:
            x=cond(rt,control=a,proposed=b)
            val=f'{fmt(x.lower)}×' if x.control_observed and x.proposed_observed else f'范围 [{fmt(x.lower)}, {fmt(x.upper)}]×'
            extra.append(f'- 原训练投入在四人新档案的行为成本比，{NAMES[a]} ÷ {NAMES[b]} 为 {val}，95% 区间 [{fmt(x.lo95)}, {fmt(x.hi95)}]。')
        extra+=['','[四人留出逐步与三距离复算](qwen/balanced_transfer/transfer_paired.csv) · [整数门槛及界](qwen/balanced_transfer/transfer_behavior_ratios.csv)','']
        subset=read(R/'independent_controls/full16_old_start_certificate.json')
        individual=sorted((row for row in subset['arm_seed_scores'] if row['scope']=='pred_vocab'),key=lambda row:row['seed'])
        extra+=['在额外覆盖全部 16 个答案码的 32 个独立四人档案组、共 512 道稀有问句上，冻结共同课的三个种子在完整词表中均答对原/改的题数为 '+'、'.join(f'{row["both"]}/512' for row in individual)+'。种子 17 的 19.14% 略低于原来 20% 下界。该独立转移面板未用于选模型，说明共同课的起点也会随档案分布波动。[附加起点的计数和哈希](independent_controls/full16_old_start_certificate.json)','']
    mc=pd.read_csv(B/'rare075_cost_ratios.csv');p=pd.read_csv(B/'phase_by_seed.csv')
    phase=rest.index('## 五、学会查值时的 YOCO 谱')
    blind_scores=pd.read_csv(BL/'paired_endpoint.csv')
    far=cond(blind_scores,scope='key_256',group='rare',arm='G4',baseline='G3',metric='dual')
    rest[phase:phase]=[f'在独立盲题上插入 256 个干扰词元，微型真族 Q/O 减去真族末层 MLP 的稀有双对为 {100*far["mean"]:+.2f} pp [{100*far.lo:+.2f}, {100*far.hi:+.2f}]。短序列达标和干扰长度外推给出了不同的架构排序。[盲题中的距离对照](micro_blind/analysis/paired_endpoint.csv)','',
        '### 为什么多插 256 个词元会掉分','',
        '三份共享 KV 绑定模型都在同一批 128 道原/改题上保留全部输入和缓存，只改 L4.H2 在作答位置计算查询向量的旋转位置。模型先自己预测第一跳。在 +256 词元时，原生双对为 71、48、67 道。把查询的旋转位置由 p 改成 p−256，双对变为 128、118、128 道。改成 p+256 的对照为 72、52、73 道。补偿相对原生提高 48.96 pp [40.36, 56.25]，相对等幅反向提高 46.09 pp [40.89, 53.14]。补偿使用已知的人工填充长度，主结果仍按原生部署计算。这个额外对照把长距损失的一大部分定位到该头的查询相对位置。[三种子的逐题对照与区间](micro_pilot/analysis/long_distance_reader_paired.csv)','']
    leaf=pd.read_csv(B/'leaf_overlap_ci.csv')
    log=['| 四叶架构 | Q 主子空间重合，起点 → 终点 [95% CI] | O 主子空间重合，起点 → 终点 [95% CI] |',
         '|---|---|---|']
    for name in ('G4','G5gate','G6oracle','G6gate'):
        cols=[]
        for op in ('Q','O'):
            first=cond(leaf,arm=name,step=0,op=op,metric='overlap16')
            last=cond(leaf,arm=name,step=2000,op=op,metric='overlap16')
            cols.append(f'{first["mean"]:.4f} → {last["mean"]:.5f} [{last.lo:.5f}, {last.hi:.5f}]')
        log.append('| '+MN[name]+' | '+' | '.join(cols)+' |')
    ix=rest.index('![Binding and spectral dynamics](fig3_micro_hop1_and_yoco_phase.png)')
    rest[ix:ix]=log+['','重合度是两个 16 维主子空间的平均平方余弦；256 维空间中各向同性随机子空间的期望是 16/256 = 0.0625。四叶训练都包含轻量正交正则，比较真族与同负载随机可问路由是否进一步改变方向。每个种子只产生一套末态权重，区间重抽配对训练种子。[起终点及全部中间谱快照](micro_pilot/analysis/leaf_overlap_ci.csv)','']
    a=cond(mc,control='G1',proposed='G4',measure='rare');b=cond(mc,control='G3',proposed='G4',measure='rare')
    headings[5]=headings[5].rstrip('。')+f'，Dense÷真族 Q/O 与末层 MLP÷真族 Q/O 的稀有曝光倍率分别 {fmt(a.lower)}× [{fmt(a.ci_lower)}, {fmt(a.ci_upper)}] 和 {fmt(b.lower)}× [{fmt(b.ci_lower)}, {fmt(b.ci_upper)}]。'
    if not clean:
        old=pd.read_csv(R/'qwen_efficiency_ratios.csv')
        sel=lambda c,p,m:cond(old,control=c,proposed=p,mode=m,unit='rare_exposures')
        bo=sel('shared','oracle','behavior');br=sel('random_oracle','oracle','behavior')
        strict=sel('shared','oracle','within_budget_throughout');sr=sel('random_oracle','oracle','within_budget_throughout')
        headings[3]=f'2. 原版只计答题时，共享÷真族为 **{ratio_text(bo)}**，同负载随机÷真族为 **{ratio_text(br)}**，同时要求此前各步点、各种子的语言预算合规后两者分别为 {ratio_text(strict)} 和 {ratio_text(sr)}，联合区间无法确认倍率大于 1。'
        gate_c=sel('shared','gate','behavior');gate_r=sel('random_gate','gate','behavior')
        entropy=pd.read_csv(Q/'routing_entropy.csv')
        entropy=entropy[(entropy.arm=='gate')&(entropy.scope=='all')&(entropy.distance==0)]
        ending=entropy[(entropy.split=='test')&(entropy.step==600)].sort_values('seed').entropy_bits
        headings[4]=f'3. 自动门控末步部署熵为 {"、".join(f"{x:.3f}" for x in ending)} bits，各验证及确认点最低 {entropy.entropy_bits.min():.3f}，只计答题时共享÷自动为 {ratio_text(gate_c)}、匹配负载随机÷自动为 {ratio_text(gate_r)}，已解除单叶坍缩但未取得省样本优势。'
    wc=pd.read_csv(R/'wiki_by_domain.csv') if (R/'wiki_by_domain.csv').is_file() else pd.read_csv(Q/'wiki_by_domain.csv')
    wc=wc[(wc.split=='test')&wc.arm.isin(ARMS)].groupby(['seed','step','arm'])[['delta_nll_sum','n']].sum()
    wc=(wc.delta_nll_sum/wc.n).reset_index(name='delta')
    oend=pd.read_csv(R/'qwen_endpoint_paired.csv')
    comps=[cond(oend,scope='four',arm='oracle',minus='readout',frequency=1,distance=d,view='key_edit') for d in (0,128,256)]
    ep_text='、'.join(f'{100*x.value:+.2f} [{100*x.lo95:+.2f}, {100*x.hi95:+.2f}]' for x in comps)
    pos=rest.index('![Rare learning curves](fig1_qwen_data_efficiency_curves.png)') if not clean else next(i for i,v in enumerate(rest) if v.startswith('![Rare learning curves]'))
    rest[pos:pos]=[f'同样获得真族身份时，第 600 步把专家放在 Q/O 相对放在末层读出，三档距离 0/+128/+256 的稀有关键编辑双对差依次为 {ep_text} 个百分点。这组对照控制了向模型提供的族信息与每题活跃参数。','']
    unrestricted=[]
    for arm in ARMS:
        v=cond(oend,scope='full_vocab',arm=arm,minus=None,frequency=1,distance=0,view='key_edit')
        unrestricted.append(NAMES[arm]+f' {v.value:.2%}')
    rest[pos:pos]=['主任务先用 FP32 投影整个词表，再在该档案的四个候选中取最高分。进一步要求金标在整个词表中排名第一，原版第 600 步的原距稀有双对为'+'、'.join(unrestricted)+'。四选任务与自由词表口径均保留逐题预测。[完整词表及四选配对区间](qwen_endpoint_paired.csv)','']
    im=rest.index('## 三、确定性门控有没有学到规则')
    valid_all=wc.groupby('arm').delta.max()
    ok_full=[NAMES[a] for a in ARMS if valid_all[a]<=.05]
    rest[im:im]=['若部署要求每个种子一路训练到 600 步、所有预定点都合规，原版可保留的组为'+('、'.join(ok_full) if ok_full else '零组')+'。主倍率允许在第一次达到 75% 时停止，所以早期达标和继续训练后的超支应分开读。','']
    ex=pd.read_csv(R/'retention_frontier_seed.csv')
    lines=['### 末次检查点的完整预算配平曲线','',
           '固定第 600 步的门控与所有权重，依次按 0、0.25、0.5、0.75、1 缩放新适配器的输出。每一个幅度都在同一组稀有题与 13,824 个独立语言词元上评分。每格依次是三种子平均关键双对率和三种子中最大的 Wiki ΔNLL（nat/词元），可同时检查任务与预算。','',
           '| 架构 | 0 | 0.25 | 0.50 | 0.75 | 1.00 |','|---|---|---|---|---|---|']
    for arm in ARMS:
        items=[]
        for alpha in (0,.25,.5,.75,1):
            x=ex[(ex.arm==arm)&(ex.alpha==alpha)]
            if len(x)!=3:raise ValueError(('Missing all-strength sweep',arm,alpha))
            items.append(f'{x.rare_key.mean():.1%} / {x.wiki_delta.max():+.3f}')
        lines.append('| '+NAMES[arm]+' | '+' | '.join(items)+' |')
    lines+=['','该表在观察到原版超支后增做，全档报告，可用于解释权重幅度与预算的关系。用于独立检验的部署幅度在前表由开发语料决定。[全部种子与幅度](retention_frontier_seed.csv) · [1,000 次配对区间](retention_frontier_ci.csv)','']
    rest[im:im]=lines
    operational=pd.read_csv(R/'qwen_efficiency_ratios_fixed_benchmark.csv')
    for c,a in [('shared','gate'),('random_gate','gate')]:
        rr=cond(operational,control=c,proposed=a,unit='rare_exposures',mode='fixed_benchmark')
        line=f'把原版实际部署的四族比例与固定 Wiki 基准保持不变、仅重抽任务表现及训练成本时，{NAMES[c]} ÷ {NAMES[a]} 为 {ratio_text(rr)}。'
        ix=rest.index('## 四、微型模型从选表进到选行')
        rest[ix:ix]=[line,'']
    rest[0]='## 一、原版三人物档案怎样计一次成功'
    ii=rest.index('## 二、Qwen 的学习曲线、费用与语言预算')
    rest[ii:ii]=['### 哪种高频教学确实跨过了起跑门槛','',
        '| 高频共同课 | 种子 17 / 29 / 43 的稀有双对 | 用途 |','|---|---|---|',
        '| 初始双值档案 | 8.20% / 7.03% / 7.03% | 第一次课程选择的开发成绩，三种子均低于 20% |',
        '| 延长双值绑定课 | 8.98% / 7.03% / 7.81% | 29 个快照各自的最高开发成绩 |',
        '| 每条事实只写一个值，延至 1,600 步 | 9.77% / 11.33% / 7.03% | 32 个快照各自的最高开发成绩 |',
        '| 逐题告诉该选哪个文件 | 未过门 / 37.89% / 36.33% | 后两项为独立资格集，逐题路标直接提供选表信息 |',
        '| 所有人看到相同图例，模型自己生成第一跳 | 26.56% / 29.69% / 33.59% | 独立资格集，作为另一种可行的部署 |',
        '| 教学中提供实体与事实绑定，部署时撤掉文件名、单次直答 | **20.31% / 35.94% / 30.08%** | 三种子均在独立资格集通过，供六臂共同起跑 |','',
        '单行版本的额外难例说明了为什么要教绑定。在 64 道稀有题中，分别问第一跳时有 54 道、给定正确中间实体再查第二跳时有 63 道能同时答对原/改，但同题直接做完整两跳只有 1/64 双对。[逐跳诊断原文](qwen/course_diagnostics_cn.md)','']
    scope=rest.index('## 六、交付、复现与证据范围')
    total_cost=cond(pd.read_csv(R/'qwen_efficiency_ratios.csv'),control='shared',proposed='oracle',mode='behavior',unit='all_prefix_tokens')
    interpretation=['## 哪部分结果支持下一步架构选择','',
        '在原版和四人平衡迁移中，告诉模型该用哪个检索规则，可让它更早学会按新证据改答。原版十个检查点上，共享组与真族组达到同一门槛的稀有题次比为 3.88 倍。把两组都需要的高频共同课程计入后，全程输入词元比降为 '+ratio_text(total_cost)+'。这两个分母分别回答长尾标注成本和整个训练流程的输入成本。','',
        '自动门控能够均衡使用四个叶，但现有输入与目标没有让它可靠地将高频和同族稀有问法交给同一叶；同负载随机在稠密测点上更早达到门槛。真族与同负载随机的对照支持路由信息有用。两组都加了正交约束，当前比较无法单独估计正交约束提供了多少收益。','',
        '在微型模型上，教模型把人物、关系和属性值绑定到各自的原文位置，带来的检索改善超过了更换专家类型的差异。既能读到事实、又未出现登记的联合谱事件，说明这套任务上达到检索门槛可以经历其他训练轨迹。架构上的开放问题是，如何从普通题面学出接近真族路由的分组，并在预先固定的语言预算下复验其首达成本。','']
    if (R/'micro_gate_repair/paired_ci.csv').exists():
        interpretation=micro_repair_section()+interpretation
    rest[scope:scope]=interpretation
    jobs=read(R.parent/'receipts/latest_state.json')['jobs']
    for idx,line in enumerate(rest):
        if line.startswith('四个 80 GB H100 reserved 作业'):
            rest[idx]='本轮按最多四张 reserved H100 并发执行。原作业完成后，追加的确认与验证对照复用释放的并发额度。已登记的各批作业为 '+ '、'.join(x['name'] for x in jobs)+'。最初等待第 4 张卡时，本地 H100 分区按同一额度临时补位。[设备、作业与各任务](../receipts/latest_state.json) · [权重清单](checkpoint_inventory.csv) · [独立复算与数据审计](independent_controls/full_e04_controls_cn.md)'
    text='\n'.join(headings+extra+rest)
    return text.replace('；','，')+'\n'

if __name__=='__main__':
    (R/'summary_e04_cn.md').write_text(full_report())
