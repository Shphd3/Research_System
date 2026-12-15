"""Synthesize the three independently measured E04 endpoints and all controls."""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from paired_efficiency import ARMS,SEEDS
R=Path('/data/250010109/MoE_Router/experiments/1203_e04_efficiency/results')
Q=R/'qwen'; RUN=R.parent
M=R/'micro/analysis'; B=R/'micro_pilot/analysis'; BL=R/'micro_blind/analysis'
CODE=Path(__file__).resolve().parent
REPO=CODE.parents[3]
MAIN=REPO/'research/small-model-moe/main'
FORM=MAIN/'experiments/03_spectral_attention_training/E04_efficiency'
NAMES=dict(shared='共享 Q/O',oracle='真族四叶 Q/O',gate='自动四叶 Q/O',random_oracle='随机 Q/O（配真族负载）',
           random_gate='随机 Q/O（配自动负载）',readout='真族末层读出')
MN=dict(G1='Dense',G2='共享 KV',G3='真族末层 MLP',G4='真族正交 Q/O',G5gate='自动正交 Q/O',
        G6oracle='随机 Q/O（配真族）',G6gate='随机 Q/O（配自动）',G1plain='Dense，仅 u/y 监督')
def j(p):return json.loads(p.read_text())
def pct(x):return f'{x:.2%}'
def cost(x):return f'{x:,.1f}'.removesuffix('.0')
def fmt(x,n=2):
    if math.isinf(x):return '∞'
    return f'{x:.{n}f}'
def pp(x):return f'{x*100:+.2f}'
def cond(d,**kwargs):
    for k,v in kwargs.items():
        d=d[d[k].isna()] if v is None else d[d[k]==v]
    if len(d)!=1:raise ValueError((kwargs,len(d),list(d)))
    return d.iloc[0]
def ratio_text(r):
    if r.point_observed:point=fmt(r.point_lower)+'×'
    elif r.point_lower==0 and not np.isfinite(r.point_upper):point='两臂均未越线，倍率不可估'
    elif not np.isfinite(r.point_upper):point='至少 '+fmt(r.point_lower)+'×'
    else:point='至多 '+fmt(r.point_upper)+'×'
    return point+' [ '+fmt(r.ci_lower)+', '+fmt(r.ci_upper)+' ]'
def num_cost(row):
    return ('' if row.observed else '>')+cost(row.observed_cost_or_censor)
def column_ci(x):return f'{pct(x.value)} [{pct(x.lo95)}, {pct(x.hi95)}]'
def ratio_verdict(lo,hi,pro,ctl):
    if lo>1:return f'{pro}达到门槛所需的稀有曝光少于{ctl}'
    if hi<1:return f'{ctl}达到门槛所需的稀有曝光少于{pro}'
    return f'{pro}相对{ctl}的省样本优势尚未确立'

def refined_section():
    frame=pd.read_csv(R/'qwen_refined_first_costs.csv')
    ratio=pd.read_csv(R/'qwen_refined_ratios.csv')
    lines=['### 开发集预选区间内，哪次更新第一次越过 75%','',
           '恢复封存优化器与题序，重算每一批硬路由；每段末点重现原正式参数后才计入。下表只定位已测更新上的首次行为越线。每个候选点另检三种子的固定 Wikipedia 与部署熵。','',
           '| 组别 | 首次已测越线步 | 累计稀有题次 | 检查了哪段 | 越线当步三种子满足预算与熵 |','|---|---:|---:|---|---|']
    for a in ARMS:
        x=cond(frame,arm=a,unit='rare_exposures')
        scope='从第 0 步到首达逐步完备' if x.all_integer_steps_to_crossing else f'已测 {int(x.observed_updates)} 个步点'
        lines.append(f'| {NAMES[a]} | {int(x.first_measured_step) if x.observed else "至600未观察到"} | {("" if x.observed else ">")+cost(x.cost)} | {scope} | {("是" if x.wiki_and_entropy_for_all_at_crossing else "否") if x.observed else "—"} |')
    for a,b in [('shared','oracle'),('random_oracle','oracle'),('shared','gate'),('random_gate','gate')]:
        x=cond(ratio,control=a,proposed=b,unit='rare_exposures')
        if x.observed:lines.append(f'- 在上述实际测得的更新上，{NAMES[a]} ÷ {NAMES[b]} 的行为首达成本比为 {fmt(x.lower)}×，配对 95% 区间 [{fmt(x.lo95)}, {fmt(x.hi95)}]。')
    return lines+['','未覆盖的更新可能有短暂越线；仅在步点连续覆盖的组上可定位第一次整数步。预算通过表示该候选当点满足约束；主表另外要求从第 0 步至门槛的全部预定观测都合规。[逐更新、逐族整数](qwen/refined_per_update_family_counts.csv) · [逐点语言与熵](qwen/refined_wiki_certificates.csv) · [逐更新成本与区间](qwen_refined_ratios.csv)','']
def micro_arm(df,a,scope,group,metric,minus=None):
    return cond(df,arm=a,scope=scope,group=group,metric=metric,baseline=minus)
def main():
    curve=pd.read_csv(R/'qwen_learning_curve_ci.csv');c=pd.read_csv(R/'qwen_threshold_costs.csv')
    rat=pd.read_csv(R/'qwen_efficiency_ratios.csv')
    endpoint=pd.read_csv(R/'qwen_endpoint_paired.csv')
    wiki=pd.read_csv(R/'qwen_wiki_paired.csv')
    we=pd.read_csv(Q/'wiki_by_domain.csv');we=we[(we.split=='test')&we.arm.isin(ARMS)]
    byseed=we.groupby(['seed','step','arm'])[['delta_nll_sum','n']].sum()
    byseed['delta']=byseed.delta_nll_sum/byseed.n
    ref=we[(we.arm=='shared')&(we.seed==17)&(we.step==0)];native_wiki=ref.raw_base_nll_sum.sum()/ref.n.sum()
    actual_max=byseed.delta.max();tot_over=int((byseed.delta>.05).sum())
    ents=pd.read_csv(Q/'routing_entropy.csv')
    ents=ents[(ents.arm=='gate')&(ents['scope']=='all')&(ents.distance==0)]
    held=ents[ents.split=='test']
    hfinal=held[held.step==600].sort_values('seed').entropy_bits
    hmin=ents[ents['split'].isin(['validation','test'])].entropy_bits.min()
    qual=j(Q/'qualified_courses.json');dataset=Path(qual['data_root'])
    cases=j(dataset/'case_selection.json')['cases']
    prec=pd.read_csv(Q/'fp32_audit.csv');ndis=int(prec.mismatches.sum())
    min_s=[];cal=[];devwiki=[];hints=[]
    for s in SEEDS:
        info=qual['seeds'][str(s)];min_s.append(info['independent']['confirmed']);cal.append(info['calibration']['rare_both'])
        devwiki.append(info['calibration']['wiki_delta']);hints.append(info['calibration'].get('source_task_step'))
    bl=pd.read_csv(B/'paired_endpoint.csv');weak=pd.read_csv(M/'paired_endpoint.csv')
    ph=pd.read_csv(B/'phase_by_seed.csv');gates=pd.read_csv(B/'gate_by_arm_seed.csv')
    cb=pd.read_csv(B/'rare075_observations.csv');cr=pd.read_csv(B/'rare075_cost_ratios.csv')
    hidden=qual.get('deployment','single_native_forward')=='single_native_forward'
    lowdraw=cond(rat,mode='within_budget_throughout',unit='rare_exposures',control='shared',proposed='oracle')
    randdraw=cond(rat,mode='within_budget_throughout',unit='rare_exposures',control='random_oracle',proposed='oracle')
    gshared=cond(rat,mode='within_budget_throughout',unit='rare_exposures',control='shared',proposed='gate')
    grand=cond(rat,mode='within_budget_throughout',unit='rare_exposures',control='random_gate',proposed='gate')
    nph=int((ph.unforced_joint>0).sum());ng=int(gates.gate.sum())
    courses='裸合成查询码的单次前向' if hidden else '同一全局图例下模型自选文件、自产中间实体的前向'
    budget='全部通过' if not tot_over else f'{tot_over}/{len(byseed)} 个模型×种子×步点超出预算'
    weakgate=pd.read_csv(M/'gate_by_arm_seed.csv');rt=pd.read_csv(R/'qwen_router_generalization.csv')
    out=['# E04　同样多的活跃参数，四叶 Q/O 能省多少稀有样本','',
         f'1. Qwen 以{courses}在三个独立起跑面板分别双对 {"、".join(pct(v) for v in min_s)}，均进入 20%–45%；13,824 个确认 Wikipedia 词元上的全程预算检查为{budget}，最大 ΔNLL {actual_max:+.3f} nat/词元。',
         f'2. 从进入专家训练到首次达到 75%，以各预定观测都合规的稀有曝光计，共享÷真族为 **{ratio_text(lowdraw)}**，同负载随机÷真族为 **{ratio_text(randdraw)}**（括号为 1,000 次配对重抽样的 95% 区间）。',
         f'3. 自动门控在三个种子末次部署的四叶熵为 {"、".join(f"{v:.3f}" for v in hfinal)} bits，所有正式验证及确认步点的最低值为 {hmin:.3f}；共享÷自动为 {ratio_text(gshared)}，匹配门控负载的随机÷自动为 {ratio_text(grand)}。',
         f'4. 10 层模型在初始课程只有 {int(weakgate.gate.sum())}/{len(weakgate)} 次达到 80% 取值门槛，增加实体与事实绑定监督后为 **{ng}/{len(gates)}**，其中 {nph} 次在课程变更窗口之外同时满足损失、梯度、K 缓存和 Q/O 分化的联合判据。','',
         '## 一、稀有题怎样计一次成功','',
         '同一份档案有四条合法的两跳路径，各自指向同一候选集合中的不同代码。普通题面给出两个组合线索与人物别名。换掉第二跳的关键代码并保持全文词袋一致，模型须先答对原题、再答对修改后的新金标，一对才记一次成功。固定猜同一答案在互异金标的题对上得零分；若两次完全独立均匀猜测，双对的期望是 1/16（6.25%）。在额外 32 份平衡开发档案上，冻结原 Qwen 单次直答的裸码关键双对为 0/32。无关交换另有使用精确相同词元坐标的配套参考文本。四个候选按每个问题均衡，单看问题的最佳四选一准确率为 25%。',
         '',f'训练有 16,000 份档案，验证 2,048 份，正式确认 4,096 份，其中稀有题 1,024 份。每族四个外壳的训练曝光比例约 16∶8∶3∶1。正式底座采用{courses}。选中底座前的共同课程只看高频两档，三个种子分别用新 256 道稀有题确认起点；专家训练阶段各臂读取完全相同的题序。三个种子的完整 Wikipedia 开发 ΔNLL 分别为 {"、".join(f"{v:+.4f}" for v in devwiki)}，确认语料来自另外的文章。[正式面板与复分词](../'+dataset.name+'/data_audit.md) · [逐题原文与选叶](cases_e04_cn.md)','',
         '## 二、Qwen 的学习曲线、费用与语言预算','',
         'L12–L17 的 Q/O 专家在作答查询位置重新读取共同课程的因果前缀。共享 Q/O 在六层各用秩 4，层级 Q/O 每层用秩 2 的共享根和一个秩 2 的叶，另三个叶只在被选中的题上参与任务前向。各组每题活跃 155,692 个可训练标量，其中 147,456 个用于适配，8,236 个用于所有组都有的门控与增益网络。每组存储的训练标量分别是共享 155,692、四叶 Q/O 376,876、四叶末层读出 598,060。末层对照把同等活跃容量放在答案读出。两个随机对照分别逐批重排真族或自动门控的实际选叶，保持各自每批负载。每臂每步均用 32 道实体题与 12 个通用文本预测位置，并对回放施加冻结原模型的完整词表 KL 约束。通用语料没有检索族号，真族部署使用普通路由代理。','',
         '| 组别 | 达标稀有曝光 | 首次合规步点 | 专家阶段输入词元 | 含共同课总词元 | 末次稀有双对 0 / +128 / +256 | 同位无关双对，原距 | 末次 Wiki ΔNLL |',
         '|---|---:|---:|---:|---:|---|---:|---:|']
    show_id=next(v['row_id'] for v in cases if v['family']==0)
    with (dataset/'test.jsonl').open() as fp:
        example=next(o for raw in fp if (o:=json.loads(raw))['row_id']==show_id)
    aa=example['versions']['orig'];bb=example['versions']['key_edit']
    idx=out.index('## 二、Qwen 的学习曲线、费用与语言预算')
    out[idx:idx]=[f'例如 {example["id"]} 的稀有问句为 `{example["question"]}`，第一跳将 {example["query_alias"]} 对应到 {example["u"]}。同一档案的四条路径可分别得到 {"、".join(aa["path_answers"])}。交换必要代码后，F0 的金标由 {aa["answer"]} 改为 {bb["answer"]}。选对 F0 仍须从多项事实里找对该实体的代码。[原文与模型概率](cases_e04_cn.md)','']
    for a in ARMS:
        def criterion(k):return cond(c,arm=a,mode='within_budget_throughout',unit=k)
        raw=criterion('rare_exposures')
        views=[cond(endpoint,scope='four',arm=a,minus=None,frequency=1,distance=d,view='key_edit').value for d in (0,128,256)]
        keep=cond(endpoint,scope='four',arm=a,minus=None,frequency=1,distance=0,view='matched_ctrl_edit')
        w=cond(wiki,arm=a,minus='frozen_native')
        out.append(f'| {NAMES[a]} | {num_cost(raw)} | {int(raw.first_or_final_step) if raw.observed else "至 600 未达"} | {num_cost(criterion("post_prefix_tokens"))} | {num_cost(criterion("all_prefix_tokens"))} | {" / ".join(pct(v) for v in views)} | {pct(keep.value)} | {w.value:+.3f} [{w.lo95:+.3f}, {w.hi95:+.3f}] |')
    out+=['','稀有曝光含重复，表中是三个配对种子的均值。输入词元按每次真实非填充前缀加上通用回放计。每个时点的全部模型×种子用同 13,824 个词元与原模型比较。大于号表示实际观测耗尽仍未达标。倍率以首次已观测越线为准，两个检查点之间的连续到达时间有分辨率限制。','',
          '| 对照成本 ÷ 候选成本 | 只要求达到 75% | 达标当点满足预算与熵 | 全程满足预算与熵 | 全程统计中两臂均未越线的重抽样次数 |',
          '|---|---|---|---|---:|']
    for ctrl,pro in [('shared','oracle'),('random_oracle','oracle'),('shared','gate'),('random_gate','gate'),('readout','oracle')]:
        zz=[cond(rat,unit='rare_exposures',control=ctrl,proposed=pro,mode=x) for x in ('behavior','at_budget','within_budget_throughout')]
        out.append('| '+NAMES[ctrl]+' ÷ '+NAMES[pro]+' | '+' | '.join(ratio_text(x) for x in zz)+f' | {zz[-1].doubly_censored}/1,000 |')
    alltoken=cond(rat,unit='all_prefix_tokens',control='shared',proposed='oracle',mode='within_budget_throughout')
    posttoken=cond(rat,unit='post_prefix_tokens',control='shared',proposed='oracle',mode='within_budget_throughout')
    out+=['',f'将成本改按真实输入词元计，共享÷真族在专家阶段为 {ratio_text(posttoken)}，把三个种子各自的共同课程计入后为 {ratio_text(alltoken)}。三个底座共同课程已经分别消耗 684.2 万、396.4 万、381.1 万词元，均无稀有训练标签；相应的额外绑定标注分别为 910,944、382,869、359,652 次。这个分母对判断整项训练投入尤其重要。[独立成本复算](independent_controls/qualified_course_totals.csv)']
    out+=['', '真族路由得到外部提供的规则身份，共享与自动模型只看普通题面。真族末层读出也拿到同一身份，因此能检验把这条信息用在检索处与只用在答案读出的差别。共享和四叶之间还同时改变了专家总容量、数据分流和正交约束。对照保留每题活跃量，四叶会存储更多参数。区间低端大于 1× 才支持候选方法省样本。两臂同时删失的复制照计；此时可识别区间为 [0, ∞]。[每个种子与前一观测成本](qwen_threshold_seed.csv) · [全部成本与区间](qwen_threshold_costs.csv) · [全部配对倍率](qwen_efficiency_ratios.csv)','',
          '![Rare learning curves](fig1_qwen_data_efficiency_curves.png)','',
          '## 三、确定性门控有没有学到规则','']
    perse=pd.read_csv(R/'qwen_threshold_seed.csv')
    seed_detail=['| 全程预算内首次达 75% 的稀有曝光 | 种子 17 | 种子 29 | 种子 43 |','|---|---:|---:|---:|']
    for a in ARMS:
        z=perse[(perse.arm==a)&(perse['mode']=='within_budget_throughout')].sort_values('seed')
        seed_detail.append('| '+NAMES[a]+' | '+' | '.join(('' if v.observed else '>')+cost(v.rare_exposures) for _,v in z.iterrows())+' |')
    ix=out.index('![Rare learning curves](fig1_qwen_data_efficiency_curves.png)')
    out[ix:ix]=seed_detail+['']+refined_section()
    bpoints=pd.read_csv(R/'qwen_budget_matched_points.csv')
    bci=pd.read_csv(R/'qwen_budget_matched_ci.csv')
    bm=['','| 架构 | 全程最大 Wiki Δ（种子 / 步） | 超过 +0.05 的步点 / 30 | 末步开发选出的更新幅度，依种子 17 / 29 / 43 | 该配置在确认集的稀有双对 |','|---|---|---:|---|---|']
    for a in ARMS:
        part=byseed.xs(a,level='arm').delta
        who,when=part.idxmax()
        al=bpoints[(bpoints.arm==a)&(bpoints.step==600)].sort_values('seed').alpha
        val=bci[(bci.arm==a)&(bci.step==600)&(bci.measure=='key')&(bci['minus'].isna())]
        aa=' / '.join('无合格档' if pd.isna(x) else f'{x:g}' for x in al)
        av=(column_ci(val.iloc[0]) if len(val) else '至少一个种子缺合格比较点')
        bm.append(f'| {NAMES[a]} | {part.max():+.4f}（{who} / {when}） | {int((part>.05).sum())} | {aa} | {av} |')
    bm+=['','上表把新专家更新按相同档位 1、0.75、0.5、0.25、0 缩放。在完整独立开发 Wikipedia 上取最大且 Δ≤+0.04 的档，保留安全余量，再在确认语料及档案上复核；幅度 0 回到共同课程。所有原强度和未达预算的点均保留。[预算匹配的全部观测](qwen_budget_matched_points.csv) · [配对区间](qwen_budget_matched_ci.csv)','']
    bm.insert(1,f'同一批 13,824 个确认词元上，原始冻结 Qwen 的 NLL 为 {native_wiki:.4f} nat/词元。')
    bm.insert(2,'')
    idx=out.index('## 三、确定性门控有没有学到规则');out[idx:idx]=bm
    rsel=cond(rt,arm='gate',step=600,measure='selectivity');macc=cond(rt,arm='gate',step=600,measure='rare_matched_family_accuracy')
    out += [f'训练与部署都取概率加动态负载偏置后的 Top-1。每个种子用 1,024 个高频训练前缀归一化特征，同时用 1,024 个无标签校准前缀选择偏置更新率。这些未标注查看次数与有监督的稀有训练曝光分开计数。训练以直通梯度更新 8 维门控，无辅助负载损失。叶标签可在种子间交换，因此逐个种子单算熵，并分别画出 4×4 分布。最后一步，同族高低频问法同叶率比异族高低频高 **{pp(rsel.value)} 个百分点 [{pp(rsel.lo95)}, {pp(rsel.hi95)}]**。只用高频样本决定叶到族的对应后，稀有问法的族识别率为 {column_ci(macc)}。熵衡量负载有多分散，同族同叶衡量如何分配，关键编辑双对衡量这些分配是否改善实际检索。',
          '',f'固定检查点的完整 FP32 词表投影与同隐藏状态的候选点积复核，共记录 {ndis:,} 个预测分歧；原始表逐条件给出浮点最大差及受影响的行号。[数值复核](qwen/fp32_audit.csv) · [同族选择性](qwen_router_generalization.csv) · [通用模型配对区间](qwen_wiki_paired.csv)','',
          '![Deployed routing and Wikipedia](fig2_router_entropy_and_wiki_budget.png)','',
          '## 四、微型模型从选表进到选行','',
          '每个模型宽 256、4 头、10 层，每题活跃 17,628,448 个参数。共享 KV 组由 L5 产生一套缓存供 L6–L9 使用，Dense 各层保存自己的 K/V。全部模型测试时先在 151,936 词的完整词表生成中间实体 u，再把自产词元写进前缀作答。两个训练条件分别归档，表中沿用原 4,096 份确认档案，新增盲复核见下。','',
          '| 架构 | 初始课程高频双对 | 学绑定后高频原题 | 学绑定后高频双对 | 学绑定后稀有关键双对 | +128 / +256 稀有双对 | 75% 稀有双对需要的稀有曝光（累计验证） |',
          '|---|---:|---:|---:|---:|---|---:|']
    for a in MN:
        wk=micro_arm(weak,a,'key_0','high','dual')['mean']
        if a=='G1plain':
            out.append(f'| {MN[a]} | {pct(wk)} | — | — | — | — | — |');continue
        def mv(dist,group,metric):return micro_arm(bl,a,f'key_{dist}',group,metric)['mean']
        vals=[mv(0,'high','orig'),mv(0,'high','dual'),mv(0,'rare','dual'),mv(128,'rare','dual'),mv(256,'rare','dual')]
        rr=cond(cb,arm=a,measure='rare',seed='pooled')
        out.append(f'| {MN[a]} | {pct(wk)} | {pct(vals[0])} | {pct(vals[1])} | {pct(vals[2])} | {pct(vals[3])} / {pct(vals[4])} | {("" if rr.observed else ">")+cost(rr.cost)} |')
    out+=['', '初始课程包含原始 u/y 监督及按共同门槛启用的短档案和事实位置监督，独立 Dense 对照保留纯 u/y。新课程在所有架构的同一原生 L4 头上监督实体身份、关系角色与值写入，先缩短档案，再逐步恢复完整乱序档案，并撤去辅助。共享 KV 种子 17 得到 128,000 个 u/y 词元以及 5,143,340 次结构标注，最后 150 步这些辅助训练信号均为零。表中的省样本率以相同教师预算为前提。',
          '', '在同样的 128 个固定新档案，种子 17 将该原生头改读同句相距两个词元的另一个有效值。弱课程的共享 KV 模型，无论指定正确行还是旁边的错误值都只有 24/128 答对；学过绑定的同架构从 128/128 答对变成 0/128，128 次都改答了指定的错误值。这个比较说明该头写回的具体值能够驱动答案。[逐题干预](micro_pilot/G2bind_17/frozen_same_clause_value_patch.csv)','']
    for base in ('G1','G2','G3','G6oracle'):
        rr=cond(cr,control=base,proposed='G4',measure='rare')
        out.append(f'- {MN[base]} ÷ 真族正交 Q/O 的稀有曝光倍率为 {fmt(rr.lower)}×，配对 95% 区间 [{fmt(rr.ci_lower)}, {fmt(rr.ci_upper)}]。')
    blind=pd.read_csv(BL/'gate_by_arm_seed.csv')
    out+=['', f'先导扩组时同时看过既有高频测试的 1,024 份档案与独立验证的 448 份。为检验扩组选择，冻结全部权重及评分程序后再一次性评估一份新生成的 4,096 题。逐种子复核见[独立盲评](micro_blind/analysis/gate_by_arm_seed.csv)，共 {len(blind)} 个模型×种子。','',
          '## 五、学会查值时的 YOCO 谱','']
    bc=pd.read_csv(BL/'paired_endpoint.csv')
    out[-2:]=[]
    out+=['| 新盲面板 | 高频关键双对 | 稀有关键双对，原距 | 稀有关键双对，+256 |',
          '|---|---:|---:|---:|']
    for a in MN:
        if a=='G1plain':continue
        vals=[micro_arm(bc,a,k,group,'dual')['mean'] for k,group in [('key_0','high'),('key_0','rare'),('key_256','rare')]]
        out.append('| '+MN[a]+' | '+' | '.join(pct(v) for v in vals)+' |')
    out+=['','## 五、学会查值时的 YOCO 谱','']
    cache=pd.read_csv(B/'fixed_doc_K.csv')
    m=cache[(cache.arm=='G2')&(cache.op=='K')&(~cache.centered)].groupby('step')[['top1','erank_energy','angle_previous']].mean()
    steps=(75,400,575,2000)
    out+=['| 共享 KV 观测步点 | K 首方向能量 | K 有效秩 | 距上一谱快照的主方向转角 |','|---:|---:|---:|---:|']
    for step in steps:
        k=m.loc[step];out.append(f'| {step} | {pct(k.top1)} | {k.erank_energy:.1f} | {k.angle_previous:.1f}° |')
    out+=['',f'上表固定四个档案、三种子，剔除首位置，以未中心化 K 的平方奇异值计算能量和熵有效秩。每 25 步联合检查损失下降及其加速、裁剪前梯度峰、K 首方向能量下降 ≥5 个百分点与前八维重合 <0.85，再核对 Consumer 跨层 Q 与 O 的方向重合是否都下降。{int((ph.all_geometry>0).sum())}/{len(ph)} 次训练至少出现一次三类几何与行为同窗，加入检索门槛、双对增长和课程交界排除后为 {nph}/{len(ph)}。相变的结论限定在这套实体检索、样本量和观测间隔。[所有候选窗口](micro_pilot/analysis/phase_windows.csv) · [跨层 Q/O](micro_pilot/analysis/QO_cross_layer.csv) · [跨叶 Q/O](micro_pilot/analysis/QO_cross_leaf.csv)','',
          '![Binding and spectral dynamics](fig3_micro_hop1_and_yoco_phase.png)','',
          '## 六、交付、复现与证据范围','',
          '四个 80 GB H100 reserved 作业分别为 pt-zl4pye6x、pt-dddg6yap、pt-s39swihb 和 pt-d4yt6yxn。最初等待第 4 张卡时，本地一个 H100 分区按同槽位临时补位。每条训练臂保留配置、题序、真实输入数、损失、计算设备与状态哈希。[运行与状态](../receipts/latest_state.json) · [权重清单](checkpoint_inventory.csv) · [独立对照审计](independent_controls/independent_controls_cn.md)','',
          '[四题逐字案例](cases_e04_cn.md) · [Qwen 三档距离及所有逐族指标](qwen/checkpoint_metrics.csv) · [微型两训练条件的逐组区间](micro_pilot/analysis/paired_endpoint.csv) · [最终盲复核](micro_blind/analysis/paired_endpoint.csv)','']
    phase_lines=['| 同一绑定课程 | 过检索门槛 / 3 | 有损失与梯度窗 / 3 | 有 K 基切换窗 / 3 | 完整联合且远离教学切换 / 3 |','|---|---:|---:|---:|---:|']
    for a in MN:
        if a=='G1plain':continue
        f=ph[ph.arm==a]
        ns=[int(f.final_gate.sum()),int((f.behavior>0).sum()),int((f.k_event>0).sum()),int((f.unforced_joint>0).sum())]
        phase_lines.append('| '+MN[a]+' | '+' | '.join(f'{v}/3' for v in ns)+' |')
    at=out.index('![Binding and spectral dynamics](fig3_micro_hop1_and_yoco_phase.png)')
    out[at:at]=phase_lines+['']
    return '\n'.join(out)
if __name__=='__main__':
    (R/'summary_e04_cn.md').write_text(main())
