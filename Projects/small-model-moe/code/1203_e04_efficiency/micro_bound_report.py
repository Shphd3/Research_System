"""Three-seed native inference after the independent binding curriculum and comparison to its predecessor."""
import json
import numpy as np
import pandas as pd
from micro_panel import ROOT,OUT,SEEDS,GROUPS
from micro_report_cn import NAMES,p,pp,pick_ci,unit
from micro_results import bci,BS,BF

BOUND=ROOT/'results/micro_pilot'
AN=BOUND/'analysis'


def route_analysis():
    route_file=AN/'routing_by_family.csv'
    if not route_file.exists() or route_file.stat().st_size<5:return pd.DataFrame(columns=['arm','seed','distance','family','entropy','rule_selectivity'])
    table=pd.read_csv(route_file)
    out=[]
    for (arm,seed,distance),d in table.groupby(['arm','seed','distance']):
        def probabilities(f):
            a=d[d.freq==f].set_index('family').sort_index()[[f'leaf{j}' for j in range(4)]].to_numpy()
            return a/a.sum(1,keepdims=True)
        common,rare=probabilities(16),probabilities(1)
        cross=common@rare.T
        marginal=(rare+common).mean(0)/2
        entropy=float(-(marginal[marginal>0]*np.log2(marginal[marginal>0])).sum())
        for f in range(4):
            within=cross[f,f];across=np.delete(cross[f],f).mean()
            out.append(dict(arm=arm,seed=seed,distance=distance,family=f,same_family_cross_shell=within,
                wrong_family_cross_shell=across,rule_selectivity=within-across,entropy=entropy))
    frame=pd.DataFrame(out)
    frame.to_csv(AN/'deployment_route_selectivity.csv',index=False)
    return frame


def case_table():
    cases=pd.read_csv(AN/'heldout_case_pairs.csv')
    rows=['| 族、稀有原题 | 原文第一跳；第二跳原文与交换 | 自产中间实体 | 原/改预测、对应金标概率 | 门控专家（原/改） |','|---|---|---|---|---|']
    arm='G5gate' if (cases.arm=='G5gate').any() else 'G2'
    target=cases[(cases.arm==arm)&(cases.seed==17)&(cases.frequency==1)]
    for family,df in target.groupby('family'):
        a=df[df.variant=='orig'].iloc[0];b=df[df.variant=='key_edit'].iloc[0]
        route=f'{a.route} / {b.route}' if a.route>=0 else '共享'
        rows.append(f"| {family} {a.id}　{a.question} | {a.hop1}　{a.hop2} → {b.hop2} | {a.generated_u} / {b.generated_u} | {a.predicted_y} ({p(a.p_gold4)}) / {b.predicted_y} ({p(b.p_gold4)}) | {route} |")
    return rows


def fresh_case_table(directory):
    from micro_blind import PRESELECTED_ROWS
    table=pd.read_csv(directory/'blind_cases.csv')
    table=table[(table.arm=='G5gate')&(table.seed==17)&table.row_id.isin(PRESELECTED_ROWS)]
    rows=['| 新档案、问题 | 第一跳原句；第二跳原句 → 改写 | 全词表自产 u；原/改最终词 | 原/改各自金标概率（四选一） | 路由叶（原/改） |','|---|---|---|---:|---|']
    for row_id,df in table.groupby('row_id'):
        a=df[df.view=='orig'].iloc[0];b=df[df.view=='key_edit'].iloc[0]
        rows.append(f"| {a.id} {a.question} | {a.hop1} {a.hop2} → {b.hop2} | {a.generated_u} / {b.generated_u}；{a.predicted_y_full_vocab} / {b.predicted_y_full_vocab} | {p(a.p_gold4)} / {p(b.p_gold4)} | {a.route} / {b.route} |")
    assert table.family.nunique()==len(PRESELECTED_ROWS) and len(rows)==6
    return rows


def training_and_deployment_routes():
    rows=[]
    for seed in SEEDS:
        path=BOUND/f'G5gatebind_{seed}'
        if not (path/'complete.json').is_file():continue
        with np.load(path/'train_routes.npz') as training,np.load(path/'predictions/orig_0.npz') as test:
            batches=training['route']; routes=test['route']
            single_leaf=np.equal(batches.min(axis=1),batches.max(axis=1))
            row=dict(seed=seed,training_batches=len(batches),one_leaf_batches=int(single_leaf.sum()),test_questions=len(routes))
            for phase,choices in [('training',batches.ravel()),('test',routes)]:
                counts=np.bincount(choices,minlength=4);p=counts[counts>0]/counts.sum()
                row[phase+'_entropy_bits']=float(-(p*np.log2(p)).sum())
                row.update({f'{phase}_leaf{j}':int(n) for j,n in enumerate(counts)})
            rows.append(row)
    table=pd.DataFrame(rows)
    if len(table):table.to_csv(AN/'gate_training_vs_deployment.csv',index=False)
    return table


def render():
    gates=pd.read_csv(AN/'gate_by_arm_seed.csv');end=pd.read_csv(AN/'paired_endpoint.csv')
    curves=pd.read_csv(AN/'curves.csv');threshold=pd.read_csv(AN/'rare075_observations.csv');ratio=pd.read_csv(AN/'rare075_cost_ratios.csv')
    phase=pd.read_csv(AN/'phase_windows.csv');old=pd.read_csv(OUT/'analysis/gate_by_arm_seed.csv')
    gates['condition']='binding course';old['condition']='u/y and standard course';old.loc[old.arm=='G1plain','condition']='u/y only'
    allgate=pd.concat([old,gates]);allgate.to_csv(AN/'gates_across_curricula.csv',index=False)
    blind_dir=ROOT/'results/micro_blind/analysis'
    blind_complete=(blind_dir/'paired_endpoint.csv').is_file()
    if blind_complete:
        end=pd.read_csv(blind_dir/'paired_endpoint.csv')
        bgate=pd.read_csv(blind_dir/'gate_by_arm_seed.csv')
        blind_note=f'下面的终态准确率来自训练结束、21份权重同时封存后另行评分的4,096道全新档案，其中高频门槛通过 {int(bgate.gate.sum())}/{len(bgate)} 个模型运行。'
    else:blind_note='全架构封存后的新4096题盲态确认等待最终文件，以下终态表当前来自原留出测试。'
    rm=route_analysis();stats=threshold[(threshold.seed.eq('pooled'))&(threshold.measure=='rare')].set_index('arm')
    tokens=threshold[(threshold.seed.eq('pooled'))&(threshold.measure=='prefix_tokens')].set_index('arm')
    texts=['# 绑定监督撤除后的微型模型架构比较','',
       f"在 2,000 步完全相同的实体绑定课程中，{int(gates.gate.sum())}/{len(gates)} 个模型运行同时达到预定的高频原题准确率与关键编辑双对率门槛，独立验证每种子448道、测试1,024道。原课程的对应数字是 {int(old.gate.sum())}/{len(old)}。训练用显式目标教实际查询与键匹配到具体的人或实体，再由值携带属性；验证和测试仅输入完整、打乱句序的原档案，模型从全词表独立给出第一跳。",
       '', 'G2bind/17 同时参看了原独立验证和原测试作扩组决定；单看448道高频验证也会得到相同决定。'+blind_note, '', '| 模型（三种子） | 稀有编辑双对首次达到75%的步数 | 稀有曝光区间（上个/首达读数） | 首达总输入词元 | 稀有双对，原距离 / +128 / +256 | 高频 u / 原题 / 双对 |','|---|---:|---:|---:|---:|---:|']
    for arm in GROUPS:
        if arm not in stats.index:continue
        a=stats.loc[arm];t=tokens.loc[arm]
        def score(scope,group,metric):return pick_ci(end,arm,scope,group,metric)['mean']
        cross='右删失' if not a.observed else str(int(a.step));distance=' / '.join(p(score(f'key_{ds}','rare','dual')) for ds in (0,128,256))
        high=' / '.join(p(score('key_0','high',m)) for m in ('u','orig','dual'))
        texts.append(f"| {NAMES[arm]} | {cross} | ({a.previous_observation:.1f}, {a.cost:.1f}] | {t.cost:,.0f} | {distance} | {high} |")
    texts+=['','每步32个档案，同一种子、所有组题序相同。稀有曝光计重复训练，词元只计实际未填充前缀。门槛取四个稀有族等权、三个种子等权的整条验证曲线；每50步读一次，首次达到同一水平的前一读数与首达读数给出观测精度。','',
      '| 比较 | 稀有曝光成本倍率 [配对95%区间] | 总输入词元成本倍率 [配对95%区间] |','|---|---:|---:|']
    for a,b in [('G4','G2'),('G4','G3'),('G4','G6oracle'),('G5gate','G6gate'),('G5gate','G4')]:
        entries=[]
        for metric in ('rare','prefix_tokens'):
            m=ratio[(ratio.control==b)&(ratio.proposed==a)&(ratio.measure==metric)]
            if len(m)==1:
                x=m.iloc[0];entries.append(f'{x.lower:.2f} [{x.ci_lower:.2f}, {x.ci_upper:.2f}]' if x.lower==x.upper else f'[{x.lower:.2f}, {x.upper:.2f}]；95% [{x.ci_lower:.2f}, {x.ci_upper:.2f}]')
        if len(entries)==2:texts.append(f"| {NAMES[b]} ÷ {NAMES[a]} | {entries[0]} | {entries[1]} |")
    texts+=['','倍率大于1表示后者在同一阈值使用的曝光较少。每次同时重采样配对种子与任务族，重新寻找整个曲线的首达点；不把尚未越线的重抽样删掉。','',
      '## 证据落在了哪一条事实','']
    pointers=[]
    for arm in GROUPS:
        for seed in SEEDS:
            file=BOUND/f'{arm}bind_{seed}/native_head_audit.csv'
            if file.exists():pointers.append(pd.read_csv(file))
    if pointers:
        fp=pd.concat(pointers);fp=fp[(fp.view=='orig')&(fp['head']==2)].copy();fp['delta']=fp.mass-fp.same_role_distractor_mean
        vals=[]
        for (arm,hop),df in fp.groupby(['arm','decision']):
            for key in ('mass','same_role_distractor_mean','delta','role_argmax_correct'):
                v=unit(df,key)
                if v is not None:vals.append(dict(arm=arm,hop=hop,metric=key,mean=v[0],lo=v[1],hi=v[2]))
        if vals:
            v=pd.DataFrame(vals);v.to_csv(AN/'native_pointer_ci.csv',index=False)
            for arm in ['G2','G4','G5gate']:
                for hop,label in [('u','中间实体'),('y','最终属性')]:
                    t=v[(v.arm==arm)&(v.hop==hop)].set_index('metric')
                    if len(t):
                        x=t.loc['delta'];texts.append(f"- {NAMES[arm]}读取{label}时，L4头2分给必要词的质量 {p(t.loc['mass','mean'])}，同族同角色错词逐个平均 {p(t.loc['same_role_distractor_mean','mean'])}，配对差 {pp(x['mean'])} pp [{pp(x.lo)}, {pp(x.hi)}]。")
    cp=[]
    for a,folder in [('weak',OUT),('binding',BOUND)]:
        for s0 in SEEDS:
            stem='G2' if a=='weak' else 'G2bind'
            file=folder/f'{stem}_{s0}/frozen_same_clause_value_patch.csv'
            if file.exists():cp.append(pd.read_csv(file).assign(condition=a))
    if cp:
        pa=pd.concat(cp);pa.groupby(['condition','seed','intervention'])[['correct','foil_pred','p_gold4','p_foil4','absolute_distance_gap']].mean().to_csv(AN/'same_clause_patching_by_seed.csv')
        texts+=['','同句错值干预只换 L4 头2 的最终查询读到的值。128 道独立档案中两个并列值在每道题都相距恰好2词元，输入、自产 u 和其余头保持各自原来的前向。','',
                '| G2条件 | 种子数×128档案 | 原生正确 | 强制读必要值正确 | 强制读同句错值后正确 / 精确改说错值 |','|---|---:|---:|---:|---:|']
        for cat,df in pa.groupby('condition'):
            a=df.groupby('intervention')[['correct','foil_pred']].mean()
            texts.append(f"| {cat} | {df.seed.nunique()} ×128 | {p(a.loc['native','correct'])} | {p(a.loc['force_gold','correct'])} | {p(a.loc['force_other','correct'])} / {p(a.loc['force_other','foil_pred'])} |")
    from micro_distance_summary import finish
    if finish():
        dr=pd.read_csv(AN/'long_distance_reader_ci.csv')
        paired=pd.read_csv(AN/'long_distance_reader_paired.csv')
        texts+=['','在原测试128道固定档案的长距诊断中，额外输入的无关句、所有键和缓存保持原值，只干预 L4 头2 在两个决策位置的查询 RoPE 旋转。反向控制在同一查询上产生等范数的变化。','',
                '| 新增长度 | 原生关键双对 | 回移新增长度 | 等幅向前 | 回移减去等幅向前 [95% 区间], pp |','|---:|---:|---:|---:|---:|']
        for dist in (128,256):
            q=dr[(dr.distance==dist)&(dr.intermediate=='self')&(dr.metric=='key_dual')].set_index('shift')
            x=paired[(paired.distance==dist)&(paired.control_shift==dist)&(paired.intermediate=='self')&(paired.metric=='key_dual')].iloc[0]
            texts.append(f"| +{dist} | {p(q.loc[0,'mean'])} | {p(q.loc[-dist,'mean'])} | {p(q.loc[dist,'mean'])} | {pp(x['mean'])} [{pp(x.lo)}, {pp(x.hi)}] |")
        texts+=['','回移使用人工已知的填充长度。这里测量合成长距失效的来源，原生部署成绩仍采用未经干预的长档案。每个种子和每题、每个改动方向的结果见 G2bind 各运行的 long_distance_reader.csv；对照区间见 [位相诊断配对表](analysis/long_distance_reader_paired.csv)。']
    texts+=['','各组都接受同一处 L4 的绑定训练。因此这些比较衡量共同绑定信号存在时下游专家能否进一步省样本。另可对照只学习两级答案、和只标注意力位置的课程。三种课程同时改变了显式监督、档案长度与早期教师指引，识别的是整套课程效果。留出档案从相同的人名、实体词与四条关系规则生成，考查新组合上的读取。','',
      '## 自动路由与共享缓存动力学','']
    for arm in ['G4','G5gate','G6gate']:
        sub=rm[(rm.arm==arm)&(rm.distance==0)]
        if len(sub)==12:
            c=unit(sub,'rule_selectivity');e=sub.groupby('seed').entropy.first()
            texts.append(f"- {NAMES[arm]}在高频与稀有两档合计2,048道原距测试题上的负载熵为 {', '.join(f'{z:.2f}' for z in e)} bits（上限2）；同族高频-稀有共用同一叶的概率减去异族概率为 {pp(c[0])} pp [{pp(c[1])}, {pp(c[2])}]。")
    gate_use=training_and_deployment_routes()
    if len(gate_use)==3:
        perseed=gate_use.sort_values('seed')
        train_entropy=', '.join(f'{x:.3f}' for x in perseed.training_entropy_bits)
        test_entropy=', '.join(f'{x:.3f}' for x in perseed.test_entropy_bits)
        single=', '.join(str(int(x)) for x in perseed.one_leaf_batches)
        texts+=['',f'自动门控在全部64,000次训练曝光上的叶负载熵依种子为 {train_entropy} bits。三个种子的2,000个训练批中，分别有 {single} 个批次让整批32条数据只用一个叶。固定末次权重与路由偏置后，在原测试全部4,096条完整档案上，部署熵分别为 {test_entropy} bits。跨更新累计的均衡可与单个更新的集中并存。逐叶整数见 [训练与部署负载](analysis/gate_training_vs_deployment.csv)。']
    cache=pd.read_csv(AN/'fixed_doc_K.csv');cross=pd.read_csv(AN/'QO_cross_layer.csv')
    texts+=['','| 模型 | K 第一方向，第75 / 575 / 2000步 | 能量有效秩，75 → 2000 | 跨消费者 Q / O 重合（最终） | 几何、损失、梯度同时满足的窗口 / 其中已进读取区且排除人为课程变化 |','|---|---|---|---|---|']
    for arm in GROUPS:
        d=cache[(cache.arm==arm)&~cache.centered];q=cross[(cross.arm==arm)&(cross.la>=6)&(cross.step==2000)];ph=phase[phase.arm==arm]
        if d.seed.nunique()!=3:continue
        c=d.groupby('step').mean(numeric_only=True);s=q.groupby('op').overlap16.mean()
        texts.append(f"| {NAMES[arm]} | {' / '.join(p(c.loc[j,'top1']) for j in (75,575,2000))} | {c.loc[75,'erank_energy']:.1f} → {c.loc[2000,'erank_energy']:.1f} | {s.Q:.4f} / {s.O:.4f} | {ph.all_geometry.sum()} / {ph.post_gate_unforced_joint.sum()} |")
    texts+=['','K 为同四个固定真实档案的 L5 非首位置缓存，每个位置将四头经过 RoPE 后的 K 拼成256维，另保留中心化、奇异值熵有效秩与方向旋转。该协议要求语言损失加速、梯度峰、K 第一方向占比下降与前八维旋转、消费者的全量共享 Q 右/O 左子空间分化同时出现，已进入行为门槛并附同期改善；跨课程边界和连续教师退坡的窗口另列。四个低秩叶的两两重合在 QO_cross_leaf.csv 中另列。所有额外标注在最后150步均已撤除。','',
            '## 四族真实稀有案例','',*case_table(),'']
    if blind_complete:
        same=pd.read_csv(blind_dir/'fp32_certificate.csv')
        neg=same[same.arm.str.startswith('G6')]
        texts+=['## 封存后独立复核的四份档案','',
            f"三种子共重放 {len(same)} 份模型和视图组合，每份4,096题。全词表最后一层以FP32投影；其四候选排序与直接点积逐题复核有 {int(same.argmax_disagreements.sum())} 次不一致。两种随机路由的 {len(neg)} 份评分均在每个实际前向批内逐叶匹配对应供体，其中每份有 {int(neg.matched_forward_batches.min())} 个批次。以下展示出分前已指定的四个题号，读取自动门控种子17的原始预测。",'',*fresh_case_table(blind_dir),'']
    texts+=[
            '[封存后的新面板结果](../micro_blind/analysis/paired_endpoint.csv) · [原始分层及配对区间](analysis/paired_endpoint.csv) · [首达成本与删失统计](analysis/rare075_cost_ratios.csv) · [原生部署损失](analysis/native_validation_loss.csv) · [逐25步谱、损失及课程边界](analysis/phase_windows.csv) · [所有逐题例](analysis/heldout_case_pairs.csv)']
    (BOUND/'summary_binding_cn.md').write_text('\n'.join(texts)+'\n')
    print('wrote',BOUND/'summary_binding_cn.md')


if __name__=='__main__':render()
