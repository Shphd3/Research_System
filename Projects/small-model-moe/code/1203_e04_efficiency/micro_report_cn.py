"""Stand-alone E04 micro-track findings, native-pointer diagnostics, and separate binding pilot."""
import itertools
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from micro_panel import OUT,ROOT,SEEDS
from micro_run import ARMS
from micro_results import bci,phase_scan
from thresholds import bootstrap_indices

AN=OUT/'analysis'
NAMES=dict(G1='Dense',G2='共享 KV',G3='末层 MLP，真族',G4='正交 Q/O，真族',G5gate='正交 Q/O，8维门控',
           G6oracle='随机 Q/O，匹配真族负载',G6gate='随机 Q/O，匹配门控负载',G1plain='Dense，只监督 u/y')
def p(x):return f'{x*100:.2f}%'
def pp(x):return f'{x*100:+.2f}'
def unit(frame,col):
    mat=frame.groupby(['seed','family'])[col].mean().unstack().reindex(SEEDS)
    return bci(mat.to_numpy()) if mat.shape==(3,4) else None


def pick_ci(frame,arm,scope,group,metric,baseline=None):
    sel=frame[(frame.arm==arm)&(frame.scope==scope)&(frame.group==group)&(frame.metric==metric)]
    sel=sel[sel.baseline.isna()] if baseline is None else sel[sel.baseline==baseline]
    if len(sel)!=1:raise IndexError((arm,scope,group,metric,baseline,len(sel)))
    return sel.iloc[0]


def numeric_cases():
    cases=pd.read_csv(AN/'heldout_case_pairs.csv')
    target=cases[(cases.arm=='G2')&(cases.seed==17)&(cases.frequency==1)&cases.variant.isin(['orig','key_edit'])]
    table=['| 族 | 问句原文 | 原题与修改的第二条必要事实 | 模型自己给的 u；原/改金标、预测和金标条件概率 |',
           '|---|---|---|---|']
    for g,data in target.groupby('family'):
        a=data[data.variant=='orig'].iloc[0];b=data[data.variant=='key_edit'].iloc[0]
        table.append(f"| {int(g)}，{a.id} | {a.question} | {a.hop1}　{a.hop2} → {b.hop2} | {a.generated_u} / {b.generated_u}（金标 {a.gold_u}）；{a.gold_y} → {a.predicted_y}（{p(a.p_gold4)}），{b.gold_y} → {b.predicted_y}（{p(b.p_gold4)}） |")
    return table


def pointer_table():
    data=[]
    for name in ARMS:
        for s in SEEDS:
            path=OUT/f'{name}_{s}'/'native_head_audit.csv'
            if path.exists():data.append(pd.read_csv(path))
    if not data:return []
    audits=pd.concat(data)
    out=audits[(audits.view=='orig')&(audits['head']==2)].copy()
    out['target_minus_same_role']=out.mass-out.same_role_distractor_mean
    rows=[]
    for (arm,decision),df in out.groupby(['arm','decision']):
        for metric in ('mass','same_role_distractor_mean','target_minus_same_role','role_total_mass','role_argmax_correct','top1'):
            c=unit(df,metric)
            if c is not None:rows.append(dict(arm=arm,decision=decision,metric=metric,mean=c[0],lo=c[1],hi=c[2]))
    if rows:pd.DataFrame(rows).to_csv(AN/'native_pointer_ci.csv',index=False)
    return rows


def pilot_tables():
    path=ROOT/'results/micro_pilot/G2bind_17'
    if not (path/'complete.json').exists():return ['单种子实体绑定先导尚无最终判定。']
    end=json.loads((path/'complete.json').read_text());u=pd.read_csv(path/'updates.csv');cv=pd.read_csv(path/'curves.csv')
    va=end['validation_high'];te=end['test_high']
    rows=[f"G2bind/17 获得 {end['supervised_tokens']:,} 个 u/y 金标词元与另外 {end['additional_label_count']:,} 个训练标注。每步分别保存所用词元与额外类别、实体、位置的次数。最后 1,000 步完全使用模型自己的 Q/K/V，最后 150 步仅用 u/y 预测损失。部署验证和测试全程从前缀自产 u。",
          f"该先导的原测试曾用于扩组决定，只依赖独立验证成绩时也会作相同决定。另用全部21份权重封存后新建的4096道盲题作终态确认。独立验证的高频原题是 {p(va['orig'])}、关键双对 {p(va['dual'])}（{va['n']} 道）；确认测试为 {p(te['orig'])} 和 {p(te['dual'])}（{te['n']} 道），全词表第一跳为 {p(te['u'])}，若直接给金标 u，末步为 {p(te['y_true_u'])}。先导{'通过' if end['gate'] else '未通过'}预注册高频双门。",
          '', '| 步点 | 完整高频 u / y / 关键双对 | 原生两句 u / y | 固定正确源位置，完整档案 u / y |','|---:|---|---|---|']
    for st in (100,250,500,800,1000,1500,1850,2000):
        z=cv[(cv.step==st)&(cv.scope=='val')&(cv.family==-1)&(cv.group=='high')]
        if z.empty:continue
        a=z.iloc[0];short=cv[(cv.step==st)&(cv.scope=='short_local_orig')&(cv.family==-1)&(cv.group=='all')]
        local=f"{p(short.iloc[0].u)} / {p(short.iloc[0].orig)}" if len(short) else '—'
        file=path/'validation'/f'oracle_source_diagnostic_{st:04}.npz'
        if file.exists():
            with np.load(file) as g:oracle=f"{p(g['u_correct'].mean())} / {p(g['y_correct'].mean())}"
        else:oracle='—'
        rows.append(f"| {st} | {p(a.u)} / {p(a.orig)} / {p(a.dual)} | {local} | {oracle} |")
    ph=phase_scan(path,cv,bool(end['gate']));ph.to_csv(AN/'binding_pilot_phase_windows.csv',index=False)
    f=pd.read_csv(path/'monitor/cache.csv');f=f[(f.layer==5)&(f.op=='K')&~f.centered]
    delta=f[f.step==2000].mean(numeric_only=True)-f[f.step==75].mean(numeric_only=True)
    rows+=['',f"先导中符合语言损失、梯度与 K 同窗标准的有 {int(ph.classic.sum())} 个窗口，再要求 Q/O 同时分化为 {int(ph.all_geometry.sum())} 个；排除课程边界/辅助线性退坡，且在已通过读取门槛的同期读数上，同时满足者 {int(ph.post_gate_unforced_joint.sum())} 个。L5 K 的第75至2000步第一方向份额变化 {pp(delta.top1)} pp。单种子的模型差异和时间顺序单列，无法替代配对跨架构比较。"]
    return rows


def main():
    g=pd.read_csv(AN/'gate_by_arm_seed.csv');end=pd.read_csv(AN/'paired_endpoint.csv');ph=pd.read_csv(AN/'phase_windows.csv')
    controls=pd.read_csv(AN/'test_by_family_seed.csv');complete=set(a for a,x in g.groupby('arm') if len(x)==3)
    read=pointer_table()
    out=['# E04 微型 Transformer 的两跳实体读取','',f"已完成 {len(g)} 个配对模型运行，其中 {int(g.gate.sum())} 个在完整档案上达到高频原题与关键编辑双对均≥80%的验证和测试门槛。每个运行训练 2,000 步、64,000 次题目曝光、128,000 个目标词元；每个高频测试读数覆盖 1,024 个档案。", '']
    out+=['| 模型 | 测试高频 u（全词表） | 测试高频 y | 高频关键双对 [95% CI] | 测试稀有关键双对 | 给出正确 u 后的高频 y | 双门通过种子 |','|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        if arm not in complete:continue
        def x(metric,group='high'):return pick_ci(end,arm,'key_0',group,metric)
        d=x('dual')
        out.append(f"| {NAMES[arm]} | {p(x('u')['mean'])} | {p(x('orig')['mean'])} | {p(d['mean'])} [{p(d.lo)}, {p(d.hi)}] | {p(x('dual','rare')['mean'])} | {p(x('y_true_u')['mean'])} | {g[g.arm==arm].gate.sum()}/3 |")
    out+=['','每个档案有真实的两条必要事实。模型给定人物和问题先从 151,936 个词元里选一个中间实体 u，随后读入自己的 u，从同族四个值中回答 y。关键编辑交换第二跳的两个值；双对要求同一道题编辑前后都答对。训练固定种子 17、29、43 和题序。置信区间配对抽取种子与四个规则族各 1,000 次。','']
    for a,b in [('G4','G3'),('G4','G6oracle'),('G5gate','G6gate'),('G1','G1plain')]:
        if a in complete and b in complete:
            x=pick_ci(end,a,'key_0','rare','dual',b)
            out.append(f"- {NAMES[a]}减去{NAMES[b]}的稀有关键编辑双对差为 {pp(x['mean'])} pp，95% CI [{pp(x.lo)}, {pp(x.hi)}] pp。")
    if (AN/'rare075_observations.csv').exists():
        threshold=pd.read_csv(AN/'rare075_observations.csv')
        points=threshold[(threshold.seed=='pooled')&(threshold.measure=='rare')]
        out+=['',f"41 个预定验证读数中，{int(points.observed.sum())}/{len(points)} 个完成三种子的训练条件达到 75% 稀有关键双对，最后观察到每种子 {int(points.cost.max()) if not points.empty else 0:,} 次累计稀有曝光。两个比较组均未越线时，效率倍率区间从零延伸到无穷。"]
    if read:
        df=pd.DataFrame(read)
        out+=['','## 学到了关系族还是具体事实','',
              '在四族×四种外壳分别取 8 道固定测试原题，共128道；每道有3个同关系的一跳记录、4个同关系的二跳属性，以其余同角色词元的平均注意力为对照。以下报告实际接受位置监督的 L4.H2。','',
              '| 组、决策点 | 分给全部同族候选 | 必要值 | 同角色错值逐个平均 | 必要−错值 [95% CI], pp |','|---|---:|---:|---:|---:|']
        for arm in ('G1','G2','G4','G1plain'):
            for hop in ('u','y'):
                a=df[(df.arm==arm)&(df.decision==hop)].set_index('metric')
                if a.empty:continue
                z=a.loc['target_minus_same_role']
                out.append(f"| {NAMES[arm]}，{hop} | {p(a.loc['role_total_mass','mean'])} | {p(a.loc['mass','mean'])} | {p(a.loc['same_role_distractor_mean','mean'])} | {pp(z['mean'])} [{pp(z.lo)}, {pp(z.hi)}] |")
    out+=['','## 共享缓存、损失与梯度是否同时改变','',
          f"{ph.groupby(['arm','seed']).ngroups} 条轨迹中，符合预先约定的语言损失降幅和梯度峰的窗口共 {int(ph.behavior.sum())} 个。再同时要求 K 第一方向份额下降至少5 pp和前八维重合低于0.85，剩 {int(ph.classic.sum())} 个；加上消费者 Q 右/O 左跨层重合均下降，剩 {int(ph.all_geometry.sum())} 个。落在 550–650 步历史窗口且满足全部四条的计数为 {int(ph[ph.historical].all_geometry.sum())}。只按通过两跳门槛、已到达门槛、去除课程/辅助切换、并有同期高频检索增益，计数为 {int(ph.post_gate_unforced_joint.sum())}。"]
    c=pd.read_csv(AN/'fixed_doc_K.csv');w=pd.read_csv(AN/'QO_cross_layer.csv')
    out+=['','| 模型 | K 第一方向份额 75→575→2,000 | 能量熵有效秩 75→2,000 | 第2,000步消费者 Q/O 跨层前16维重合 |','|---|---|---|---|']
    for arm in ('G1','G2','G4','G5gate'):
        if arm not in complete:continue
        a=c[(c.arm==arm)&~c.centered].groupby('step').mean(numeric_only=True)
        z=w[(w.arm==arm)&(w.la>=6)&(w.step==2000)].groupby('op').overlap16.mean()
        out.append(f"| {NAMES[arm]} | {' → '.join(p(a.loc[s,'top1']) for s in [75,575,2000])} | {a.loc[75,'erank_energy']:.1f} → {a.loc[2000,'erank_energy']:.1f} | {z.Q:.4f} / {z.O:.4f} |")
    out+=['','K 按层5的共享缓存、固定四个原档案、去掉首位置后在每个文档内分解，输入矩阵每行拼接四头经过 RoPE 的 K；Dense 取对应层的本层 K。相邻25步记录第一方向夹角、奇异值与能量两种有效秩及未中心化/中心化结果。随机独立16维子空间在256维环境的重合期望为0.0625。未达到行为门槛的轨迹仍提供真实几何读数，无法判定该几何对应了可用的长尾读取能力。','',
          '## 新增单种子实体绑定先导','',*pilot_tables(),'','## 四族原文案例','',*numeric_cases(),'',
          '条件概率在同一文档的四个候选中归一化。“原/改”的金标各自按对应版本重算。全部16候选、完整词表与独立 FP32 候选点积复核在原始预测中。','',
          '[验证门槛](analysis/gate_by_arm_seed.csv) · [逐题来源与输出](analysis/heldout_case_pairs.csv) · [配对差值](analysis/paired_endpoint.csv) · [谱与梯度时间窗](analysis/phase_windows.csv) · [独立同角色注意力](analysis/native_pointer_ci.csv) · [先导证据](../micro_pilot/G2bind_17/)']
    (OUT/'summary_micro_cn.md').write_text('\n'.join(out)+'\n')
    print('wrote',OUT/'summary_micro_cn.md',len(g))


if __name__=='__main__':main()
