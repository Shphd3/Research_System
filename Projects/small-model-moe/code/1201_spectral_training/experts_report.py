"""Write the document-04 summary from the completed paired three-seed runs."""
import csv
import json
from pathlib import Path
import re
import numpy as np

ROOT=Path('/data/250010109/MoE_Router/experiments/1201_spectral_training/experts')

def write(root):
    def table(name):
        with (root/name).open() as f:return list(csv.DictReader(f))
    pn=table('paired_three_seeds.csv'); outcomes=table('results_by_seed.csv')
    comparisons=[
        ('完整两跳','oracle','random',False,False,False,'真族／稳定随机'),
        ('完整两跳＋族提示','oracle','random',True,False,False,'真族／稳定随机'),
        ('完整两跳','feature','load_random',False,False,False,'原谱尾四簇／负载匹配'),
        ('完整两跳','sae_feature','sae_load_random',False,False,False,'SAE 四簇／负载匹配'),
        ('完整两跳','oracle','wide_shared',False,False,False,'真族／等总容量宽共享'),
        ('已给终点＋族提示','oracle','random',True,True,False,'真族／稳定随机'),
        ('已给终点＋族提示','oracle','shared',True,True,False,'真族／单共享'),
        ('已给终点＋族提示','oracle','readout',True,True,False,'真族改 Q/V／真族只改写回'),
        ('已给终点＋族提示，统一答案映射','oracle','random',True,True,True,'真族／稳定随机'),
        ('已给终点','feature','load_random',False,True,False,'原谱尾四簇／负载匹配'),
        ('已给终点','feature','oracle',False,True,False,'原谱尾四簇／真族')]
    out=['# 按特征分群训练注意力专家','',
        '把两次查表的正确终点写进题面后，让共享同一张答案映射的题更新同一套参数，三次训练都明显提高了稀有组合的准确率。模型需要自行查表时，各组在新题上接近四选一的机会水平。冻结模型的谱尾向量和 SAE 四簇尚未实现按共享规则分工。','',
        '各组从 Qwen3-0.6B-Base 第 13 层谱拆分底座 C 的零步状态出发，训练 16,000 题、500 次更新。四个稀有组合各训练 143 次、测试 256 道新题。每题选中一个专家。Q/V 专家每题激活 20,480 个参数，单共享共存 20,480 个，四专家共存 81,920 个。秩 16 的宽共享每题激活 81,920 个。只改写回组每位专家有 20,480 个参数。','',
        '## 哪些比较改变了判断','',
        '准确率对三个种子及四个稀有组合等权平均。四个候选中最高分并列时均分正确率。区间按种子与同一基础题配对重抽 1,000 次，限于四个设计好的稀有组合。附表也保留了固定候选顺序的计分、全词表负对数概率和连续两次达到 70% 的达标词元数。','',
        '| 题面 | 两种参数分配 | 各自稀有准确率 | 差值与 95% 区间（百分点） |','|---|---|---:|---:|']
    for context,a,b,h,e,u,label in comparisons:
        def applies(row):
            return row['hint']==str(h) and row['endpoint']==str(e) and row['uniform_mapping']==str(u)
        values=[]
        for g in (a,b):
            rows=[r for r in outcomes if r['group']==g and applies(r) and r['stratum']=='rare']
            assert len(rows)==3,(g,h,e,u)
            values.append(100*np.mean([float(r['fractional_tie_accuracy']) for r in rows]))
        p=next(r for r in pn if r['first']==a and r['second']==b and applies(r) and r['freq']=='1' and r['metric']=='fractional_tie_accuracy')
        d,lo,hi=[100*float(p[k]) for k in ('mean','paired_seed_and_item_ci_low','paired_seed_and_item_ci_high')]
        out.append(f'| {context} | {label} | {values[0]:.2f}% / {values[1]:.2f}% | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] |')
    out.extend(['','预先规定的 L/M/N/P 顺序计分给出同一判断。完整两跳的真族、稳定随机分别为 24.61%、25.59%，全词表 NLL 为 1.465、1.484 nat。给终点并提供等族提示后，两组为 74.67%、19.95%，NLL 为 0.681、2.135 nat。完整两跳各组在预算内都未连续两次达到 70%。给终点加族提示的真族组在种子 29 用 532,800 个输入词元达到该标准，种子 17、43 在 592,000 词元预算内未达标。'])
    z=next(r for r in table('mapping_interaction.csv') if r['metric']=='fractional_tie_accuracy' and r['freq']=='1')
    d,lo,hi=[100*float(z[k]) for k in ('family_specific_minus_uniform_gain','paired_ci_low','paired_ci_high')]
    out.extend(['',f'四族统一使用同一张答案映射后，按真族分组相对随机分组的优势缩小了 {d:.2f} 个百分点，配对区间 [{lo:.2f}, {hi:.2f}]。真族改 Q/V 与等容量真族只改写回之间的三种子区间跨零。分开学习末端映射已足以在这个正参照上获得收益。','',
        '## 自动分组实际分出了什么','',
        '四个中心只用训练集拟合。下表在 4,096 道留出题上计算，族别和表名均由训练簇的多数类别预测。显式终点版本在独立的 train_oracle 前缀写回上拟合独立中心。各负载随机对照在每个频率档精确匹配各簇样本数。','',
        '| 路由输入 | 留出簇负载 | 同族同簇 | 异族同簇 | 由簇猜族 | 由簇猜第二张表 |','|---|---|---:|---:|---:|---:|'])
    for key,label in [('plain','原谱尾'),('sae','匹配接点 TopK16 SAE'),('plain_endpoint','显式终点的原谱尾')]:
        z=json.loads((root/'routers'/key/'heldout_router_audit.json').read_text())
        s=z['routing'];v=z['roles'];load='/'.join(map(str,s['expert_loads']))
        score=[s['fraction_same_expert_if_same_family'],s['fraction_same_expert_if_different_family'],
               v['rule_family']['heldout_accuracy_train_majority_per_cluster'],v['second_table']['heldout_accuracy_train_majority_per_cluster']]
        out.append('| '+' | '.join([label,load]+[f'{100*x:.2f}%' for x in score])+' |')
    ex=next(z for z in json.loads((root/'endpoint_interference.json').read_text()) if z['run']=='random_hint_endpoint_s17')['examples'][0]
    out.extend(['','## 一道可以区分两种映射的题','',f'测试题 test-{ex["base_id"]:05d} 的原题如下。',''])
    out+=['    '+line for line in ex['query'].splitlines()]
    out.extend(['','A 表把起点 0 送到 1，Z 表把 1 送到 1。正参照额外写明 end 1 family blue。A→Z 用第 1 族规则，终点 1 应答 L。种子 17 的真族专家答 L。随机专家与高频 A→W 共用参数，答出第 0 族把终点 1 映射成的 M。','',
        '## 一次高频更新能帮到哪些稀有组合','',
        '从每个已训练的共享模型复制参数与 AdamW 状态。四个常见组合各取八批，每批 32 道，只更新一次，然后测量 512 个稀有验证实例的全词表 NLL。负的“同族减异族”表示这次更新对同族稀有组合更有帮助。区间在四个固定家族内重抽源批次与目标实例。独立的零梯度动量步另存于原始记录。','',
        '| 题面 | 种子 | 同族变化（nat） | 异族变化（nat） | 配对差值与 95% 区间（nat） |','|---|---:|---:|---:|---:|'])
    for name,suf in [('完整两跳',''),('已给终点＋族提示','_hint_endpoint')]:
        for seed in (17,29,43):
            z=json.loads((root/f'transfer{suf}_s{seed}_at500/result.json').read_text());lo,hi=z['conditional_paired_ci']
            link=root/f'transfer{suf}_s{seed}_at500/per_example.npz'
            out.append(f"| {name} | [{seed}]({link}) | {z['same_family_delta_nll']:+.5f} | {z['other_family_delta_nll']:+.5f} | {z['same_minus_other_nll']:+.5f} [{lo:+.5f}, {hi:+.5f}] |")
    all_main=[json.loads((root/f'transfer_s{s}_at500/result.json').read_text()) for s in (17,29,43)]
    all_hint=[json.loads((root/f'transfer_hint_endpoint_s{s}_at500/result.json').read_text()) for s in (17,29,43)]
    across_zero=lambda runs:sum(v['conditional_paired_ci'][0]<=0<=v['conditional_paired_ci'][1] for v in runs)
    out.extend(['',f'完整两跳和给定终点的单步差值各有 {across_zero(all_main)}/3、{across_zero(all_hint)}/3 个区间跨零，两套面板都未检出同族优势。这个检验只覆盖第 500 步共享检查点上的一次更新，批量 32、学习率 0.0003。'])
    out.extend(['','## 对下一步训练的判断','',
        '给出终点时，理想分组的优势在不同映射间复现，统一映射使优势明显缩小，普通写回专家也足以学习这种区分。自动路由仍需要学到跨组合共享的映射。下一次路由比较可以沿用这个有分辨力的终点面板，同时用显式查表步骤监督单独恢复完整两跳的可学性。'])
    out.extend(['','[逐种子准确率、并列率、NLL、达标词元数与 GPU](results_by_seed.csv) · [逐种子配对差值](paired_by_seed.csv) · [三种子配对差值](paired_three_seeds.csv) · [改变映射的交互量](mapping_interaction.csv) · [逐题错误分布](endpoint_interference.json)',''])
    text='\n'.join(out)
    (root/'experts_summary.md').write_text(text)
    canonical=Path(__file__).resolve().parents[4]/'research/small-model-moe/main/experiments/03_spectral_attention_training/E01_two_hop_training/04_专家分组与长尾学习.md'
    canon=re.sub(r'\]\(([a-z_]+\.(?:csv|json))\)',lambda m:']('+str(root/m.group(1))+')',text)
    links='[研究问题](../../../problem_anchors/03_spectral_attention_training/anchor_cn.md) · [执行日志](../../../explore/1201_spectral_training/log.md) · [方案](protocol.md) · [总报告](summary_cn.md)'
    canonical.write_text(canon+'\n'+links+'\n')

if __name__=='__main__':write(ROOT)
