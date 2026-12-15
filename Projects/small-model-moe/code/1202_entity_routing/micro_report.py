"""Readable Track 1 evidence record, rendered only from completed three-seed comparisons."""
import argparse
import json
from pathlib import Path
import pandas as pd

from micro_summary import OUT
from micro_model import ARMS


def maybe(file):
    try:
        return pd.read_csv(file)
    except (FileNotFoundError,pd.errors.EmptyDataError):
        return pd.DataFrame()


def one(df,**filters):
    if df.empty:return None
    for col,value in filters.items():
        df=df[df[col]==value]
    if df.empty:return None
    if len(df)!=1:raise ValueError(f"duplicate rows {filters}")
    return df.iloc[0]


def fmt(row,unit=100,dec=2):
    if row is None:return "待测"
    return f"{unit*row['mean']:.{dec}f} [{unit*row['lo']:.{dec}f}, {unit*row['hi']:.{dec}f}]"


def render(path):
    a=path/"analysis"
    met=maybe(a/"metrics.csv")
    if met.empty:return
    arms=[arm for arm in ARMS if arm in set(met.arm)]
    diff=maybe(a/"paired_arms.csv");route=maybe(a/"cross_shell_route_transfer.csv")
    dose=maybe(a/"threshold_by_seed.csv");phase=maybe(a/"phase_candidates_by_seed.csv")
    cache=maybe(a/"boundary_cache_geometry_ci.csv");leaves=maybe(a/"interleaf_qo_ci.csv")
    patch=maybe(a/"patch128_minus_random.csv")
    rows=["# 实体两跳检索微型模型实验记录","",f"已完成 {len(arms)}/10 组的全部三个种子，种子为 17、29、43。每个种子训练 1,000 步，依次使用相同的 32,000 个答案监督词元。表内为点估计和 1,000 次自举的 95% 区间。","",
          "## 新档案上的检索与长尾学习","","四选一、关键编辑双对和长距离均以该档的全部题目为分母。盲 16 选中族指不提供四个候选、让模型从 16 个答案词里挑一个，再核对其所属规则族。高频和稀有测试各有 1,024 题。","",
          "| 组别 | 高频四选一 % | 稀有四选一 % | 稀有盲 16 选中族 % | 稀有关键编辑双对 % | 稀有 +128 / +256 四选一 % | 验证达到 70% 的种子 |","|---|---|---|---|---|---|---|"]
    if {"G3","G4","G1"}.issubset(arms):
        def gap(baseline,key):
            return fmt(one(diff,arm="G4",baseline=baseline,group="rare",distance=0,metric=key),dec=3)
        rows[2:2]=[f"真实规则路由的正交 Q/O 专家 G4 相对末层真实规则专家 G3，稀有准确率差 {gap('G3','accuracy')} pp，关键编辑双对差 {gap('G3','key_both')} pp。与 Dense 比的稀有准确率差为 {gap('G1','accuracy')} pp。",""]
    if len(arms)==len(ARMS):
        rate=dose.first_step.notna().sum()
        best=max(pd.read_csv(path/f"{arm}_{s}"/"curves.csv").query('scope=="val" and group=="rare"').accuracy.max()
                 for arm in arms for s in (17,29,43))
        rows[4:4]=[f"在给定预算内，{rate}/30 个运行达到 70% 稀有验证准确率，所有观测中的最高值为 {100*best:.2f}%。数据效率倍数需要两组都越过同一门槛。",""]
        if not rate:
            rows[6:6]=["模型在完整题面上已能确定答案词族，学习门控也能把同族不同问法分在一起。关键事实交换后的双对表现显示，当前从头训练的模型仍难以取出正确属性。这个预算可以检验路由分组和参数正交，比较架构在已学会检索条件下的效率仍需另一项实验。",""]
    inventory=maybe(a/"audit_run_inventory.csv")
    if not inventory.empty:
        hw="、".join(f"{device} 共 {count} 个" for device,count in inventory.hardware.value_counts().items())
    for arm in arms:
        def get(metric="accuracy",group="rare",dist=0):
            return one(met,arm=arm,group=group,metric=metric,distance=dist)
        d=dose[dose.arm==arm];reach=int(d.first_step.notna().sum())
        rows.append(f"| {arm} | {fmt(get(group='high'))} | {fmt(get())} | {fmt(get('blind16_correct_rule_vocabulary'))} | {fmt(get('key_both'),dec=3)} | {fmt(get(dist=128))} / {fmt(get(dist=256))} | {reach}/3 |")
    rows+=["","| 同题同种子差值 | 稀有准确率差 pp | 稀有关键编辑双对差 pp |","|---|---|---|"]
    for treatment,baseline in [("G4","G1"),("G4","G2"),("G4","G3"),("G4","G4free"),("G4","G6oracle"),("G5gate","G6gate"),("G5cluster","G6cluster")]:
        if treatment not in arms or baseline not in arms:continue
        def delta(metric):return one(diff,arm=treatment,baseline=baseline,group="rare",distance=0,metric=metric)
        rows.append(f"| {treatment} 比 {baseline} | {fmt(delta('accuracy'),dec=3)} | {fmt(delta('key_both'),dec=3)} |")
    rows+=["","达到 70% 的词元数以 50 步为间隔观察，预算内未越线的组保留右删失。三个种子首次达到及连续两次达标的记录见 [阈值表](analysis/threshold_by_seed.csv)，组间效率倍数和每次自举的达标数见 [效率表](analysis/efficiency_vs_baseline.csv)。","",
           "## 稀有问法是否与同族高频问法分进同一叶","",
           "每个族分别统计高频和稀有测试题的四叶分配，取两个分布的内积得到任取两题落入同一叶的概率。异族对照平均其他三个族，两个概率之差衡量规则选择性。所有题都落进单叶时两项均为 100%，差为零。","",
           "| 组别 | 同族跨问法同叶 % | 异族跨问法同叶 % | 选择性 pp |","|---|---|---|---|"]
    if not route.empty:
        for arm in ["G4","G5gate","G5cluster","G6oracle","G6gate","G6cluster"]:
            if arm not in arms:continue
            base=route[route.baseline.isna()]
            row=[fmt(one(base,arm=arm,metric=x)) for x in ("same_family","different_family","selectivity")]
            rows.append("| "+arm+" | "+" | ".join(row)+" |")
        confusion=maybe(a/"route_confusion_train_aligned.csv")
        loads=maybe(a/"rare_high_load_by_seed.csv")
        if not confusion.empty and "G5gate" in arms:
            rows+=["","每个格子给出 256 道该族稀有题中最常选择的叶编号与所占比例。叶编号在同一种子内比较。有效叶数为四叶负载熵的指数，四叶等量使用时为 4。","",
                   "| 学习路由 | 种子 | 天气 | 路线 | 防护属性 | 权限 | 有效叶数 |","|---|---|---|---|---|---|---|"]
            for group in ["G5gate","G5cluster"]:
                cf=confusion[(confusion.arm==group)&(confusion.group=="rare")]
                for seed,sc in cf.groupby("seed"):
                    parts=[]
                    for f,frows in sc.groupby("family"):
                        best=frows.loc[frows.n.idxmax()]
                        parts.append(f"叶 {int(best.leaf)}，{100*best.n/frows.n.sum():.0f}%")
                    effective=one(loads,arm=group,seed=seed,frequency=1).effective_leaves
                    rows.append(f"| {group} | {seed} | "+" | ".join(parts)+f" | {effective:.2f} |")
            examples=maybe(a/"case_pairs_all_predictions.csv")
            if not examples.empty:
                bundle=examples[(examples.arm=="G5gate")&(examples.seed==43)&(examples.distance==0)]
                relevant=bundle[bundle.row_id.isin([126,706])&bundle.variant.isin(["orig","key_edit"])]
                if len(relevant)==4:
                    old=[one(relevant,row_id=i,variant="orig") for i in [126,706]]
                    new=[one(relevant,row_id=i,variant="key_edit") for i in [126,706]]
                    assert all(row.gold=="mist" for row in old) and all(row.gold=="rain" for row in new)
                    assert all(row.predicted=="rain" and row.route==old[0].route for row in old+new)
                    before=[100*json.loads(row.all4)["rain"] for row in old]
                    after=[100*json.loads(row.all4)["rain"] for row in new]
                    rows+=["",f"两道事先配对的测试题都问 Sean 工作地 Manila 的天气。常见问法为 “What weather does Sean face at work?”，稀有问法为 “Packing for Sean’s assigned municipality, which atmospheric outlook belongs on the itinerary?”。G5gate 种子 43 两题均选择叶 {int(old[0].route)}。原题金标都是 mist，两题均预测 rain，给 rain 的概率为 {before[0]:.2f}% / {before[1]:.2f}%。交换关键记录后两题金标都是 rain，模型继续预测 rain，概率为 {after[0]:.2f}% / {after[1]:.2f}%。行号为 test-00126、test-00706。"]
    rows+=["","## 缓存谱、层间分工与历史窗口","","L5 头一能量为实际键缓存第一奇异值平方占所有奇异值平方和的比例，先在固定文档内部测量，再对三个种子和四个文档族汇总。下表使用未中心化、排除第 0 个位置的矩阵。全程扫描指 75–975 步的 37 个窗口中心。联合窗口的判据与数值阈值见 [方法](method_cn.md)。","",
           "| 组别 | Step 75 头一能量 % | Step 575 头一能量 % | Step 1000 头一能量 % | Step 1000 能量有效秩 | 550–650 窗口有联合信号的种子 | 全程有联合信号的种子 |","|---|---|---|---|---|---|---|"]
    for arm in arms:
        q=cache[(cache.arm==arm)&(cache.op=="K")&(~cache.centered)] if not cache.empty else cache
        def s(step,m):return fmt(one(q,step=step,metric=m),unit=100 if m=="top1" else 1,dec=1)
        ph=phase[phase.arm==arm] if not phase.empty else phase
        window=[int((ph[ph.window==x].joint_count>0).sum()) if not ph.empty else 0 for x in ["reported 550-650","whole run"]]
        rows.append(f"| {arm} | {s(75,'top1')} | {s(575,'top1')} | {s(1000,'top1')} | {s(1000,'erank_energy')} | {window[0]}/3 | {window[1]}/3 |")
    if not leaves.empty and "G4free" in arms and "G4" in arms:
        rows+=["","最后一步的叶间重合在没有正交项和有正交项时分开记录。横向比较使用相同的种子、题目、初始权重和训练步数。随机独立十六维子空间的参照为 16/256。","",
               "| 叶子空间 | G4 有正则 | G4free 无正则 | 配对差 |","|---|---|---|---|"]
        for op in ["Q","O"]:
            cells=[fmt(one(leaves,arm=arm,step=1000,op=op,metric="overlap16"),unit=1,dec=5)
                   for arm in ["G4","G4free","G4 minus G4free"]]
            rows.append(f"| {op} | "+" | ".join(cells)+" |")
    if not patch.empty:
        rows+=["","## 哪一层的写入对关键证据敏感","",
               "128 道固定测试题覆盖四族和四种问法。表内量是关键交换相对精确同距无关交换带来的答案词对数赔率差，随后再减同层等范数随机方向带来的差。两方向取均值，单位 nat。G4 的单根、单叶各自替换，整层同时替换两路。","",
               "| 层 | G2 整层 | G4 整层 | G4 根 | G4 叶 |","|---|---|---|---|---|"]
        for l in range(6,10):
            cells=[fmt(one(patch,arm=arm,layer=l,branch=branch,metric="key_minus_ctrl"),unit=1,dec=4)
                   for arm,branch in [("G2","whole"),("G4","whole"),("G4","root"),("G4","leaf")]]
            rows.append("| L"+str(l)+" | "+" | ".join(cells)+" |")
    from micro_report_diagnostics import diagnostics
    rows+=diagnostics(path,arms,maybe,one,fmt)
    if not inventory.empty:
        rows+=["",f"各检查点的设备自报为 {hw}。每个运行有相同的 {int(inventory.prefix_tokens.iloc[0]):,} 个非填充输入词元。配对种子的训练行顺序哈希和设备名见运行清单。"]
    if (a/"verification.json").exists():
        audit=json.loads((a/"verification.json").read_text())
        rows+=["",f"重新读取全部 {audit['checkpoints']} 个模型文件并核对 SHA256。{audit['all_fp32_rows']:,} 个测试视图行在同一批上各做完整词表投影和独立四候选 FP32 点积，候选第一名发生 {audit['candidate_argmax_disagreements']} 次差异，最大四候选 logit 误差为 {audit['maximum_four_candidate_fp32_discrepancy']:.2e}。[完整核验记录](analysis/verification.json)"]
    rows+=["","[全部主指标](analysis/metrics.csv) · [配对差](analysis/paired_arms.csv) · [逐题案例概率](analysis/case_pairs_all_predictions.csv) · [每个种子的硬件、词元和哈希](analysis/audit_run_inventory.csv)"]
    rows+=["","[研究问题](/data/250010109/Research_System/research/small-model-moe/main/problem_anchors/03_spectral_attention_training/anchor_cn.md) · [事前预测和执行日志](/data/250010109/Research_System/research/small-model-moe/main/explore/1202_entity_routing/log.md) · [正式协议](/data/250010109/Research_System/research/small-model-moe/main/experiments/03_spectral_attention_training/E03_entity_routing/protocol.md)"]
    dest=path/"results_cn.md";tmp=dest.with_suffix(".partial");tmp.write_text("\n".join(rows)+"\n");tmp.replace(dest)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=OUT);render(p.parse_args().root)
