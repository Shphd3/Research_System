# 历史位置该留在哪几轮？

[离线论文](index.html)已嵌入全部六张图。打开后可以在第二节切换全部目标、首位和后续位置。随附表只含聚合结果，未收录原始文章、训练数据和模型权重。AI 实验稿，研究判断待确认。

## 图

| 位置 | 高清预览 | 可编辑图 |
|---|---|---|
| 1 | [固定预算的四种方案](figures/policy.png) | [SVG](figures/policy.svg) |
| 2 | [移动压缩边界](figures/boundary.png) | [SVG](figures/boundary.svg) |
| 3 | [逐轮合并与 V 相似度](figures/layers.png) | [SVG](figures/layers.svg) |
| 4 | [V6 的两条读取路径](figures/architecture.png) | [SVG](figures/architecture.svg) |
| 5 | [训练目标数对齐的验证曲线](figures/loss.png) | [SVG](figures/loss.svg) |
| 6 | [融合权重和逐源删除](figures/sources.png) | [SVG](figures/sources.svg) |

## 数表

- [验证曲线](tables/train_eval.csv)、[重放误差](tables/archive_checks.csv)与[汇总](tables/summary.json)给出固定预算验证及主面板汇总。
- [四种配额](tables/policies.csv)分原题 original 与不相交题目 hold。down 代表优先保留浅层，up 保深层，flat 均分，mid 保中段。差值一律用 arm 减 reference。
- [六轮每种条件](tables/replay_methods.csv)、[几何](tables/replay_geometry.csv)、[两端之差](tables/replay_contrasts.csv)分 hrj 原始 Loop、loop 和 stack 两个宽 192 本地模型。KL 使用完整模型作参照。准确率为首选命中比例。
- [边界](tables/boundary_effects.csv)与[逐词曲线](tables/boundary_curve.csv)分 offset 0、1、4。position 是原题从 1 开始的绝对目标序号。三颗先在同篇配对，再按篇重采样。单种子的空区间栏表示未对该行计算。
- [原生配方对照](tables/native_panels.csv)的 native_stream 为原权重在 DCLM 上的自然续文，native_replay 为本地按作者配方重训后在 XSum 原题的结果。
- V6 的[干预损失](tables/probe_effects.csv)、[路由与门](tables/probe_readouts.csv)、[分段删除](tables/scope.csv)和[末轮 K、V 合并](tables/l9_results.csv)使用相同的 256 篇和 4,096 个目标。
- [训练频率原桶](tables/probe_frequency.csv)的 0 桶包括未知符号，unk 行表示其中的子集。[互斥分桶](tables/known_targets.csv)把未知符号从 0 桶移除，known 为已知词总计。编号 0 到 4 从高频到低频。文章数可能跨桶重复。
- [同词替换](tables/bank.csv)按接收句汇总。native_positive_fraction 是选对两个候选中目标词的比例。m_loss 是候选对数概率分差的减少。
