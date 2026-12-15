# E01 的证据与复算

[问题 07](../../../problem_anchors/07_frozen_context_kv/anchor_cn.md) · [回填的 Protocol](protocol.md) · [Summary](summary.md) · [预测和执行时间线](../../../explore/1212_representation_geometry/log.md) · [完整逐图报告](../../../explore/1212_representation_geometry/2026-12-12_句内相似性与具体事实读取.md)

本页用索引保留已有详细记录。跑前预测以前次日志为准。首次观察只读原模型，看到层间分界后追加等长复算和异常位置复核，看到位置排序与输出分离后追加换人、换物的比较。未把这些复核列作事前假设。

| 对应问题 | 实际比较与分母 | 可复核证据 |
|---|---|---|
| 表征几何 | 384 篇各取 8 个对齐位置。相邻 H 和层增量分开，V 另做等长与去极值。L14 与 L15 的转折随幅度处理而变。 | [CKA 逐格表](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/cka.csv) · [能量复核](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/energy.json) |
| 句界 | 8,853 组同距比较，按文章重抽。中层 V 相对深层 +0.00132，95% 区间 [−0.00196, 0.00479]。旋转后 K 不支持一致的中层峰值。 | [层段与区间](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/summary.json) |
| 同题换事实 | 4,096 条模板提示加固定例 32 条。分别变更相关和无关柜色。原词与用途两版开放词表成对正确为 631、525，各 1,024 对。 | [原题](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/fixed_story.json) · [逐层差异](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/query.csv) · [答案](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/answers.csv) |
| 同一前文换问题 | 两个人、两个物品，按各故事四种配色、两个题对，分开比位置、两色、四色和全词表。两色换人从 882 降至 854，同人换物从 493 降至 254，各 1,024 对。另留 58 个等长故事复核。 | [分母与区间](/data/250010109/MoE_Router/experiments/1213_representation_pair_review/summary.csv) · [逐对记录](/data/250010109/MoE_Router/experiments/1213_representation_pair_review/pairs.csv) · [题对图](../../../explore/1212_representation_geometry/figures/question_contrasts.svg) |

#### 样本、模型与边界

[输入散列](/data/250010109/MoE_Router/experiments/1212_representation_geometry/inputs/manifest.json) · [BF16 原生前向回执](/data/250010109/MoE_Router/experiments/1212_representation_geometry/full/receipt.json) · [首次运行校验表](/data/250010109/MoE_Router/experiments/1212_representation_geometry/SHA256SUMS) · [换问题复核回执](/data/250010109/MoE_Router/experiments/1213_representation_pair_review/receipt.json) · [代码及逐图来源](../../../../../../Projects/small-model-moe/code/1212_representation_geometry/README.md)

原生前向接入记录器后与未接入的分数核对通过。故事中姓名匹配、句式和词序仍可帮助找答案。AI 把这里的作用限定为提出候选，无法由相似性和排序单独决定合并。后续比较改用 FP32 与另一批 128 个故事。[E02 事前规则](../E02_qkv_interchange/protocol.md)
