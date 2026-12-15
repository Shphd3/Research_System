# E02 · 远端前提读取与因果可救性

**认识更新（AI 解读）。** 题族外选出的少量头能在两台模型中联合转移接近完整的前提翻转效应。0.6B 的 OV Top 30% 最能回放因果写入，也更偏向同距前提 token。把这个方向放大能提高原错题的平均金标对数赔率，2 倍时救回 2/23，同维随机救回 3/23。当前最能改变机制判断的下一项比较是，这些头写入的信息随后在哪一层或哪个 MLP 失效。

23 个有效错位中，0.6B 的 Type I／II／微弱响应为 13／7／3，2B 为 11／4／8。0.6B 触发 2A，2B 的谱恢复优势与同距角色分离未同向。90 条新自然轨迹中，49 个探针检出一处有远端约束依据的错误，尚无完整因果对照。自然步骤和边簇复用超过 91%，2-hop 超额新颖区间跨零，3-hop 仅两条路径。

[主报告](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round2_causal_circuit/round2_causal_report.md) · [案例手册](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round2_causal_circuit/round2_casebook.md) · [Anchor](../../../problem_anchors/02_long_range_reasoning/anchor_cn.md) · [Protocol](protocol.md) · [Detailed](detailed.md)
