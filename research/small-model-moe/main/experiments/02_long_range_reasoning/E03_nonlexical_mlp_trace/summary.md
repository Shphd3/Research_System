# E03 · 去词面重合后的前提传递与下游救回

两个冻结模型的旧头都能传递一部分无重合翻转。R2 同口径的严格错题恢复为 0.6B 的 44.4% [27.9, 62.1]（14/30 道满足分母门槛）和 2B 的 83.9% [65.2, 106.1]（7/30）。新旧 Top-8 的 Jaccard 分别为 0 和 1/3。0.6B 的 OV 前 30% 相对随机方向的增量由原生读出的 +5.8 个百分点 [−9.2, 17.4] 变为同批高精度复核的 +10.5 [6.2, 15.8]，合格错题数也由 14 变为 10。

无重合错题的金标读出在 0.6B L25 Attention、2B L18 MLP 衰减最强。两者的定向干预都救回 0/30。历史 2B L19 Attention 在原 23 错位中救回 8 道，随机救回 2 道，配对优势为 26.1 个百分点 [9.5, 41.7]。30 道来自不同 OpenThoughts 原题的真实分支错误通过词干、双分词器距离和发布金标复核；相同批次与高精度读出下，自然错题均未达到 0.25 nat 的分母门槛。AI 建议继续冻结跨层诊断，暂缓架构训练。

[Anchor](../../../problem_anchors/02_long_range_reasoning/anchor_cn.md) · [Protocol](protocol.md) · [Detailed](detailed.md) · [实验日志](../../../explore/1130_long_range_reasoning/log.md#2026-12-01--round-3-无词面重合与跨层因果追踪) · [主报告](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round3_nonlexical_mlp_trace/round3_report.md) · [原文案例](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round3_nonlexical_mlp_trace/round3_casebook.md)
