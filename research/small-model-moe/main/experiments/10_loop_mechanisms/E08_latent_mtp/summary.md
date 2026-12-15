# E08 · 多步预测信息和自由反馈

[Anchor](../../../problem_anchors/10_loop_mechanisms/H08_latent_mtp/anchor_cn.md) · [Protocol](protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md) · [综合报告](../../../problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md)

## 实验判断

原 K1 已训练两步头在同一词对内超越词对基线与置乱，CE 0.1402 对 0.1448/0.1436。合成证实连续状态在词面丢信息时有优势，真词条件的 100% 回到自由滚动约 77%。

## 实际比较

固定词对分类器只在独立拟合文档和训练侧常见词对拟合。测试 3746 个词位、136 个低频正例。K1 低频事件由训练频桶后两档定义，使用未见下一词时的训练两步头低频词表概率，比较词对内置乱。合成共享优化预算，区分并行、只加一轮、连续、词反馈、混合、可读原前缀。

## 证据

[future_probe_final · H08_fixed_pair.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/future_probe_final/H08_fixed_pair.json) · [synthetic_review · H08.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/synthetic_review/H08.json)
