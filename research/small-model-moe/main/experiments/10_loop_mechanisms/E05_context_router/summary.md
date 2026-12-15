# E05 · 历史上下文进入路由的条件

[Anchor](../../../problem_anchors/10_loop_mechanisms/H05_context_router/anchor_cn.md) · [Protocol](protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md) · [综合报告](../../../problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md)

## 实验判断

典型条件下支持增量信息假设。残差缺历史时，合成真/错配/零输入的路由正确率为 100.0%/25.0%/25.4%。完整复制条件三组都为 100%。真实 A1 第 1,000 步置零第 9 轮锚词历史增损 0.0179 nat，95% 区间 [0.0051, 0.0337]，Top-4 重合 76.6%。同后缀供体增损 0.0075 nat，区间跨零。

## 实际比较

K1 A0 正式端点比较远端不同而 24 词后缀相同的 64 对验证前缀。A1 + 真历史在 1,000 步读取已写盘 checkpoint，重放第 6–9 轮路由上下文置零和供体替换，在锚词再比较等数量的无交集专家。两前缀独立，专家输入保持不变。合成固定专家、同样样本和更新，三种残差信息量独立评估。

## 证据

[frozen_k1_review · H05_prefix.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_k1_review/H05_prefix.json) · [a1_route · d3_router_intervention.csv](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/a1_route/d3_router_intervention.csv) · [synthetic_review · H05.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/synthetic_review/H05.json)
