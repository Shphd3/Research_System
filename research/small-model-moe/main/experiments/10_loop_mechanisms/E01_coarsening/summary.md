# E01 · 远端语境和词面读出

[Anchor](../../../problem_anchors/10_loop_mechanisms/H01_coarsening/anchor_cn.md) · [Protocol](protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md) · [综合报告](../../../problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md)

## 实验判断

两个 Loop 的远端主题均在末轮改善。当前词面仍可读出，前一词读出没有可见的末轮回升。K1 的温度峰和注意力熵谷出现在不同轮。

## 实际比较

每模型类别探针拟合和留出各 256 篇，统一长度 128，固定倒数第二词位。八类均衡，K1 使用同一对的结尾，R4 统一一套结尾。标签置乱 8 次。DCLM 各取 192 个验证序列，21 个预定查询位，词身份线性头由拟合集常见词获得。归一化位置熵先对同词位的槽概率求和。主题与词面分别用对应面板，结论不依赖假设的阶段分割。

## 证据

[frozen_k1_review · H01_topic.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_k1_review/H01_topic.json) · [frozen_k1_review · H01_natural.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_k1_review/H01_natural.json) · [frozen_r4_review · H01_topic.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_r4_review/H01_topic.json) · [frozen_r4_review · H01_natural.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_r4_review/H01_natural.json)
