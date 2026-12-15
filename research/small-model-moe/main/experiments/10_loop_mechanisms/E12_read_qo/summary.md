# E12 · Q/O 角色分工与重复算子

[Anchor](../../../problem_anchors/10_loop_mechanisms/H12_read_qo/anchor_cn.md) · [Protocol](protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md) · [综合报告](../../../problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md)

## 实验判断

K1 的第 9 轮语义 O 等范数替换仍增 0.0619 nat。重复转移规则在晚阶段两个动作未见时，共享 100%、分段 32.4%；规则不同时且覆盖充分，共享 17.4%、分段 100%。

## 实际比较

用 K1 正式端点并在晚轮交换早 Q 或语义 O。角色 RMSNorm、RoPE、温度、非语义支路均用原本实现。O 等范数对照通过最后投影形状的逐词向量范数。合成每种子/臂做 180 次 AdamW 更新，17,280 次转移监督、4,096 条八步自由滚动轨迹，整体 48 条训练轨迹。

## 证据

[frozen_k1_review · H02_H04_H11.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_k1_review/H02_H04_H11.json) · [transitions · H12_transition.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/transitions/H12_transition.json)
