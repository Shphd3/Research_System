# E02 · K/V 复用与原词支路

[Anchor](../../../problem_anchors/10_loop_mechanisms/H02_kv_factorial/anchor_cn.md) · [Protocol](protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md) · [综合报告](../../../problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md)

## 实验判断

R4 上一轮 K 的整体效应区间跨零，换 V 尾桶增损 0.190 nat。K1 第 9 轮关闭原词支路时尾桶增 0.562 nat，只替换另一序列原词 V 时增 0.572 nat。

## 实际比较

R4 因子式只改变最后一轮的 K、V 索引，其余输入及文档因果掩码沿用原模型。K1 增加直接供体 Value 对照，仅第 9 轮 raw SDPA 的 Value 换源，原 Query、Key、因果位置、门控保持。两组面板有效目标 4,031/3,685，最低频目标 74/45。

## 证据

[frozen_r4_review · H02_H04_H11.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_r4_review/H02_H04_H11.json) · [frozen_k1_review · H02_H04_H11.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_k1_review/H02_H04_H11.json) · [value_donor · H02_value_donor.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/value_donor/H02_value_donor.json)
