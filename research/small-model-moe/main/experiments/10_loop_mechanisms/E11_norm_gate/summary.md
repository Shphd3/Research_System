# E11 · 幅度归一化与逐通道门

[Anchor](../../../problem_anchors/10_loop_mechanisms/H11_norm_gate/anchor_cn.md) · [Protocol](protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md) · [综合报告](../../../problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md)

## 实验判断

K1 门用开发均值替换仍有 +0.0043 nat。合成只有上下文指示可靠通道时门带来约 49 个百分点的准确率增益，真实幅度是目标时后归一化清除该幅度。

## 实际比较

K1 第 9 轮的同通道开发均值取，不读留出词标签。合成比较无归一化、逐 Value 前归一化和对池化结果后归一化。门使用当前二值上下文或常数零输入，同结构可训练。幅度任务的类标签由注意力池化集中度产生。

## 证据

[frozen_k1_review · H02_H04_H11.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_k1_review/H02_H04_H11.json) · [synthetic_review · H11.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/synthetic_review/H11.json)
