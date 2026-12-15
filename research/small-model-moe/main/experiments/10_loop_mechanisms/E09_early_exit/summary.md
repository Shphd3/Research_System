# E09 · 冻结早停的稳定与正确

[Anchor](../../../problem_anchors/10_loop_mechanisms/H09_early_exit/anchor_cn.md) · [Protocol](protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md) · [综合报告](../../../problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md)

## 实验判断

K1 中按余弦退出 456 个词，92 个本来可被后轮纠正。R4 对应 51/504。相同覆盖率下置信度少错过部分可纠正词，两个模型退出后 CE 都劣于全深度。

## 实际比较

用 K1 第 5 轮、R4 第 1 轮残差对真实末端词表头，使用两个独立数据分区。先用开发侧定阈值，再用测试集可见的分数排序作严格相同的 25/50% 预算比较。方向是退出减全深度，含 2000 次序列重抽样。

## 证据

[frozen_k1_review · H09_early_exit.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_k1_review/H09_early_exit.json) · [frozen_r4_review · H09_early_exit.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_r4_review/H09_early_exit.json)
