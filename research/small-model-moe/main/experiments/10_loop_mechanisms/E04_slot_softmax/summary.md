# E04 · 全局槽竞争与两级归一化

[Anchor](../../../problem_anchors/10_loop_mechanisms/H04_slot_softmax/anchor_cn.md) · [Protocol](protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md) · [综合报告](../../../problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md)

## 实验判断

等式成立。等权槽使 K1 整体增损 0.0231 nat；原瓶颈减弱至 0.00093 nat，条件是外层使用原已学的动态槽偏置。合成中直接提供正确槽线索也能恢复。

## 实际比较

只重放第 9 轮六槽，K、V、Bias、归一化和剩余部分保持原生。显式全局式与局部 LSE 分解在相同分数上用 FP32 验证，在原 BF16 运算顺序复核数值相等。合成四槽每槽四条，独立随机位置，给正确槽线索的对照和固定权共享学习预算。

## 证据

[frozen_k1_review · natural_receipt.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_k1_review/natural_receipt.json) · [frozen_k1_review · H02_H04_H11.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_k1_review/H02_H04_H11.json) · [synthetic_review · H04.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/synthetic_review/H04.json)
