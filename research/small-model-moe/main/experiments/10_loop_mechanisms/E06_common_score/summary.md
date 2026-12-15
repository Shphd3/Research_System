# E06 · 公共分差对实际预测的作用

[Anchor](../../../problem_anchors/10_loop_mechanisms/H06_common_score/anchor_cn.md) · [Protocol](protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md) · [综合报告](../../../problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md)

## 实验判断

R4 真实尾事实的去公共结果区间跨零。对冻结模板的长间距检索，该干预使答案优势下降 0.275 nat，同时证据权重下降。局部读数随任务变化，普遍压制假设缺乏支持。

## 实际比较

每头未中心化证据 Key 基秩 8，拟合和评估分开。定义本记录公共分差为正确证据均分减干扰证据均分，与 E01 的干扰减证据定义符号相反。用同秩 Haar 随机基，在每个查询匹配因果历史游标上的分数改变量范数。答案使用整串及逐词均值两个口径。

## 证据

[evidence_r4 · metrics.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/evidence_r4/metrics.json) · [evidence_k1_passage · metrics.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/evidence_k1_passage/metrics.json) · [evidence_r4_copy · metrics.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/evidence_r4_copy/metrics.json)
