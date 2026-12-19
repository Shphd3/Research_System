# 两个条件一起考时，物品词的位置和作用

[问题 08.06](../../../problem_anchors/08_common_tail_attention_overlap/subanchors/08_06_joint_roles_anchor.md) · [协议](protocol.md) · [详细核对](detailed.md) · [日志](../../../explore/1216_condition_loop/log.md)

## 目的

检查只考物品时的进步能否带到联合查表。12 个新世界、8 种处理和训练结束后的定点重放完成。研究者科学接受状态 Unknown。

## 结论

### 让问题中的物品词另行学习，联合双对率平均提高了 23.04 个百分点，但只有 3 个世界解好了任务。

![同一世界内看两条变化，按行比较不同副本](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/13_joint.svg)

看第二行。3 个世界很高，8 个低于 2%。12 个世界的中位数是 1.29%。只在物品词处另设 K 也没有超过同处另设 V 或相邻词另设 K 的可靠证据。[分母与原数](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/joint_roles.csv)

### 训练结束后，恢复第一轮传到末词的 V 比恢复 K 多答对了 17.09 个百分点，方向只在 7 个世界一致。

![把问题物品改回共用嵌入，再只给末词恢复指定消息](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/s21_paths.svg)

看右图。只恢复 K 是 3.79%，只恢复 V 是 20.88%。各世界 512 对问题。原生模型只有 3 个世界能正确回答至少半数换物品的题对。[逐世界记录](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/jointpath_paths.csv)

## 假设

- **H27** 独立训练提问物品的嵌入足以解决低频联合题。若只有少数世界学好，不能成立。绝对能力未过。
- **H28** 提问物品用独立 K 优于同大小的邻位 K 和同位 V。若其中一项追平，不能归于该处 K。未通过。
- **H29** 解决联合题的分法也能保留零曝光组合的双对率。若两组都没稳定学会，无法裁定。没有合格基础。
- **H30** 单物品题中第一轮恢复 V 比恢复 K 更有效。若方向不能稳定重复，机制判断受损。原检验和本次外推均不足。

## 分析

1. 做好了单字段题，仍可能不知道前文中的哪一条记录同时匹配两个条件。
2. 使用独立词表同时改变了优化路径和参数量。只改 K 也没有稳定带来改善。
3. [AI 判断] 下一步检验记录能否先读到自己的两个条件。用同样数量的无关词控制范围缩小的影响。
