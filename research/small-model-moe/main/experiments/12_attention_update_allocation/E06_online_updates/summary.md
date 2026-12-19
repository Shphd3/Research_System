# 哪些例外可以共同更新一组注意力参数

[问题 12.06](../../../problem_anchors/12_attention_update_allocation/subanchors/12_06_online_updates_anchor.md) · [协议](protocol.md) · [一步审计](pair_audit.md) · [详细复核](detailed.md) · [日志](../../../explore/1216_condition_loop/log.md)

## 目的

在所有例外一起训练时，判断分配第二层注意力输出的一部分更新，能否缩短掌握时间，同时保住常规题和整句预测。开发和独立确认完成。研究者科学接受 Unknown。

## 结论

### 同职业例外各用不同组，比集中到少数组平均早 4.87 次达标。

![同一组数和负载，改变哪些例外一起更新](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/06_allocation.svg)

看集中与分开。两者都先从读过的文本识别例外。等待从 28.37 次到 23.49 次，末三轮联合通过率从 51.79% 到 98.02%。各 504 条，世界配对 11/12 提前。随机同负载是 23.94 次和 88.29%。[逐世界数据](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/online_online.csv)

### 去掉例外标记，直接按镇分配也比完全共享早 14.96 次达标。

![不给标记的分配与用过标记的对照](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/07_information.svg)

共享 51.24 次，无标记按镇 36.28 次。末三轮联合通过率从 52.78% 到 89.09%。12/12 世界提前。整句平均损失高 0.00077 nat，满足事前限额。仍知道镇和要预测物品的位置。[比较](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/online_tests.csv)

### 异答案的同职业规则之间，末步的一次更新只在 6 个世界从平均帮助转为损伤。

![一次只动共享输出的指定部分，直接重算另一题损失](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/08_interactions.svg)

正值表示另一题损失下降。12 世界末步均值仍是 +0.741 毫 nat。固定全共享模型，局部比较没有复现长期训练的排序。[同状态核查](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/pair_check.json)

### 事后检查里，同组的异答案题分开后，末三轮两题都对的比例从 28.78% 升到 96.72%。

![原先同组，分开后是否只是两种不同的错答](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/19_same_job.svg)

573 对同职业、答案不同的题中，集中时确实同组的有 291 对。两题同报一个非默认词的比例从 68.15% 到 0.77%。其他组员也在变。先看过一对例子才检验，不能作为独立确认。[逐世界](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/same_worlds.csv) · [协议](coanswer.md)

## 假设

- **H11** 同职业分散能更早掌握。若等负载集中不慢，预测受损。通过。
- **H12** 同镇分组额外有益。若打散镇名更好，预测受损。未通过。
- **H13** 有历史标记时，按镇分组能超过共享。若终点损伤超限，撤回。通过。
- **H14** 不用标记也有效。若去掉标记后优势消失，预测受损。通过。
- **H19** 同职业异答案的一步影响从帮转伤。若末次仍平均有益，预测受损。未通过。
- **H20** 末步模拟分开比集中更有益。若均值接近零或反向，预测受损。未通过。

- **H49** 原先同组的两题分开后会更少报同一非默认词，也会更常都正确。若只是错法变多，后半项不成立。观察支持，两组同时变化的训练条件仍需分离。

## 分析

1. 只有预测物品前的第二层 O 写入被部分分组。Q、K、V、前馈及其他更新仍共享。一次训练不需要穷举专家。
2. 相同负载下，更换组员就会改变训练结果。直接压低默认词只要 22.89 次，但末三轮稳定率仅 67.46%。不能只看首次等待。
3. [AI 判断] 不给例外标记更接近实际需求。原任务里每镇有固定规律。转入 [E08](../E08_prefix_only/protocol.md) 分开检验镇内关系、同职业分开和步长。
