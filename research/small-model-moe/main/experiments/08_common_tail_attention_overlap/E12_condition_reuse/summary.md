# 同一物品词在问题与记录中的作用

[问题 08.04](../../../problem_anchors/08_common_tail_attention_overlap/subanchors/08_04_condition_reuse_anchor.md) · [协议](protocol.md) · [详细核对](detailed.md) · [记录](../../../explore/1216_condition_loop/log.md)

## 目的

判断普通模型读物品的困难，能否通过改变常规练习或分开同词的两次使用来缓解。四世界开发、十二世界独立确认及冻结复核完成。研究者科学接受状态 Unknown。

## 结论

### 单独考物品时，让提问词表独立更新使双对率从 3.97% 升到 69.21%。

![同样的四物品题，五种参数组织](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/12_roles.svg)

第一、二行比较复制同一初值的处理。两问都答对才计。12 个世界全为正，三个处理世界仍低于 5%。物品 K 独立更新为 1.71%。[逐世界](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/p0_transfer.csv)

### 调整常规练习后，两种方案都只有一个世界学好了联合题。

![四组的常规题能力](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/s26_ready.svg)

第二、三列是两种改写训练。另计低频分部双对差 +1.09 点，6/12 正向。常规题各 1/12 达到 70%。未练格版本 0/12，原始训练 3/12。[能力与配对检查](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/p0_transfer_check.json)

### 恢复问题词表给出的 V 平均比恢复 K 有用，但只在九个世界占优。

![全关、只还原一种信息以及全恢复](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/s21_paths.svg)

看左侧。只恢复 V 比 K 多 44.55 点。全开双对率 ≥50% 也只有 9/12。未通过 H30 的两项 10/12 门槛。[逐问复核](detailed.md)

## 假设

- **H7** 强迫常规题使用分部，能帮助低频题。若不要求使用分部的训练更好，预测受损。当前常规题基础不足。
- **H8** 不练这 32 格也能答。若常规成功而未练失败，跨格复用受限。当前未练版本的常规题也失败。
- **H9** 同词分角色更新有益。若只换随机起点才有益，独立更新的解释受损。当前同起点已改善。
- **H10** 单独分开提问物品的 K 即可改善。若分开邻词效果相同，就没有物品特异性。目前缺证据。
- **H30** 第一次接收问题物品时，V 比 K 更能单独恢复物品判断。若只还原 K 就能恢复，预测受损。当前不够稳定。

## 分析

1. 固定 524,288 次答案监督。分开词表多 1,536 个参数，分开 K 多 9,216 个。新增参数的个数无法独自解释排序。
2. 把低频样本挪给常规格后，常规题本身也解不好。此时无法单独定位低频泛化。
3. [AI 建议] 在[E14 的联合题](../E14_joint_roles/protocol.md)同时比较嵌入和 K、V 的训练效果。在[E13](../E13_first_read/protocol.md)改变第一轮的可见内容，识别角色和分开更新各自都要有对照。
