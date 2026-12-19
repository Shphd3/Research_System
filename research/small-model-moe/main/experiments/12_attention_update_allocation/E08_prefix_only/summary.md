# 不给例外标签，怎样分配注意力的写入

[问题 12.08](../../../problem_anchors/12_attention_update_allocation/subanchors/12_08_prefix_only_anchor.md) · [协议](protocol.md) · [详细数据](detailed.md) · [日志](../../../explore/1216_condition_loop/log.md)

## 目的

用同样的组数和相同的句子，检验同职业在不同镇时是否应该使用不同的输出修正。四卡确认完成。以下是 AI 对受控任务的判读。

## 结论

### 给同一职业的十二个镇各留一组，比随机等分更早学会例外，也能更好保持。

![两条规则同题同起点，比较随机与同职业分开](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/27_group.svg)

每个世界 42 条例外，三种分法先平均。同职业分开的等待少 9.02、11.38 次。两次对照都是 12 个世界全部同向。每条要和同职业常规一起连续三次答对。未过记 65。[汇总](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/prefix_tests.csv)

### 保留同镇共同规律没有显示出额外的等待优势。

![按镇和同职业分开各自与其他分法的比较](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/23_prefix_tests.svg)

看两行同职分开减按镇。按镇分别晚 1.85 和 1.49 次。两个区间跨零。按镇内部，高响应八方向又比随机八方向早 7.76 和 7.02 次。[各组原数](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/prefix_worlds.csv)

### 和纯共享相比，按镇分配在轮换答案后没有通过整句质量检查。

![分到每个预测位置的加权损失变化](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/28_loss.svg)

限额为 0.01 nat/词。按镇高 0.03617。动词一项贡献 +0.04012，物品词贡献 −0.00371。所有世界均保留。[整句追查](loss_audit.md)

### 在三次随机分组中，同一个例外只遇到同职业旧句时比没有同职业组员时晚学会。

![固定题目，按实际同组成员再做比较](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/29_neighbors.svg)

309 条可比。原规则晚 16.49 次，轮换后晚 18.30 次。组里的其余职业也变了。这项事后观察促成 [E09](../E09_regular_write/protocol.md)，需单独改变某些句子的更新。[原始差](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/neighbors_tests.csv)

## 假设

- **H40** 按镇比纯共享保质提前。若整句超限，不能给出全面优势。
- **H41** 同职业分开比随机等分更快。若随机追平，这种先验用处有限。
- **H42** 同镇还需要相互共享。若逐职业打乱也一样好，这条解释受损。
- **H43** 常规高响应的方向更值得分开。若同维随机追平，优先降低方法复杂度。
- **H53** 只遇同职业旧句也会延迟。若同一道例外没有延迟，优先看例外之间的影响。

## 分析

1. 区分有效分配和知识类别。H41、H43 过，H42 没有通过。标签未提供，仍给定字段位置、物品位置和批次安排。
2. 区分响应大小与可复用性。把源句写回量调平后，换措辞的一步收益相差约 2.3%。H51 和 H52 的方向一致性不够。
3. 分清对照。H40 和 H50 未获跨版本支持。四种学习路由只覆盖两种输入和两档学习率。不能推断强路由的上限。
