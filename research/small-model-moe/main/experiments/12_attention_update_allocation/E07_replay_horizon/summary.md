# 同样的旧句怎样分批，才有利于学习例外

[问题 12.07](../../../problem_anchors/12_attention_update_allocation/subanchors/12_07_replay_horizon_anchor.md) · [协议](protocol.md) · [复核](detailed.md) · [日志](../../../explore/1216_condition_loop/log.md)

## 目的

在共享模型上判断改变旧句出现次序，能否让模型少看几次例外就掌握。确认和重放完成。研究者科学接受 Unknown。

## 结论

### 每批放一句相关旧例，比三句集中在一批平均早 10.00 次达标。

![相同三十九句和三个批次，按观察上限分开看差值](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/09_horizon.svg)

右侧为正。分散比第一批和第三批集中两种安排的均值早。256 次为主比较，10/12 世界同向。每臂有 504 条。分散后 290 条曾通过，289 条最后三轮都通过。提前整批没有预期的优势。[数字](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/horizon_long.csv)

### 在相同权重上只改一轮分批，下一次练完例外的正确率高 8.37 个百分点。

![不同历史与同一训练状态重放的比较](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/s16_order_pulse.svg)

看右侧。每世界在六个时点各测 42 条，不重复计算样本量。12/12 同向。旧句分批也改变了背景句搭配。[逐次对照](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/horizon_times.csv)

## 假设

- **H21** 提前整批比推后早至少两次。若区间上限不足两次，预测受损。观察上限为 1.54 次。
- **H22** 分散比集中早至少两次。若优势来自损害保持，撤回收益判断。观察通过。
- **H23** 同状态改一轮分批，下一次例外练后正确率高至少五点。若只在长期历史中有差，单轮解释受损。观察通过。

## 分析

1. 一轮固定一条例外、三条同职业旧句和三十六句背景。每个模型副本独立学习一条例外。
2. 若用同一状态求完所有句子的梯度，重排后总和相同。实际三批间有更新。分散让后两条旧句在不同的状态上产生更新。
3. [AI 判断] 先把分散安排纳入共享基线。联合训练时需重测，不预设同一节省幅度。
