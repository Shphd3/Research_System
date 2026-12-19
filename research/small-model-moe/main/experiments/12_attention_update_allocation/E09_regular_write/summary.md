# 同职业分开与停止常规写入的区别

[问题 12.09](../../../problem_anchors/12_attention_update_allocation/subanchors/12_09_regular_write_anchor.md) · [主协议](protocol.md) · [数字、限制与复算](detailed.md) · [日志](../../../explore/1216_condition_loop/log.md)

## 目的

上一批模型中，例外和同职业旧题同组时要多练十几次。这次保留原分组。只阻止其中一些旧题改动条件分支，检验等待能否缩短。以下为 AI 对独立训练和异常复查的判读。

## 结论

### 同组同批停掉相同数量的旧句写入，停同职业没有稳定地比停其他职业更快。

![受影响题的训练曝光比较](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/30_matched.svg)

每套规则 12 个新世界，648 个题与分组表组合。停同职业后，分别早 0.11 和 2.79 次。两版各有 9 个世界同向，两个区间都跨零。停掉的梯度量不同。[匹配准则和读数](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/write_matching.csv)

### 随机分组下，让所有预热见过的条件停写分支，例外反而晚了约 4.6 次达标。

![按预热记录和按正确概率停写](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/31_stop.svg)

例外与同职业旧题一起连续三次答对才过关。未过记 65。正确物品概率到九成才停也没有可靠收益。[逐世界结果](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/write_worlds.csv)

### 同职业各镇分开依旧早 9.70 和 7.72 次达标，交换规则下旧题损失却超限。

![分组和停写相对随机等分的等待和旧题损失差](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/40_tradeoff.svg)

对照为同容量随机等分。两版都是 12/12 世界更早。交换版常规物品损失多 0.0165 nat，超过预设 0.01。[旧题代价](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/s51_stop_price.svg) · [方向与质量](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/write_tests.csv)

### 一个曾在 33 道例外上达标的模型，在第 46 轮把新旧题全部答错。

![第一次曾经过关的曲线无法表示后期退化](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/36_failure.svg)

旧题 150 道，例外 42 道。终点恢复为 97 和 6 道。672 条配对轨迹有 38 条曾在某一轮末旧题低于五成，其中 19 条来自同一世界。[所有轨迹](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/health_worlds.csv)

### 在四个已知异常的损失突升步，只更新共享参数就复现了几乎全部损害。

![重放同一步，单改条件分支、单改共享参数和两者一起修改](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/37_step.svg)

只动 D 时四次旧题答对数都不变。原路重放的 7,056 步与当时损失一致。四例不能估计发生率。[事后核对](step_replay.md) · [重放验证](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/step_verified.csv)

### 只用物品词的梯度，两例复现了失准，另两例仍能把所有旧题答对。

![固定分支，把 14 个词按物品词和其余词分两份](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/38_source.svg)

另外两例中，单独使用预测职业词或 depot 的梯度足以让旧物品题全错。这是回看事故时的局部干预。[预测位置](word_replay.md) · [逐位置](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/step_tokens.csv)

## 假设

- **H54** 停同职业写入比停其他写入更早掌握。若无稳定差异，收窄特定冲突的解释。
- **H55** 让预热已见条件停写能保质提前。若更慢，不继续这种停写。
- **H56** 正确概率达到九成时停写能保质提前。若伤及正在巩固的例外，不推荐。
- **H57** 同职业分开在新世界仍保质提前。若旧题损失超限，不能推荐部署。
- **H58** 同职业分开后，已见条件停写的好处会减小。若两种分组没有稳定差，不能把两项收益归给同一过程。
- **H61** 分支当步更新足以重现八成损失增加。若共享单独足够而分支不能，先查共享参数。
- **H62** 只用物品梯度就足以重现四例中各八成损害。若其他词足以单独触发失准，要保留整句检查。H61、H62 是看到异常后的判断。

## 分析

1. 同职业分开改变哪些例子能共同训练一组条件参数。停写直接移去一部分训练反馈。二者不能互相替代。
2. 一步复算只定位失准发生时的直接改动。共享和分支之前共同训练，仍可能互相影响。按职业分开也没有隔离整句的损失。
3. 下一次先用独立开发世界核对两边共享参数的稳定步长。再与同样调过步长和句序的强共享模型比较。只有通过保持和质量检查，才谈推广。
