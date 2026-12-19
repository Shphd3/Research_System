# 例外未知时怎样给注意力输出分配更新

[问题 12.08](../../../problem_anchors/12_attention_update_allocation/subanchors/12_08_prefix_only_anchor.md) · [主协议](protocol.md) · [共同错答复核](../E06_online_updates/coanswer.md) · [执行记录](../../../explore/1216_condition_loop/log.md) · [短版](summary.md)

## 1. 分开哪部分

例如，泥瓦匠通常领砖。有些镇要领别的工具。前文有镇和职业，答案还没有出现。共享模型的晚一层注意力先汇合上下文。记它在物品前一词读到的数为 `c`。接下来由矩阵 O 将这些数写回。所有组仍调用这次共享读取。

用预热后常规句上的平均平方响应，从 O 的奇异方向中选 8 个输入方向 V 和对应输出方向 U。此处 V 是投影基，和 Attention 里的值矩阵无关。每组额外保存 96 行 8 列的矩阵，初值为零。给第 e 组的输出增量为 `D_e Vᵀ c`。只让它写到 U 以外。按镇分组时，同一批常见输入可以在不同镇写入不同修正。12 组存 9,216 个数，约束后共 8,448 个自由度。

每次训练把指定位置的 O 梯度投到该块，从共享更新扣掉这部分，交给相应分支。其他位置、其他分块和其他层继续共享。Half 把这一部分一半留在共享 O，另一半交给分支。学习路由选两组，按权重混合输出修正，分支步长乘二以匹配均匀首步。不匹配非均匀分配下的有效步长。所有分支都是一般参数，不能先把这 8 个方向叫作 Common，也不能先把剩余方向叫作长尾。

## 2. 让几种解释给出不同预测

1. **步长**。纯共享 D16、D22、D28、D34 的常规步长分别为 0.16、0.22、0.28、0.34。主参照 D22 来自先前任务。若大步长已能保质追平，则不把分支列为首选。
2. **分组成员**。Town 按镇分。Col 每个职业各自打乱镇名，保障同职业不同镇一定分开。Rand 随机等分。Stack 把同职业尽量放在一起。每组容量都是 16 个条件。Col 与 Rand 都在同世界做三次分配，先求平均。TownRandom 仍按镇分，只改同维方向。Half 改共享比例。
3. **学习分配**。C 用第 11 位的注意力输出投影前状态。F 用前文镇和职业两个词的身份。各试主步长的一倍和十分之一。给定位置信息，使用线性路由选前两组，未针对本任务调参。只测这四组实现。
4. **镇的特殊性**。第一种规则每个镇的例外在物品表上有相同偏移。第二种只在同一职业的例外镇间轮换物品。保留旧题、各物品次数、训练次序、分组和权重初值。同一个世界作两次对照，独立单位仍为 12 个世界。
5. **错误类型**。H50 单独追踪同职业但目标不同的两道题。只看在三套随机分配间既有同组又有异组的题对。先按两种归属分别平均，再比较末三轮报同一非默认词和两题同时正确。每个时点单独计分，和连续三次通过的标准不同。

## 3. 预算和判定

每个世界 12 镇、16 职业、150 条常规、42 条例外。每轮 42 条例外各出现一次。每次后面跟三批各 13 句旧例。给定批次结构暴露了哪些时刻出现例外，所有处理共用。每句计 14 个词，229,376 个预热目标之后每臂续练 1,505,280 个有效目标。四种措辞中第四种留出。例外与同职业旧题连续三轮都对，记第三轮，最多练 64 次，未过记 65。每个世界先取 42 条均值。

H40 至 H43 在两种规则各做四个比较。正向须至少节省两次，至少 10 个世界同向，配对重抽 20,000 次的 99.375% 描述区间下限大于 0。末三轮稳定、末次例外与常规正确率都不得下降超过 1 个百分点。常规物品和 97.5/2.5 加权整句损失各自不得增加超过 0.01 nat。另核对反向。H50 另用共同错答协议，原规则和交换规则都须满足两个差的判据。

## 4. 执行核验

[平台回执](/data/250010109/MoE_Router/experiments/1216_condition_loop/e08/confirm/release/r01/certificate.json) · [程序快照](/data/250010109/MoE_Router/experiments/1216_condition_loop/e08/confirm/release/r01/) · [确认读数](/data/250010109/MoE_Router/experiments/1216_condition_loop/e08/confirm/r01/confirm/) · [汇总表](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/prefix_worlds.csv) · [导出对应关系](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/lineage.csv)

pt-2wtoo3io 于上海时间 09:36:25–09:50:27 在四张 RTX 5090 Reserved 完成。独立工程 7 份状态不计入结果。正式 12 个共同起点和 48 份中末状态。12 个世界 × 2 种规则 × 18 个处理，432 条续训轨迹。全部完成，不按结果选世界。两规则共用起点、训练顺序和随机分配。每世界 42 条里实际换了 31 至 39 条，仍符合单一偏移的镇数为 0 至 2。预热和后续状态、首选、条件组与词表重新核对。[样本与元信息](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/prefix_meta.csv) · [逐题](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/prefix_cells.csv) · [各轮](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/prefix_curves.csv)

## 5. 判读主比较

先看处理节省的等待，单位为次。区间为配对重抽世界的 99.375% 描述区间。每个版本内的四项比较共用输入，不能把假设数当成独立复制。[逐项数据](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/prefix_tests.csv)

| 假设与相减顺序 | 原规则 | 轮换答案 | 正向世界 | 同时过质量检查 |
|---|---:|---:|---:|---|
| H40 共享 D22 减按镇 | 19.63 [12.64, 27.33] | 21.94 [15.85, 27.28] | 12 / 12，12 / 12 | 原规则过。轮换后整句多 0.03617 nat |
| H41 随机减同职分开 | 9.02 [5.89, 12.31] | 11.38 [7.61, 15.52] | 12 / 12，12 / 12 | 两版通过 |
| H42 同职分开减按镇 | −1.85 [−4.55, 0.72] | −1.49 [−3.84, 0.73] | 4 / 12，5 / 12 | 两版质量过，等待未过 |
| H43 按镇随机方向减按镇高响应 | 7.76 [5.79, 9.94] | 7.02 [4.68, 9.86] | 12 / 12，12 / 12 | 两版通过 |

![两种规则的主对照，各世界差和区间](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/23_prefix_tests.svg)

H41 的原规则等待 37.24 到 28.22，末三轮稳定率 78.97% 到 96.56%。轮换后 39.45 到 28.07，73.15% 到 97.42%。常规物品准确率均为 100%。整句差分别为 −0.00065 与 +0.00245 nat。三套表 3×3 交叉比较，104/108 与 107/108 个差支持分开。这里仍只有 12 个独立世界。[九种配对](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/position8_assignments.csv)

## 6. 反例和代价

1. [整句检查](loss_audit.md)把第 32、64 轮重新装回计算。165,888 次物品首选与训练记录完全一致。交换规则第 64 轮按镇相对共享损失增加 0.036172 nat/词。留出句里第 10 词 collects 的加权贡献 +0.040119，物品位置 −0.003711。模板在训练里没见过 enters 和 collects 同时出现。其他三种措辞的差分别为 −0.00246、−0.00681、−0.00532。最大的世界为 2026123105，整句 0.5524 对 0.9996。12 个世界差的中位数 +0.000616，依次拿掉一个世界时均差为 −0.00119 到 +0.04047。保留全部，H40 跨版本失败。这里定位了哪个词造成差距，尚未解释为什么这一词会受影响。[完整复算](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/position8_replay.json) · [每词](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/position8_contributions.csv) · [逐个留出](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/position8_leaveout.csv)
2. 纯共享从 0.22 加到 0.28、0.34，稳定率下降。0.34 下两版旧题也降至约 92%。四个学习参照中，读字段的 F1 平均 38.52、36.69 次，末三轮 82.54%、88.29%。它比同职分开晚 10.30、8.62 次。学习路由激活两组，路由步长只试两档。Top-2 的非均匀分配会改变实际更新规模。[门与负载](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/prefix_gates.csv) · [探索比较](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/prefix_extras.csv)
3. 关掉分支会改变预测。按镇的轮换版本，例外首选从 98.02% 到 3.97%。常规从 100% 到 99.94%。错组时常规也跌到 83.11%。这表明模型调用了正确分支。该操作改变前向分布，不能反推每种知识储存在哪一组。[关闭与错组](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/prefix_ablation.csv)

## 7. 梯度与成员的三次追查

1. H50 对出现过同组、异组两种情况的同职业异答案例外作配对。原规则 524 对中 111 对可比，同报非默认词 19.58% 对 0.12%，双题都对 63.60% 对 79.45%。交换规则 115 对可比，同报非默认词 24.67% 对 0%，双题都对 60.32% 对 69.23%。后者改善 8.91 个百分点，区间 [−2.71, 21.12]，只有 6 个世界正向。H50 未得到跨版本支持。[题对](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/unmarked_tests.csv)
2. [H51 与 H52](source_match.md)回到预热起点。原规则的输入高响应、随机、仅换输入、把写入对齐后、另一份对齐后的留出物品损失下降分别为 47.41、8.14、7.34、46.30、47.49 毫 nat。轮换答案相应为 47.42、8.14、7.34、46.32、47.49。H51 相对差不足 10%，两个版本各 7 和 6 个世界正向。H52 旧题改变绝对值均较小，但仅各 8 个世界同向，首选改变为零。调平写入可令随机方向在这一次走出相似收益。不能据此认定长期相同，也不能以高响应定义语义公共性。[每种投影](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/equal_worlds.csv) · [预定判断](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/equal_tests.csv)
3. [事后 H53](old_collisions.md)在三套随机分组里固定同一道例外。原规则 309 条可比，只遇同职业旧句比同组没有同职业成员晚 16.49 次，95% 描述区间 [12.29, 20.95]。轮换后晚 18.30 次 [14.40, 22.17]。各 12 个世界同向。只遇同职业其他例外有 82 条可比，分别多等 1.62 与 2.10，两个区间跨零。题集不一样，不能直接拿两个差相减。新问题是能否固定完整分组，仅改变旧句写入。[三套映射](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/neighbors_assignments.csv) · [题内差](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/neighbors_matched.csv) · [世界](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/neighbors_worlds.csv) · [判定](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/neighbors_tests.csv) · [新协议 E09](../E09_regular_write/protocol.md)

## 8. 审核意见

AI 建议把“同职分开优于随机”的依据限定为已知字段、有限镇名和指定写入位置。H40 的质量门槛仍有效。纯共享 D22 与 Col 的轮换版本整句相差约 +0.0360 nat/词，同样不能当作全面取胜。任何按组保持现象还需正面面对简单查表。没有真实语料、任意上下文的自动识别、实测稀疏加速或强学习路由优胜证据。
