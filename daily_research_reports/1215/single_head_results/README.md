# 单头 Attention 干扰与拆分对照

[阶段判断](../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E02_single_head/summary.md) · [证据说明](../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E02_single_head/detailed.md) · [复算代码](../../../Projects/small-model-moe/code/1215_single_head/README.md)

四个开发世界，两次测量。每列对应同一组模型的一个阶段。例外比例固定为 2.5%。原混训起点未通过，右列属于开发补测，两列均不具备独立确认资格。

| 要检查什么 | 混训 640 步 | 混训 2,560 步 |
|---|---|---|
| 图与按投影切换的读数 | [离线页](early/index.html) | [离线页](long/index.html) |
| 同一刻度看干扰分布 | [分解图](early/hxz.svg) | [分解图](long/hxz.svg) |
| 各世界有多熟悉例外 | [起点](early/start.csv) | [起点](long/start.csv) |
| 整矩阵共享、半步、随机、理想 | [末步比较](early/retention.csv) | [末步比较](long/retention.csv) |
| 同一词元预算下的检查时刻 | [续训曲线](early/curves.csv) | [续训曲线](long/curves.csv) |
| 等长走一步之后，损失改变多少 | [汇总](early/one_step.csv) · [逐题](early/one_step_rules.csv) | [汇总](long/one_step.csv) · [逐题](long/one_step_rules.csv) |
| FEST 和随机各选了哪 8 对 | [序号](early/directions.csv) · [交集](early/overlap.csv) | [序号](long/directions.csv) · [交集](long/overlap.csv) |
| H、X、Z 传递的平均影响和批次波动 | [汇总](early/decomposition.csv) · [逐世界](early/world_parts.csv) | [汇总](long/decomposition.csv) · [逐世界](long/world_parts.csv) |
| 每条规则的同职业、换职业与分块贡献 | [明细](early/rule_parts.csv) | [明细](long/rule_parts.csv) |

图中每行共享同一整步长度。三块一阶贡献相加恢复整步预测。CSV 中实际损失和一阶预测均以 nat 为单位，图上乘 1,000。只有整块有真实干预结果。

## 起点答对与答错的题分别发生了什么

事后按三种措辞的起点正误分组。全对为 all，全错为 none。组内规则等权。终点比较各组相对同一起点的损失变化。分组不影响主指标。

| 复核对象 | 混训 640 步 | 混训 2,560 步 |
|---|---|---|
| 职业、物品、实际曝光、起点及四臂变化 | [逐题](early/start_rules.csv) | [逐题](long/start_rules.csv) |
| 单步冲突与 128 步后正误变化 | [分组](early/start_groups.csv) | [分组](long/start_groups.csv) |
| 每块矩阵在四种定义与随机下的 H、X、Z | [分解](early/start_parts.csv) | [分解](long/start_parts.csv) |
