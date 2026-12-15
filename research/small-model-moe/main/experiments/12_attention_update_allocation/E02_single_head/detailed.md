# 单头投影更新与跨题干扰的实验记录

[子问题](../../../problem_anchors/12_attention_update_allocation/subanchors/12_02_single_head_anchor.md) · [冻结方案](protocol.md) · [事后开发补充](dev_extension.md) · [日期记录](../../../explore/1215_single_head/log.md) · [运行和复算](../../../../../../Projects/small-model-moe/code/1215_single_head/README.md)

## 范围与起点

每个世界 192 个镇职业组合，其中 42 个例外。四个独立开发世界为 2026121501 至 2026121504。预热只见常规。物品准确率为 100%，例外为 0%。三种训练措辞每条规则等权。常规为 150×3 个预测，例外为 42×3 个预测，第四种表达单列。每个模型每步 64 句，全词表 NTP 的分母为 896 个有效词元。

| 训练环节 | 步数 | 每个模型在该环节的有效预测目标 | 参数 |
|---|---:|---:|---|
| 常规预热 | 256 | 229,376 | 全部基础参数 |
| 原混训 | 640 | 573,440 | 全部基础参数 |
| 开发补充，额外混训 | 1,920 | 1,720,320 | 全部基础参数，延续 AdamW |
| 每条常规续训分支 | 128 | 114,688 | 第二层一个投影的增量 |

首轮对 3 个混训学习率独立重置优化器。按原判据选择 0.001。各投影从 0.03、0.1、0.3 中都选到 0.3。共享半步用 0.15，理想与随机分组用 0.6。门固定。每对专家同时写入并按 1/2 读取。单笔来源的直接作用相对共享为所重合的专家数除以 2。该匹配不保证轨迹或总参数改动相同。未进行按剩余参数个数配平的效率比较。

## 三种证据

1. **实际走一步。** 每条例外，固定来源镇和题数。强化其他镇的同职业常规规则，与在同一批镇强化其他职业相比。后者排除默认物品等于目标真值的职业，重复八次。所有更新均以整矩阵长度 0.001 实施。报告同职业带来的目标损失变化，减去换职业的平均变化。正数表示相对更伤害。该比较仍绑定了职业和默认物品。
2. **在同一状态下分解。** 对物品损失，按可干预位置求每句投影梯度，再平均三种表达。每块使用同一个整矩阵除数。H、X、Z 的三项加起来复原整块的一阶差。真实有限步变化单独报告。每个起点 4×42×4×(1+5×3)=10,752 行。4 个模型是独立单位。20 种位置与定义、3 种措辞、42 条规则均为重复测量。
3. **实际连续更新。** 冻结基座再读 8,192 句常规文本。整矩阵共享、共享半步、同职业互补分组与固定随机分组。Q、O 只在预测物品前的位置 11 接入。K、V 在职业出现后的位置 5 至 11 接入，两个端点均含。整句 NTP 可能在多个位置产生梯度。不能把物品位诊断直接外推成训练轨迹。没有单独训练 H、X 或 Z。

## 表格与算法

每个起点的 `one_step.csv` 列出等长更新的实测与一阶差。`one_step_rules.csv` 列规则明细。`decomposition.csv` 为四个世界等权结果，`world_parts.csv` 和 `rule_parts.csv` 可还原所有位置和定义。`directions.csv` 存零基编号和选入分数下界，`overlap.csv` 存选集交集个数。`start.csv`、`curves.csv` 与 `retention.csv` 依次为分叉点、全程曲线与终点配对。均保留未达标世界。

- `same`、`other`、`extra` 分别是同职业、换职业和两者差值的一阶估计。实际变化见整步的 `measured_` 列。`correct_sign` 比较两种差值符号。单位 nat。图乘 1,000。
- `source_share`、`target_share` 是两侧梯度平方和占比。H 占 768 个坐标，X 占 704，Z 占 7,744。三者和为 9,216。`same_matched_lengths` 是看过原开发结果后的补充量。同职业一阶变化除以两侧梯度平方占比乘积的平方根，再平均。它仍按目标整梯度长度加权。它不含换职业对照，不能替代主比较。
- `batch_mean`、`batch_sd` 在实际 128 批普通语句上，用同一冻结模型和物品位梯度计算未做长度归一的损伤系数。每题先跨批求均值和总体标准差。`batch_cov` 为分块与整体协方差，`variance_fraction` 是世界内跨题平均协方差除以平均总方差，再跨世界平均。标准差不可相加。
- `same_reword` 衡量例外本身换一种说法，训练一条对另两条的影响。`n_positive` 统计同职业减换职业大于零的世界数。`nominated` 沿用 7/8 条件，开发世界数不可能满足这个确认条件。`lo`、`hi` 为 10,000 次按世界重抽的描述分位，只有四个世界，不能代替确认。

## 执行与资产

执行根 [1215_single_head](../../../../../../../MoE_Router/experiments/1215_single_head/)。原程序和数据校验清单分别保存在 registered 及 inputs。依赖 E01 的 tiny、world、telemetry、synthetic、split 五个文件。运行时读取活动快照，HEADS=1。未加载外部模型或数据。按臂保留配置、权重或增量、优化器、随机状态与 tensorboard。每个世界的 warm/manifest.json 给出词表、文本流和实际曝光。

首轮 [pt-oyuz6zhy 证书](../../../../../../../MoE_Router/experiments/1215_single_head/acp_receipts/r1-certificate.md) · [实际设备](../../../../../../../MoE_Router/experiments/1215_single_head/r1/devices.csv) · [核验清单](../../../../../../../MoE_Router/experiments/1215_single_head/checked-r1.json) · [资产快照](../../../../../../assets/checks/2026-12-15_e02_single_head_r1.json)。四张 RTX 5090，运行 197 秒。首轮保留 `ckpt_e02_onehead_smoke_20261215_r1` 36 个工程状态和 `ckpt_e02_onehead_dev_20261215_r1` 64 个开发状态。首次 CPU 导入失败及兼容修复保留在日期记录。0/4 起点合格，原八个确认世界未运行。

补测 [pt-ohwvezhz 证书](../../../../../../../MoE_Router/experiments/1215_single_head/acp_receipts/r2-certificate.md) · [实际设备](../../../../../../../MoE_Router/experiments/1215_single_head/r2/devices.csv) · [核验清单](../../../../../../../MoE_Router/experiments/1215_single_head/checked-r2.json) · [资产快照](../../../../../../assets/checks/2026-12-15_e02_single_head_r2.json)。四张 RTX 5090，运行 128 秒。`ckpt_e02_onehead_smoke_20261215_r2` 18 个工程状态。`ckpt_e02_onehead_paired_20261215_r2` 包含 4 个混训续接状态和 128 个续训终点。新增 21,561,344 个有效训练目标，按实际分支累计，含重复输入。恢复与共享重放在所查指标上最大差为零。两个起点各 10,752 行梯度诊断，H+X+Z 对额外干扰的最大加和误差均小于 3 × 10⁻¹⁶ nat。

## 事后按起点评分复核

[结果](summary.md) · [表格](../../../../../../daily_research_reports/1215/single_head_results/README.md) · [分组复算](../../../../../../Projects/small-model-moe/code/1215_single_head/breakdown.py)

发现 K 的大幅单步差集中在少数题后，按起点是否答对回查。使用原有的 start.json、终点 result.json 和 warm/manifest.json 中的 rare 顺序。以世界、规则编号和投影连接整步与分块诊断。起点三种措辞均正确为 all，均错误为 none，其他为 some。这批数据没有 some。全错组在原起点有 96 题，延长后有 19 题。条件均值在组内按题加权，世界数另列。未依照终点表现过滤。

`start_rules.csv` 的 shared、half、random、split 是各分支第 128 步损失减起点。`start_groups.csv` 的 one_step 是实测同职业减换职业，n_changed 按三种措辞答对比例有变化的题数计。`start_parts.csv` 是同一分组的一阶分解。K 的极端三项占比先按 measured_extra 降序，取前三项之和除以全部正项之和。只描述这批样本。关于原本答错的题，不能从损失下降直接推出提前学会。
