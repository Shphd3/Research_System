# 单头 Attention 与低频例外

## 2026-12-15　审核前

研究者要求先回到单头，说明任务和对照，审核后再推进。状态为 `DRAFT_NOT_EXECUTABLE`，`NOT RUN`。未生成实验样本，未实现训练分支，未启动作业。旧四卡授权不用于此稿。

[子问题](../../problem_anchors/12_attention_update_allocation/subanchors/12_02_single_head_anchor.md) · [E02 预测、对照与审核](../../experiments/12_attention_update_allocation/E02_single_head/protocol.md) · [审核图](../../../../../daily_research_reports/1215/single_head_review/comparison.svg)

AI 提议把起点分开。保护实验先对齐已经学过的模型。学习实验先对齐还没见过例外的模型。直接重训几种单头模型只能比较终点，难以区分这两种原因。具体假设见方案第 3 节。下一项是研究者审阅，未冻结，未授权执行。
## 2026-12-15　研究者批准前三阶段

原 O 单块审核稿由 [E02 执行方案](../../experiments/12_attention_update_allocation/E02_single_head/protocol.md) 取代。授权在单头模型上分别拆 Q、K、V、O，同时完成四套候选公共方向与 HXZ 归因。沿用会话指定的 5090 四卡 Reserved。本会话负责监控与核验。事前预测和分歧见方案第 3、4、15 节。结论未定。第四、五阶段未启动。执行根 [1215_single_head](../../../../../../MoE_Router/experiments/1215_single_head/)。

## 12 月 15 日 20 时 29 分　单头作业

北京时间。CPU 工程检查首次在导入 ONNX 时遇到 Protobuf 版本不兼容。按 E01 设置 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python。第二次通过。见[失败](../../../../../../MoE_Router/experiments/1215_single_head/engineering1.log)与[恢复检查](../../../../../../MoE_Router/experiments/1215_single_head/engineering2.log)。不计入科学对照。

- [冻结指纹](../../../../../../MoE_Router/experiments/1215_single_head/registered/approval.sha256) · [代码快照](../../../../../../MoE_Router/experiments/1215_single_head/registered/r1/code.sha256) · [预演](../../../../../../MoE_Router/experiments/1215_single_head/registered/r1/plan.txt)
- 检查最近 100 个本人任务，提交前活跃数为零。本次作业 `pt-oyuz6zhy`，[提交回执](../../../../../../MoE_Router/experiments/1215_single_head/acp_receipts/submit-shead1215-r1-20261215T122913Z.json)。首次状态 STARTING。

## 20 时 37 分　启动核验

`pt-oyuz6zhy` 于北京时间 20:37:03 开始运行。等待调度 467 秒。[设备清单](../../../../../../MoE_Router/experiments/1215_single_head/r1/devices.csv) 确认为四张 RTX 5090，32,607 MiB。PyTorch 2.8.0+cu128。[GPU 工程检查](../../../../../../MoE_Router/experiments/1215_single_head/r1/smoke.log)通过。工程预热 4 步、3,584 个有效目标，末步 NTP 为 1.80686。断点恢复重放通过。分解内积误差 3.90 × 10⁻¹⁶。此处不评价科学效果。

## 20 时 40 分　原方案止于开发

`pt-oyuz6zhy` 20:40:20 结束。平台与执行根 DONE 均通过。原开发四个世界，从 0.0003、0.001、0.003 选 0.001。例外准确率分别为 31.0%、23.8%、57.1%、59.5%，0/4 通过。所有确认世界未启用。四块共享步长均选 0.3。已复核 64 个开发保存点和事件。原梯度表显示各定义下 Z 额外损伤大，O 的 X 高于同秩随机。Z 占绝大部分坐标，不能据此认定语义。

[开发补充](../../experiments/12_attention_update_allocation/E02_single_head/dev_extension.md) 只补原四个世界的整块分支和延长混训诊断，保持 2.5% 例外占比。扩展方案在看到初版起点不足后决定，写完后先冻结。`ckpt_e02_onehead_dev_20261215_r1` 已通过 [资产检查](../../../../../assets/checks/2026-12-15_e02_single_head_r1.json)。如果掌握提高后冲突消失，优先解释学习过程。持续伤害若仍不足，不主张拆分有保护作用。

## 20 时 41 分　同世界补测与资格边界

[补测回执](../../../../../../MoE_Router/experiments/1215_single_head/acp_receipts/submit-shead1215-r2-20261215T124112Z.json) · [额外冻结指纹](../../../../../../MoE_Router/experiments/1215_single_head/registered/dev_extension.sha256) · [输入文件](../../../../../../MoE_Router/experiments/1215_single_head/inputs/resume.sha256)

作业 `pt-ohwvezhz` 在首轮结束、核对活跃任务为零后提交。额外三段混训均为 640 步。原起点和延长起点全部复用原四个开发编号，均不触及确认集。事后诊断补充同职业梯度两侧的长度占比，检查额外损伤大是否仅因覆盖更多能量。此补充不改变主比较。

## 20 时 57 分至 21 时 05 分　补测完成与复核

`pt-ohwvezhz` 北京时间 20:56:55 启动，20:59:03 成功结束。等待 939 秒。四张 5090 Reserved。设备、保存状态、重放证据和资产编号见[详细记录](../../experiments/12_attention_update_allocation/E02_single_head/detailed.md)。预热、混训和共享续训检查通过。每个起点 64 条续训分支，初始等价。未触及确认集。

[开发结果](../../experiments/12_attention_update_allocation/E02_single_head/summary.md) · [原起点图表](../../../../../daily_research_reports/1215/single_head_results/early/index.html) · [延长起点图表](../../../../../daily_research_reports/1215/single_head_results/long/index.html)

延长混训后起点 4/4 达标。预测中的同职业平均损伤仍在，K 均值最大，覆盖最广的是 O。所有共享平均损伤仍低于 0.01 nat。事后按起点三种措辞的正误核对，发现主要损伤集中在答错题。AI 建议下一轮优先区分学会和保持，暂缓直接部署。未运行后续分块训练。科学接受 Unknown。
