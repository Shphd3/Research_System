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
