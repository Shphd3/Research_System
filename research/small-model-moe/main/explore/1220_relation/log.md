# 12 月 20 日　固定末段 KV 的关系题

[H14](../../problem_anchors/10_loop_mechanisms/H14_relation_loop/anchor_cn.md) · [E14 v1](../../experiments/10_loop_mechanisms/E14_relation_loop/protocol.md)

## 运行前

星宇要求 P0 直接检验，H1 和 H2 先审阅。目标是确认哪些关系任务可用于后续干预。观察到配色任务较弱，AI 预测与判据见方案第 3、10、15 节。按原生路径，无训练。资产核验全部通过。题面与统计独立测试已通过，不使用未见的模型输出修订题目。P0 范围内 A–G 按用户指定的小规模直接检验核对，数据、分母、真值、监督边界、对照、模型、预检、停止与证据路径一致。科学阈值是 AI 暂定。其他阶段不执行。

[输入核验](../../../../../.research/runtime/1220_relation/check.log) · [权重](../../../../../.research/runtime/1220_relation/weights.access.json) · [分词器](../../../../../.research/runtime/1220_relation/tok.access.json) · [八项测试](../../../../../.research/runtime/1220_relation/tests.log) · [冻结清单](../../../../../.research/runtime/1220_relation/freeze.sha256)

2026-12-20T15:29:59+00:00 冻结，仓库 3755fb33e3f7257e75ebf0a20ec0dc9c17ece9c1，增量源码以指纹为准。运行 bash Projects/small-model-moe/code/1220_relation/run_p0.sh /data/250010109/MoE_Router/experiments/1220_relation/v1 。

## 运行结果与复核

[结论](../../experiments/10_loop_mechanisms/E14_relation_loop/summary.md) · [分组、计数与复现](../../experiments/10_loop_mechanisms/E14_relation_loop/detailed.md) · [进程记录](../../../../../.research/runtime/1220_relation/run.log) · [独立复算](../../../../../.research/runtime/1220_relation/verify.log) · [输出指纹](../../../../../.research/runtime/1220_relation/results.sha256)

P0 已完成。两份配对权重均通过步数、模型、种子、宽度、读出和数值预检。12/12 格实测，0/12 达到准入门槛。H1 与 H2 为 NOT RUN。没有模型重跑。计分复核脚本首次因 NLL 单精度累加差异中断，修复复核脚本后与主统计一致。重启后核验冻结副本与全部原始输出，未重复提交，无本次远程作业。问题证据已回链 H14，后续等星宇审核。
