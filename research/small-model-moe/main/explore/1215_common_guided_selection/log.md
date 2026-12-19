# 12 月 15 日　公共判断能否帮助筛选低频证据

目标是判断哪一步值得交给下一轮，再决定是否研究专家分配。

[问题 08.02](../../problem_anchors/08_common_tail_attention_overlap/subanchors/08_02_common_guided_selection_anchor.md) · [E10 实验方案](../../experiments/08_common_tail_attention_overlap/E10_common_guided_selection/protocol.md)

## 方案草拟

研究者要求把 H1、H2、H3 写成可检查的 Protocol。v0.1 只做设计。实现、工程预演、训练、确认和新增模型测量均为 NOT RUN。

[旧口令实验](../1210_frozen_context_kv/2026-12-10_冻结模型的逐层表征与语境检索.md#L43)中，正确组与自行选组的结果差距很大。两种旧读法的候选预算还不同。AI 建议主比较固定为四选二、二选一，使用相邻两轮的分数。频率来自直接查询计数。训练和跨轮干预分别排查练习量与信息传递。具体预测、失败条件及后续取舍以 E10 第 3、10、15 节为准。

初稿待审的是配对任务是否足以代表 Common 复用、第三轮到第四轮的干预能否隔离分部，以及最小有用差异。未把旧数据当作此次确认集。

## 运行前登记

研究者确认方案并授权推进。沿用 [E10 冻结预测和反例](../../experiments/08_common_tail_attention_overlap/E10_common_guided_selection/protocol.md#L40)，不以开发集增益方向筛选。工程预演先核验逐题真值、末位损失、四选二和重放。开发先跑两个普通训练世界。常规原生证据命中须各达 50%，常规答案须各达 70%。未过只查基本能力，不开独立确认。过关才补齐配对和满足资格的确认。

沿用 b32f60b892 的单头块和初始化。保留旧口令问题结构，改用计数可核验的自造训练流。未加载旧权重。输入 ID 为 `data_e10_selection_dev_20261215_v01`。单卡 H100 Reserved 串行。由本会话独占[执行目录](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10)的监测。提交前保存各阶段版本和对应回执。

### 工程预验

[CPU 第一次检查](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/checks/cpu01.log)在手算题的预期行号处中止。第一题 F 留下第 1、4 条，末轮分数分别为 1、2，应选第 4 条。原程序误填第 1 条。两者均为不命中。只修正测试断言，重验相同工程种子。尚未读开发结果。

[第二次 CPU 检查](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/checks/cpu02/smoke.json)四臂各 8 步。恢复后最后四步逐步相同。缓存重算与直接遮盖通过。工程样例的 4,096 项干预接口输出有限。准备在单卡 Reserved 上重验。只有远端预演通过才进入普通组开发。输入检查见[快照](../../../../../assets/checks/2026-12-15_e10_dev_input.json)。[执行包](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r01/release/dev/code.sha256)。

### 单卡提交

[r01 创建回执](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r01/acp_receipts/submit-cgs1215-dev-r01-20261215T151525Z.json)为 CREATE_FAILED。成员剩余 GPU 配额为 0，未创建任务。核实占用任务完成，r01 没有活跃作业。r02 使用相同执行包摘要与同一规格。

单卡开发作业 [pt-ko4j7kc4 提交回执](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/acp_receipts/submit-cgs1215-dev-r02-20261215T151621Z.json)。独立确认由开发门槛控制，不随此次提交自动启动。

### 开发基础门槛

[远端预演](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/smoke/smoke.json)通过。U 两个开发世界均完成 1,024 步，均未过[常规题门槛](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/dev.json)。停止配对训练和确认。开发读数只用于定位原因。

### 事后诊断的事前说明

AI 建议只读取已有开发终点，不更新权重，不产生确认题。如果只是不会处理新问法，原训练题或将留出表改回训练搭配后应大幅恢复。如果主要会复述表里的词，最高概率答案应大多来自表中，但固定记录只换分部或物品时很少跟着改对。用同表换分部、同表换物品和恢复训练措辞区分。原始预测与手工遮盖分开。实际训练样本与新表分别统计。复算若不能复现远端常规答案，先检查加载和精度。本项仅描述两次开发训练。

补充一个事后对称复算。用已保存第四轮分数，只给出正确物品。若只缺物品区分，同一物品在两个分部之间仍应能按问题选对。若分部也无法区分，正确率将接近一半。该项不改变模型，不重算口令预测，不进入正式判据。先从记录和原始分数独立复算 G、F、O。

### 本轮收束

[实测小结](../../experiments/08_common_tail_attention_overlap/E10_common_guided_selection/summary.md) · [证据、限制与复查](../../experiments/08_common_tail_attention_overlap/E10_common_guided_selection/detailed.md) · [切换实测口令题](../../../../../daily_research_reports/1215/common_selection/index.html) · [执行证书](/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10/r02/certificate.json)。

已按门槛停止。用原始候选独立复算，两种筛选和给对分部的逐题结果一致。开发模型找到所有候选，但换问题时很少改答案。按条件检索这一步仍待解决。没有进行新一轮训练或调整正式阈值。AI 建议及适用范围见实测小结。研究者判断待定。
