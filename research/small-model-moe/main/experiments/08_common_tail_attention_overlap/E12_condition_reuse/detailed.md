# 练习是否需要分部，以及同词不同角色的独立更新

[问题 08.04](../../../problem_anchors/08_common_tail_attention_overlap/subanchors/08_04_condition_reuse_anchor.md) · [冻结协议](protocol.md) · [路径复核](role_path.md) · [日期记录](../../../explore/1216_condition_loop/log.md) · [执行与资产清单](../../../explore/1216_condition_loop/executions.md) · [摘要](summary.md)

## 1. 两个独立比较

从 E11 的两种可能失败出发。共同训练内容没教会看分部，或者同一物品在提问和在记录里承担的功能不同。两套问题单独计分。二者的绝对分数不相减。

1. **联合题**。四种训练流共享评估表。原始 J 有四个不同的口令。另两种只改每遍 36,864 次常规练习中另一分部的两个口令。P 两条对角线各有一个口令，需要知道分部和物品。C 同物品的两行口令相同，忽略分部也能答。两种改法的正确答案、题目、词袋和顺序配对相同。其余常规题与 1,024 道低频题不改。Zero 则只把低频组合平移到已有组合上。训练和干扰记录都不出现这 32 格。物品边缘次数不变，练习的联合分布变了。
2. **四物品单条件题**。物品在四行各不相同。问题中的分部词可以忽略。I4 让同一个词共用嵌入。IU 把提问位置的物品词嵌入复制一份再单独训练。IR 是给同样大小的词表随机起点。IK 只在该处复制 K，IKshift 在邻位的 use 复制 K。两种 K 改法各增加 9,216 个参数，两种词表改法各增加 1,536 个参数。两个 K 对照匹配参数量，但固定词没有物品词的多样性。

联合题四种处理共同去除与任一训练流相同的表，物品单字段五种处理另做同题配对。问题第 37 位是物品，第 38 位是 use。位置从 0 开始。各自一套单头、宽 96 的共享块重复四轮。每模型 8,192 步，每步 64 问，每问前缀 45 词、一个有效答案目标。固定 524,288 个监督。第 1,025 步重新开始余弦学习率。第 4,096 步只有小面板。主要统计使用第 8,192 步。

## 2. 开发阶段与新增问题

[开发 pt-sjp3yka2](/data/250010109/MoE_Router/experiments/1216_condition_loop/e12/dev/release/r01/certificate.json) 给四个开发世界。IU 的常规物品双对率比 I4 高 79.51 点，4/4 正向。IK 只高 0.18 点，2/4 正向。这引出两个后续问题。

- [E14](../E14_joint_roles/protocol.md) 用新世界回到联合题，分开比较问题物品的嵌入、K 和 V。这个设计源于开发，不能把开发世界计作 E14 的独立确认。
- H30 固定 IU 末步权重。把提问用词换回记录词表，正常通路叫 B，换回后叫 A。在 A 上只让末词收到 B 首轮该物品的 K、V、二者或之后三轮的前文。遍历全部 8 个组合。开发 4 世界在 1,024 问中只恢复 V 的物品双对率 56.69%，只恢复 K 为 11.57%。全关 2.05%，全开 78.27%。判分按 512 对等权，最终两问的首选词必须都正确。这个观察只描述已训练好的模型如何调用消息。

[开发逐世界](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/repeat_dev_raw.csv) · [开发差](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/repeat_dev_estimates.csv) · [八种前向](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/isolated_dev_paths.csv)

## 3. 独立确认

[pt-lphqpnx9](/data/250010109/MoE_Router/experiments/1216_condition_loop/e12/confirm/release/r01/certificate.json) · [重新计分](../../../../../../Projects/small-model-moe/code/1216_condition_loop/score_transfer.py) · [配对检查](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/repeat_audits.csv) · [逐世界](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/p0_transfer.csv) · [差值](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/p0_estimates.csv) · [判据](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/p0_transfer_check.json)

共 108 次训练，世界 82001–82012。每个模型在 1,024、4,096、8,192 步各保存一次状态。末步常规联合题合计 73,720 对，低频联合题 49,152 对。四物品题分别 73,680、49,120 对。分母不齐来自去重。先在每世界内按题对平均，再给每个世界相同权重。下表为事前六差，按 12 个世界成对重抽 20,000 次。区间覆盖度 99.17%，仅描述波动。

| 预测与处理减参照 | 处理双对率 | 参照双对率 | 差，百分点 | 描述区间 | 正向世界 |
|---|---:|---:|---:|---:|---:|
| H7 需要分部 P 减可忽略分部 C | 9.80% | 8.71% | +1.09 | [−24.39, +28.99] | 6/12 |
| H8 未练减原始，换分部 | 3.07% | 30.18% | −27.10 | [−55.17, −6.22] | 3/12 |
| H8 未练减原始，换物品 | 0.34% | 21.79% | −21.45 | [−52.92, −0.66] | 1/12 |
| H9 词表复制 IU 减共享 I4 | 69.21% | 3.97% | +65.24 | [+33.28, +92.23] | 12/12 |
| H10 物品 K 减共享 | 1.71% | 3.97% | −2.26 | [−14.82, +5.62] | 5/12 |
| H10 物品 K 减邻词 K | 1.71% | 0.21% | +1.49 | [−0.14, +5.78] | 5/12 |

1. H7 的常规正确率达到 70% 的世界，P 和 C 各 1/12，J 有 3/12。P 低频分部双对也比 J 低 20.38 点。因此只能说两种新练习都不可靠。此处比较末步答题，未测 E10 设想的第三轮分部达标时间。
2. H8 的未练版本常规正确率只有 27.16%，原始为 49.62%。共同达到 70% 的世界为 0/12。挪走低频练习也改变了学好整个任务的概率。无法把两差全部归因于逐格记忆。用 E13 在能学会任务时另测。
3. H9 换成随机起点仍为 56.71%，12/12 高于共享。IU 比 I4 的均值差大，但 IU 有三个世界物品双对率低于 5%。新增一份提问词表同时提供固定角色线索与分离更新。额外容量、位置线索及梯度去耦没有完全分离。H10 的两个比较都没通过。K 在别的任务中仍可能起作用。

## 4. 角色改变后从哪里读到信息

[逐项重放](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/isolated_paths.csv) · [恢复检查](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/isolated_restored.csv) · [H30](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/isolated_check.json) · [程序](../../../../../../Projects/small-model-moe/code/1216_condition_loop/role_path.py)

12 世界每个用 64 张低频表、512 对。双对率以物品变化计。八种结果按接收端恢复的信息列出。

| 全关 | 只开 K | 只开 V | 首轮 K 和 V | 只开后三轮 | 后三轮加 K | 后三轮加 V | 全开 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6.10% | 10.73% | 55.27% | 69.27% | 5.89% | 10.87% | 55.31% | 69.38% |

V 减 K 为 +44.55 点，95% 描述区间 [+25.54, +62.60]。只有 9/12 同向，全开也仅 9/12 达到 50%。两道门槛分别要求 10/12。H30 保留为线索。首尾两端都逐题恢复，词表分差最大为 0，跨批首选差 0。不能根据末步 V 的干预推断训练中只分开 V 即可获得 IU 的效果。

## 5. 复核与边界

[训练拟合](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/repeat_fit_check.csv) · [配置与不同世界](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/repeat_snapshot_design.csv) · [训练过程](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/repeat_curve.csv) · [完整资产](../../../explore/1216_condition_loop/executions.md)

[AI 解释] 第一个需要解释的量是同一词被当作查询条件，或被当作候选记录时，模型能否分别学好。这里给定位置，不能证明能从自由文本自动识别角色。常规四物品、低频联合与 E11 的不同世界没有做跨组相减。例外规则的持续学习见另一个任务 E05–E07。
