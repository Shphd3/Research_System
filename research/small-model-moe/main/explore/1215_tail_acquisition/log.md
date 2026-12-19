# 12 月 15 日　从预测受损到学会例外

研究者要判断共享 Attention 的更新会不会让长尾知识多学几次，以及具体拆哪里才有用。下表记录起草时的计划，执行进度见文末。初稿形成时两项均为 `DRAFT_NOT_EXECUTABLE`，训练、工程预演与新增科学测量均为 `NOT RUN`。流程编号属于问题 12，与 E02 内部的三个诊断阶段分开。

| 顺序 | 这一步要决定什么 | 问题与预测 | 拟议方案 |
|---|---|---|---|
| 一 | 插入同职业常规更新是否延迟学会 | [12.03 习得干扰](../../problem_anchors/12_attention_update_allocation/subanchors/12_03_acquisition_anchor.md) | [E03 同题配对](../../experiments/12_attention_update_allocation/E03_acquisition/protocol.md) |
| 二 | 隔离哪一部分更新能缩短这个延迟 | [12.04 定向拆分](../../problem_anchors/12_attention_update_allocation/subanchors/12_04_selective_updates_anchor.md) | [E04 位置和分组](../../experiments/12_attention_update_allocation/E04_selective_updates/protocol.md) |

## 起草前复核

研究者认可“学会相同知识需要多少次曝光”这个问题。依据是[单头 E02](../../experiments/12_attention_update_allocation/E02_single_head/summary.md)中原先答错的题贡献了较多损伤。这个分组发生在看到结果之后。难题的目标梯度本来就可能更大。较早的[四头 E01](../../experiments/12_attention_update_allocation/E01_attention_update/summary.md)还发现，把 X 分给专家可能连有益迁移一起削弱。

AI 建议从零次例外曝光的检查点配对。先对同一道题主动更换间隔中的常规内容，再改变梯度归属。若只有单步变化，没有减少学会所需的曝光，不将它列为训练收益。停止和继续规则各写在对应方案第 15 节。旧实验的八个确认世界继续封存。

## 这次要审的选择

1. 是否用留出措辞在三次相邻间隔结束时连续答对来定义学会。每题最多 64 次。一次见到目标句记一次。
2. 是否接受每轮只替换 39 条常规句中的 3 条，以及同职业与默认物品仍绑定的解释边界。
3. 是否把第二层 O 的 X 和 K 的 H 并列为主要候选，以共享、缩步、随机分组、随机方向和完整投影为对照，最后在多条例外共同训练时复核。

具体参数和判据均为 AI 提案，未得到科研裁定。复核了 E02 预热文件位置与生成器接口。尚无 E03、E04 执行程序、冻结指纹、任务号或结果。后续获准执行时，在此追加版本、运行记录和偏差。

## 第二轮审核　哪些结论可以带进下一轮

[阶段总结与交互审核页](../../../../../daily_research_reports/1215/acquisition_review/index.html)汇合下列证据和两处计分算例。E03、E04 的正式比较以本页上方链接的 v0.2 方案为准。此次只复核既有记录和修订文字，没有新增训练或实验测量。

| 认识 | 支持证据 | 推论止于何处 |
|---|---|---|
| 理想条件下，独立更新和分组步长可以缩短达标时间 | [V5 的 32 对复现](../../experiments/08_common_tail_attention_overlap/E08_v5_equations/summary.md)在 0.010 门槛下持续达标步数比为 30.29 倍。[固定字段检索](../../experiments/08_common_tail_attention_overlap/E07_natural_bridge/summary.md)改进共享步长后，拆 QK 相对优势从 1.76 倍缩至 1.11 倍 | 两项任务不同，不能把倍率当成架构本身的收益 |
| 损失变化与答对情况需要分别看 | [真实模型问答](../../experiments/08_common_tail_attention_overlap/E06_public_replay/summary.md)中，首词元损失改善，但严格整答率没有同步提高 | 不能由首词元损失推断达到相同质量所需的曝光数 |
| 选中常用特征不保证值得隔离 | [四头 O 的 X 对照](../../../../../daily_research_reports/1215/attention/tables/synthetic_results/paired.csv)的 o、ALL、equal、a0 行仅 1/4 个世界胜出。[单头梯度表](../../../../../daily_research_reports/1215/single_head_results/long/decomposition.csv)显示 O-X、K-H 与随机方向的梯度能量也不同 | 保留两处候选，同时查局部缩步、分组和能量 |
| 单头损伤明显的例外，在干预前已经有不少答错 | [逐题复核](../../../../../daily_research_reports/1215/single_head_results/long/start_rules.csv)显示原先答对的 149 题到终点仍答对，另 19 题也没有转对 | 未测从首次出现到学会的时间。难题可能本来就难，不能倒推因果 |

AI 建议保持先 E03 再 E04。新稿补入同一例句、三组间隔、更换条件、计分规则和停止条件。E04 新增一个反例说明 A 与 B 的差距缩小也可能来自 B 变差。数值门槛沿用 v0.1 提案，待研究者审核。

## 12 月 15 日 23 时 06 分　审核通过，按条件启动

研究者审核通过 v0.2，要求立即执行并回到研究目的汇报。上文的待审状态属于运行前历史。先按 [E03 `9、`15](../../experiments/12_attention_update_allocation/E03_acquisition/protocol.md) 固定选择与判定。若相近常规更新让例外学得更慢，且同起点回放支持干扰，才进入 [E04](../../experiments/12_attention_update_allocation/E04_selective_updates/protocol.md)。开发世界无法选出合格步长时，两阶段均止于 E03 校准。不能把校准结果当作独立确认。

[冻结清单](../../../../../../MoE_Router/experiments/1215_tail_acquisition/E03/registered/approval.sha256) · [代码快照](../../../../../../MoE_Router/experiments/1215_tail_acquisition/E03/registered/r1/code.sha256) · [资源预演](../../../../../../MoE_Router/experiments/1215_tail_acquisition/E03/registered/r1/plan.txt) · [输入核验](../../../../../assets/checks/2026-12-15_e03_input.json)。本对话监控，沿用研究者指定的四卡 5090 Reserved。主机只核验数据和人工权重的数学等价性，未训练。输出、损失和梯度最大归一误差约 1.12×10⁻⁷。

## 12 月 15 日 23 时 15 分　预演与配对训练

[提交回执](../../../../../../MoE_Router/experiments/1215_tail_acquisition/E03/acp_receipts/submit-acq3-1215-r1-20261215T150608Z.json)对应 `pt-3hxmwe4f`。23 时 13 分 37 秒启动。[四卡实物](../../../../../../MoE_Router/experiments/1215_tail_acquisition/E03/r1/devices.csv)与预演一致。基础镜像的默认环境由挂载依赖覆盖，实际为 torch 2.8.0+cu128、NumPy 1.24.4。与原模型等价性检查中，把带梯度的误差标量转成浮点数触发了一次提示，只用于读数。

[独立工程世界](../../../../../../MoE_Router/experiments/1215_tail_acquisition/E03/r1/smoke/2026121600/smoke.json)的 6 条轨迹通过起点、重放、恢复和训练记录检查。最大归一化误差 2.20×10⁻⁷。未计入开发。四个开发世界各自在一张卡上完成三个步长的逐题更新。

## 12 月 15 日 23 时 17 分　开发止步，复核已测的常规准确率

[选择文件](../../../../../../MoE_Router/experiments/1215_tail_acquisition/E03/r1/selection.json)显示三档均未入围。按第 9 节停在开发，不开放确认世界，不执行 E04，不改门槛。研究者批准的实验判定至此结束。[终态](../../../../../../MoE_Router/experiments/1215_tail_acquisition/E03/registered/r1/current.json)为 SUCCEEDED。

**AI 事后解释，以下只核对既有开发集评分构成。** 0.03、0.10 的 B 都在 168 题中全数达标，但旧规则正确率均为 94.079%。Ivy 题中，B 的旧题正确率为 140/150。误差规模很像同职业旧题的总数。竞争解释是平均损失分散到其他职业。使用[12.03](../../problem_anchors/12_attention_update_allocation/subanchors/12_03_acquisition_anchor.md)已有的 150 条常规题、三种训练措辞与留出措辞，在全部开发终点只读复核，按目标职业和其他职业分开。另核对错答是否变成目标例外物品。相同方向且其他职业保留支持局部替换，错误分散则削弱该解释。聚合值必须与原得分核对，有差异逐条披露。无新增规则、训练、步长选择、确认检验或结构干预。使用本地主机 CPU，禁用 GPU。

## 12 月 15 日 23 时 24 分　终点核验与认识更新

[正式总结](../../experiments/12_attention_update_allocation/E03_acquisition/summary.md) · [完整记录](../../experiments/12_attention_update_allocation/E03_acquisition/detailed.md) · [实测图解](../../../../../daily_research_reports/1215/acquisition_results/index.html) · [执行凭据](../../../../../../MoE_Router/experiments/1215_tail_acquisition/E03/acp_receipts/r1-certificate.md) · [读回](../../../../../../MoE_Router/experiments/1215_tail_acquisition/E03/checked-r1.json) · [输出资产](../../../../../assets/checks/2026-12-15_e03_verified.json)

四个开发世界共 1,512 条轨迹，全部完整。0.10 的 A 刚学完曾答对 122 题，其中 95 题在间隔结束时从未答对。前八轮同状态重放支持 A 比 B 更强的局部损伤。未达到可裁定曝光差的前提。

用全部开发终点复核原有的 150 条常规题。旧题两种措辞口径共 3,024 个聚合值与原结果一致。0.10 的 B 在期末把同职业常规留出题全部改答成目标例外物品。其他职业全答对。0.03 同样如此。事后联合计分的 0.10 下，A 有 20 题同时在最后三轮答对例外、期末答对该职业的全部常规留出题，B 和 C 为零。见[分类表](../../../../../daily_research_reports/1215/acquisition_results/guard_breakdown.csv)和[逐世界表](../../../../../daily_research_reports/1215/acquisition_results/joint.csv)。

**AI 的解释与建议**　撤掉常规训练既能减轻短期间隔损伤，也可能移除区分新旧答案所需的训练信号。先比较同样多的同职业句子在不同顺序下，何时能同时答对两类题。下一项比较尚未运行。既有结论不指定 O、K 或任何路由策略。
