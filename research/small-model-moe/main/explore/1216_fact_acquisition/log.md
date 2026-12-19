# 12 月 16 日　真实文本中的事实习得

[子问题 12.10](../../problem_anchors/12_attention_update_allocation/subanchors/12_10_fact_acquisition_anchor.md) · [E10 方案](../../experiments/12_attention_update_allocation/E10_fact_acquisition/protocol.md) · [离线讲解](../../../../../daily_research_reports/1216/fact_acquisition/index.html)

## 11:45 上海时间　设计前判断

研究者要用具体自然语言解释 Common、Long-tail、理想与自主分发，并按相同质量比较数据效率。只要求设计。须等研究者审核以后再开始推进。`AI_PROPOSAL`，`NOT RUN`。不沿用 P0–P3 的运行授权。

- **承接。** [E09](../../experiments/12_attention_update_allocation/E09_regular_write/summary.md) 在人工给定条件的合成任务里看到少练几次和旧题受损可以并存。[真实短训](../../experiments/12_attention_update_allocation/E01_attention_update/summary.md)改善网页预测时也曾超过旧题保护线。[查表](../../experiments/08_common_tail_attention_overlap/E15_record_scope/summary.md)中答案就在前文。三者都没有回答去掉证据、只凭一次次阅读能否学会新事实。
- **仍有竞争解释。** 人工分组可能只多给了一张片名表。增加参数、改变实际步长、额外正则也可能有效。先把同样知道片名、负载相同的分法比较，再比较只看文本的路由。只按梯度夹角下结论会重复一步预测外推的错误。
- **拟议修正。** 以一条电影与导演的关系为单位。同一层的写入只改一部分。人工分发检验能否利用分配，自主分发检验是否靠普通文本学得出来。以完整导演名在两种新问法下连续答对为准。保留未达标和旧知识保护限制。
- **尚未核定。** 合格标题数量、起点能力、留出样本、预算、阈值与代码版本。没有选定确认题，没有载入权重，没有运行前向、训练、试跑或提交。研究者未认可具体参数或科学结论。

只读核对了 [旧例题](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/panel/panel.jsonl)、[旧输入清单](/data/250010109/MoE_Router/experiments/1215_attention_update_allocation/inputs/identity.sha256)、[原生 O 接口](../../../../../Projects/small-model-moe/code/1215_attention_update_allocation/qwen.py)和[原梯度实现](../../../../../Projects/small-model-moe/code/1216_condition_loop/e09model.py)。11:44 的七项 `check_assets.py --strict` 仅通过读取权限与目录探针。各 ID 见 E10 第 5 节。

## 12:01 上海时间　静态审核

核对了 8 节 Anchor、18 节 Protocol、电影原句与修订、每轮有效目标、双选负载和数据预算。讲解页在 320、390、1,120 像素宽度切换电影问法、分发、反馈符号和达标条件，另检查了脚本关闭时能否阅读。仅为文档和教学算例验收。

审核时增加两项复查。其一，同一道题交给只读其他电影的另一份模型。其二，若改写后失败，只把第一处姓名预测的路由换成本片原句的路由。第一项限制新增事实的归因，第二项区分调用困难与其他原因。两项只复用计划中的权重，均未执行。当前版本没有按自然频率分组。切勿把样本效率直接表述为长尾专属效果。

研究者待审的是实验定义和判据。无训练、无远程任务、无新数据集或模型状态。

## 12:41 上海　按研究者批准的原案推进

[Anchor](../../problem_anchors/12_attention_update_allocation/subanchors/12_10_fact_acquisition_anchor.md) 与 [Protocol](../../experiments/12_attention_update_allocation/E10_fact_acquisition/protocol.md) 已确认。执行范围含制表、工程、开发与独立确认，受原案顺序及停止条件约束。沿用第 3、10、13、15 节预测与处置。只有 Ideal 胜同表随机才能支持定向隔开。只有 G 胜普通、错配及两种共享且通过保持和未读对照，才考虑放大。未达标时先分清写入与改写。不得按成绩换片。

[七项访问检查](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/prepare/v01/inputs.json)通过。首次命令未选到指定 ID，已终止，复核用明确 ID 清单。Neon 评分函数交接 AN-EE685A9E36 连接超时，尚无 Google ID 或候选。原始数据不外发。

## 12:48 上海　工程与开发资格

[制表](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/prepare/v01) 完成。AI 按原句逐条盲核，5 条消歧或截断项按散列顺延，未见分数。新 ID `dataset_e10_artist_streams_v01_20261216` 已登记并严格查验。用 64 篇备用网页和两个旧例复刻 12 槽。先在同一节点第一张卡验证八臂、配对梯度、因果约束和恢复。仅通过后才在该作业内进入开发起点评分。确认分数保持封存。若开发旧题不足 12 道或任一组双错少于 8 道，保留证据并停止。

[启动计划](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/release/r01/plan.txt) · [回执](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/acp_receipts) · [代码](../../../../../Projects/small-model-moe/code/1216_fact_acquisition)。执行入口为 launch.sh smoke r01 dry、submit，作业内 run.py smoke、entry。工程与起点合计上限 20 分钟。

12:49　pt-ecieaayz 在 5090 读父资产时停止。检查了 1204 的无关历史分析输出，远端六个文件不可见，见 [r01](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/r01/checked.json)。该父项已在制表端查验。远端直接读取锁定的派生网页，只检查运行必需资产及真实文件 SHA256。模型、流和停止条件不变。新版本 smoke r02。

12:52　[pt-5nupvjs0](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/r02) 工程八臂通过，开发旧题起点 0/192。按第 13 节停止，不进入开发调参和确认。将按第 14 节复核逐题匹配，使用本地 CPU 原生模型对同一开发提示独立重放，不更新参数。保留“前 16 个生成词元任意处出现原答案”作为事后计数。它是对格式问题的宽松诊断，不能改变资格。若判分有误则修复后重验，若一致就保留原案失败。

## 13:01 上海　停止与独立复核

[研究结论](../../experiments/12_attention_update_allocation/E10_fact_acquisition/summary.md) · [实验明细](../../experiments/12_attention_update_allocation/E10_fact_acquisition/detailed.md) · [完整生成与复判](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/audit/r02/strings.csv) · [切换开发电影](../../../../../daily_research_reports/1216/fact_acquisition/entry/index.html)

首个远端任务在检查父资产时失败。[pt-ecieaayz](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/release/r01/certificate.json) 无模型读数。第二个任务 [pt-5nupvjs0](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/release/r02/certificate.json) 于 12:49:23–12:51:00 完成工程与开发起点评分。单节点四卡 RTX 5090 Reserved，实际在第 0 卡运行。`SUCCEEDED` 表示脚本结束。真实训练比较 `INELIGIBLE`。恢复和起点核验见 [执行记录](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/audit/r02/checked.json)。

旧题分母为空，未训练开发电影，未评分确认组。CPU 原生模型在相同 264 条开发提示上重放，全文一致。事后考察 16 个词元内任意位置，11 道出现登记答案。旧导演题零次。正式门槛未改。AI 判断优先在开发集校准姓名位置和保护题可用性。没有另开训练。研究者对下一版的决定未定。

协作任务 [AN-EE685A9E36](/data/250010109/Research_System/.research/runtime/astra-neon/AN-EE685A9E36/handoff.md) 返回超时，项目按标题复查没有 Google 会话。没有外部补丁可验收或落地。计分和复核由当前会话独立完成。
