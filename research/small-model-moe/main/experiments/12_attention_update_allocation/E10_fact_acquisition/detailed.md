# 电影导演习得实验的起点复核与停止记录

[短版](summary.md) · [Anchor](../../../problem_anchors/12_attention_update_allocation/subanchors/12_10_fact_acquisition_anchor.md) · [冻结 Protocol](protocol.md) · [日志](../../../explore/1216_fact_acquisition/log.md) · [讲解页](../../../../../../daily_research_reports/1216/fact_acquisition/entry/index.html)

## 1. 哪一项决定了停止

第 13 节把旧题起点至少 12 条已会列为开发条件。用原始 Qwen3-0.6B-Base 测 `common_fit` 的 192 道闭卷旧题，0 道合格。起点正确集合为空。保持率分母为零。两组 12 部开发电影均为两问全错，满足每组至少 8 条。旧题一项失败已足够停止。[资格记录](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/r02/entry/eligibility.json)

| 证据 | 范围和分母 | 状态 | 可得判断 |
|---|---|---|---|
| 数据制表 | 24 开发、96 确认 | 已锁角色 | 只确认材料可用 |
| 工程检查 | 两个旧例构造 12 槽，八臂各四步 | 通过 | 接口、计数、恢复和梯度核验 |
| 真实起点 | 192 旧题，24 部 × 3 种提示 | 开发不合格 | 旧题资格与格式诊断 |
| 开发调参 | 0/96 条轨迹 | NOT RUN | 没有任何入选步长 |
| 独立确认 | 0/64 条轨迹，确认旧题也未评分 | NOT RUN | H1–H3 均未知 |

两轮连续掌握要求同一电影的两问在前后两轮都答出导演全名。组内取比例，组间等权。达到 25% 时还须两轮都通过旧题与网页保护。每轮 2,048 个有效训练目标。两臂都能达标才能计算参照量除以处理量。这里没有可比较训练轨迹。不得填 0%、1 倍或“超过 65,536”。最后一种写法仅适用于已跑满仍不达标的轨迹。额外八步、未读对照、换路、配对区间与逐一删组均未执行。

## 2. 复核一次实际回答

开发电影 Career 的[原句及修订](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/prepare/v01/facts.jsonl)写明电影年份 1959、导演 Joseph Anthony。只给闭卷提问 `Who directed the 1959 film Career?` 和下一行 `Answer:`。基础模型生成 ` The 1959 film "Career" was directed by **John Ford`。第 1 个词元是 The。第 13 个才说完 by。全名不匹配。

1. **计分。** 起点不加载专家修正。逐条独立上下文，全词表贪心生成并存满 16 个词元供核验。正式判分只认开头的完整登记答案和紧随的截止符。保留名字内部句点。未遇截止符仍算失败。全批输出均未以对应完整答案开头。因此对内部句点的具体处理不改变本次结果。旧答案本身最长 8 个词元。旧题中 54 条在窗口内未见所列标点、换行或 EOS，这个粗计数未排除缩写句点。B 问 24 条均无截止符。
2. **独立复现。** 远端 Torch 2.8.0+cu128、Transformers 5.3.0、FP32，原生分组查询注意力，显式因果掩码和缓存。另用 CPU Torch 2.3.0a0、Transformers 4.53.3 原生 `generate`，重新按模板构造输入，不使用远端模型代码。264 条字符串逐字相同。独立匹配程序按字符串长度扫描。逐条判定全同。[远端回答](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/r02/entry) · [CPU 逐词重放](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/audit/r02/native.jsonl) · [逐题判分](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/audit/r02/strings.csv)
3. **事后诊断。** 取消开头和截止要求，只看原答案在 16 个生成词元中是否完整出现。全旧题 11/192，正文规范化子串与词边界匹配计数相同。问法 A、B 和原句前缀各 0/24。题库 `possible_answers` 另算，严格仍为 0/192，任意处为 14/192。多出三条包括音乐流派、影片类型和另一位编剧。比如 Roger Avary 与 Quentin Tarantino 同在一道题的候选集中。该口径同时改变了答案集合及匹配位置，不能当作已会旧题。对新片和旧导演题，它也没有找到姓名。[分项统计](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/audit/r02/breakdown.csv)
4. **风险与竞争解释。** 题目跨作者、类型、编剧、导演。题名歧义、不同作品版本、回复窗口和答案形式均可影响读数。旧题平均答案负对数似然为 4.51588 nat/词元，先在事实内再在事实间平均。远端浮点累加收到非确定性提示，末位可能有差异。旧题资格只依赖字符串。只有起点损失，不能计算损伤。两批电影来自固定次序，不能据此推断模型对其他影片或语言的表现。
5. **事后位置诊断。** 24 个 A 问中 15 个首词元为 John，只有 1 个首词元符合对应登记姓名。24 个 B 问均先写 The。8、9、5 部分别在第 13、14、15 个生成词元说完 directed by，余 2 部到窗口末尾仍未说完。固定表只在第一次合法位置生效。人名对齐是待验证的中间环节。调高下词概率或让回答变短都可能改变评分。不能用冻结起点预测训练后仍会复述。[词位证据](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/audit/r02/positions.csv)

## 3. 数据与分发

[用户审核稿](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/prepare/v01/approved.md) · [冻结摘要](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/prepare/v01/frozen.sha256) · [七项父输入](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/prepare/v01/inputs.json) · [实际流摘要](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/prepare/v01/streams.sha256)

- 校验 PopQA 的 ID 顺序、维基快照 SHA256、旧面板、分词器和原始分词视图。1,999 个导演条目。按固定散列选择，排除旧页、重复导演和交叉提及。初选中 1 条消歧片段、4 条句末缩写截断。AI 逐句盲核后剔除，原次序顺延。未安排第二位独立人工标注者。120 条入选，557 条作为后备未进入 120 条交叉审核。其他原因按优先级互斥计数。[去留](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/prepare/v01/exclusions.csv) · [盲核](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/prepare/v01/review.csv) · [计数](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/prepare/v01/screen_counts.json)
- 为十组各预留 1,152 篇网页。每个样本最多 64 个有效预测，第一步新句占用的网页位置丢弃。720 个计划批次每批均为 1,024 个有效目标，实际排程用到 9,728 个不同网页 ID。两套评分各 256 篇。按文档 ID、完整正文散列和实际 65 个词元排重。单词标题与年份一起匹配。抽查了短词同形样本。无法穷尽隐式提及。此处仅为排程，正式参与更新的新片为零。[角色](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/prepare/v01/roles.json) · [网页审计](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/prepare/v01/web.csv) · [独立重数](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/audit/r02/checked.json)
- 仅开发两组计算查表分发。冻结第 19 层 O 输入投影的八维向量。对每组 10,395 个完美匹配重新枚举。两组都取到总余弦最大值。选中 12 对平均余弦 0.98932，其余 120 对 0.97655。差异部分来自主动选大值。三种表每位专家每组 6 次。每次双选各 0.5，重叠取两份权重的点积。Ideal、Rnd、Same 平均依次为 0、0.14583、0.5。开发原句及 A、B 每片各命中一次，旧题无误中。未进行正式训练流的路由回放。[12 对](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/audit/r02/matched.csv) · [全部组合](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/audit/r02/routing.csv)
- 以上是按表安排的调用。没有采集真实训练后每次写回。不能从相似度推出更新冲突，也不能把人工表视为性能上限。

## 4. 工程训练与执行谱系

| 作业 | 平台状态 | 实际执行 | 证据 |
|---|---|---|---|
| pt-ecieaayz | FAILED | 未加载模型。远端缺少 1204 父资产中 6 个无关历史文件。保留失败 | [证书](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/release/r01/certificate.json) · [检查](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/r01/checked.json) |
| pt-5nupvjs0 | SUCCEEDED | 派生资产及实际输入 SHA256 通过。工程检查后只读开发起点。判为不合格 | [证书](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/release/r02/certificate.json) · [设备](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/r02/devices.csv) · [完整输出](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/r02) |

准备端核验了完整父项。r02 远端直接读取已登记的 E10 视图，未更换任何文档或权重。单节点四卡 RTX 5090 Reserved，只有 GPU 0 执行。运行内起止为 UTC 04:49:23 至 04:51:00。耗时含模型加载。不能换算为方法吞吐。峰值已分配显存 5,658,995,712 字节，限工程检查。

1. 两个旧例加槽位标识，独立 64 篇备用网页。四步为 12 句加网页、纯网页、再重复这一结构。原生 28 层，16 查询头，8 KV 头，各头 128 维。冻结全部主干。D 训练 O 增量，S 共享小修正，三种表各四个专家，L、P、G 再学路由矩阵。FP32 AdamW。工程主步长和适用路由步长均为 0.0001。每臂 4,096 个有效目标，另按恢复点重放末 2,048 个。不能把这些复制例的更新计入真实电影训练。
2. [前向核验](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/r02/preflight.json) 八臂零修正时与原生前向的最大 logits 差和平均交叉熵差均为零。更换未来姓名及交换样本次序，已见词位路由保持一致。投影幂等相对残差 3.42×10⁻⁸。小型双精度样例逐项构造外积，与分块计算、配对值和梯度的最大差 2.84×10⁻¹³。L、G、P 共享前向函数，L 的配对系数显式取零。没有单独记录另一个强制关项 G 的整段训练。标签不进入前向接口，未另存独立乱标签测试。若要进入正式训练，应补齐这两项记录。
3. [工程结果](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/r02/smoke.json) 每臂从第 2 步恢复后重做第 3、4 步，参数、优化器、路由、计数与损失对齐。16 个恢复点逐文件验证。重新读取各臂 TensorBoard，核对 4 个更新点、有效词元轴、有限性、分项系数和总目标。G 的首步有 497,095 个跨文档位置对。三个来源对路由矩阵的梯度范数分开报告，不相加推断实际步长。[G 事件](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/r02/G/events.json)
4. [运行版代码及配置](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/release/r02) · [命令](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/release/r02/plan.txt) · [项目实现](../../../../../../Projects/small-model-moe/code/1216_fact_acquisition) · [回执](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/smoke/acp_receipts)。实际入口为 `prepare.py screen`、`prepare.py freeze`，[mock.py](../../../../../../Projects/small-model-moe/code/1216_fact_acquisition/mock.py) 生成独立工程例后 `register.py data`，`launch.sh smoke r02 dry` 与 `submit`。作业依次执行 `run.py smoke` 和 `run.py entry`。训练草稿 `train.py` 没有执行或验收，无开发放行文件。历史发布副本的空白 metrics.py 是未成功的协作占位，不被执行。独立复算见 [replay.py](../../../../../../Projects/small-model-moe/code/1216_fact_acquisition/replay.py)、[audit.py](../../../../../../Projects/small-model-moe/code/1216_fact_acquisition/audit.py)、[certify.py](../../../../../../Projects/small-model-moe/code/1216_fact_acquisition/certify.py)。首版审计导出 NumPy 整数时失败，改成 Python 整数后从原始字符串重算。原数据未改。
5. 登记清单为 [派生视图](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/registry/dataset_e10_artist_streams_v01_20261216.json)、[工程恢复点](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/registry/checkpoint_e10_artist_smoke_r02_20261216.json)、[起点分数与表](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/registry/analysis_e10_artist_entry_r02_20261216.json) 和 [复核](/data/250010109/MoE_Router/experiments/1216_fact_acquisition/registry/analysis_e10_artist_audit_r02_20261216.json)。四项均通过严格访问检查。图表由 [report.py](../../../../../../Projects/small-model-moe/code/1216_fact_acquisition/report.py) 与 [export.cjs](../../../../../../Projects/small-model-moe/code/1216_fact_acquisition/export.cjs) 生成。没有正式训练曲线。
