# 2026 年 12 月 22 日研究交付

## 共享、分离与长尾学习

**拟议问题**　学到一条例外后，模型能否在独立文档里用对新规则，保住只差一个条件的旧答案，并在同质量下节省训练代价？

- [离线交互报告 · 学会一个例外，哪些答案应该跟着变？](learning_paths/index.html)　可切换不同事件、对照与指标，调整噪声条件。正文、公式、图及计划都已内嵌。
- [研究计划讨论稿](learning_paths/plan.md)　列明每个假设能被什么证据推翻、数据入口、第一周步骤、阶段成本以及放大与退出条件。未启动新训练。
- [文献核查](learning_paths/reading.md)　92 条论文或技术文章和 2 条 2027 年会议动向。区分论文结果、摘要与项目判断。
- [四族真实规则的 32 个英文续写入口](learning_paths/seed_events.csv)　自拟公开示例，依据列中原始文档核对。仅供解释题型，排除在盲测外。
- [E187R 原始记录摘录与 100 项校验值](learning_paths/evidence.json)　含六臂轨迹、跨篇对照、历史结果、区间及时间范围。共用一个训练顺序，区间不涵盖换种子后的不确定性。
- [T3 逐组三联核查](learning_paths/t3_counts.csv)　保留全部 288 组和共同未见的 30 组标记。九个方向的单位为 nat。测量过程见[两类计数](../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#t3-1222)。

### 独立图

|图意|可编辑图|阅读图|
|---|---|---|
|改变一项条件，保留三个仍有效的答案|[SVG](learning_paths/conditions.svg)|[PNG](learning_paths/conditions.png)|
|分开门与分开 Attention 的不同结果|[SVG](learning_paths/tying.svg)|[PNG](learning_paths/tying.png)|
|原生 V7 跨篇搭配收益及两个分母|[SVG](learning_paths/uptake.svg)|[PNG](learning_paths/uptake.png)|
|E187R 四种拆法减同偏置共享对照|[SVG](learning_paths/separation.svg)|[PNG](learning_paths/separation.png)|
|同一检查点开始的实际损失曲线|[SVG](learning_paths/curves.svg)|[PNG](learning_paths/curves.png)|
|批次更新平均互助与逐组同时成立的区别|[SVG](learning_paths/bridge.svg)|[PNG](learning_paths/bridge.png)|
|相关噪声下的局部数学反例|[SVG](learning_paths/noise.svg)|[PNG](learning_paths/noise.png)|
|同一更新在另一篇文章中的延迟收益，数学算例|[SVG](learning_paths/retention.svg)|[PNG](learning_paths/retention.png)|
|四域独立适配的新旧损失取舍|[SVG](learning_paths/replay.svg)|[PNG](learning_paths/replay.png)|
|待验证的双读取增量分支|[SVG](learning_paths/reads.svg)|[PNG](learning_paths/reads.png)|

### 回查入口

- [导师与侧线问题整理](../1221/1213-1221_discussion.md) · [最近一次讨论](../1221/meeting_chat/01_discussion.md) · [V5 理论](/root/.codex/attachments/8248bb7c-211d-47b7-bb14-43d47df97bdf/共享与分离注意力的长尾学习效率_V5.md) · [优化器与步长复核](../../research/small-model-moe/main/explore/1221_v5_opt_side/log.md)
- [12 月 16 日 09:44–10:09](/root/.codex/attachments/40521c73-934b-4b8f-8656-f076fd23938e/1216-小模型训练11-主要讨论-勘误转写稿.md) · [12 月 18 日主要讨论](/root/.codex/attachments/a998243d-ab22-43bf-a75f-08e9445b59b1/1218-小模型讨论12-主要讨论-勘误转写稿.md) · [12 月 21 日恒杰讨论](/root/.codex/attachments/99e000ff-5eb9-438b-93bf-0b85ec7f4780/1221-小模型训练13-chj学长-勘误转写稿.md)
- [恒杰 V4–V6 报告](../../Projects/small_model/users/HengjieCao/docs/12-17-Looped_Transformer_V4_V5_V6架构跃升与Qwen3极限加速比实证报告.pdf) · [V7 学习率对照](../../Projects/small_model/users/HengjieCao/docs/12-18-Loop_V7_学习率窄扫与架构并行探索进度报告.md) · [跨层来源混合的实际计算](/data/250010109/MoE_Router/experiments/1221_loop_train/e187r/src/loop_l1_v4_explore.py#L122) · [冻结代码快照中的两次全局读取](/data/250010109/MoE_Router/experiments/1221_loop_train/e187r/src/v7_arch.py#L133)
- [上阶段 Q、E 系列](../1220/moe_matching/stage_summary.md) · [逐轮联合训练问题](../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_15_qk_interference_anchor.md#joint21) · [H15 实测](../../research/small-model-moe/main/explore/1221_tokmix/log.md) · [H15 记录表](../../research/small-model-moe/main/explore/1221_tokmix/ffn.csv)
- [12 月 21 日同题路径图及原始讨论](../1221/semantic/paths.html) · [原图](../1221/semantic/paths.svg) · [各路径计数](../../research/small-model-moe/main/explore/1221_semantic/recount.csv) · [扣除平均偏好](../../research/small-model-moe/main/explore/1221_semantic/centering.csv) · [折内校正说明](../../research/small-model-moe/main/explore/1221_semantic/log.md#L42) · [V6 和 V7 既有跨轮门 E168L](../../research/small-model-moe/main/explore/1221_loop_gate/log.md#e168l-done)
- [T3 原始核查](../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#overlap) · [T3 核对用的汇总矩阵](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e70_prior_subset.csv) · [T3 排除规则与来源块](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e70_prior_recompute.query)
- [E172R 及本线总日志](../../research/small-model-moe/main/explore/1221_loop_train/log.md#e172) · [E180R](../../research/small-model-moe/main/explore/1221_loop_train/log.md#e180r-out) · [E187R 补核](../../research/small-model-moe/main/explore/1221_loop_train/log.md#e187r-out) · [原作业测前计划](/data/250010109/MoE_Router/experiments/1221_loop_train/e187r/plan.md)
- [X188 跨篇检验](../../research/small-model-moe/main/explore/1221_loop_train/log.md#x188-out) · [X190 参数换入](../../research/small-model-moe/main/explore/1221_loop_train/log.md#x190-out) · [X191 采样顺序预检](../../research/small-model-moe/main/explore/1221_loop_train/log.md#x191-check) · [X195](../../research/small-model-moe/main/explore/1221_loop_train/log.md#x195-out) · [X196](../../research/small-model-moe/main/explore/1221_loop_train/log.md#x196-out)

图中的论文数值见交互报告对应图注。公开材料指向原文，组内文件需要本工作区。所有新方法和资源估算均为建议。既有 E187R 已验收，本次没有新增或续跑作业。

## 共享同一份 KV 后，再算一轮增加了什么？

[离线教学报告](loop_evidence/index.html) · [简版汇报](meeting_report/loop_evidence.md) · [30 秒与 3 分钟讲法](loop_evidence/index.html#speech) · [研究问题](../../research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H16_loop_evidence/anchor_cn.md) · [证据和复算](../../research/small-model-moe/main/explore/1222_loop_evidence/README.md) · [逐轮记录](../../research/small-model-moe/main/explore/1222_loop_evidence/log.md) · [绘图与数据来源](../../Projects/small-model-moe/code/1222_loop_evidence/charts16.py)

恒杰 V7 Base d384 的冻结干预。页面内置实测数据，可切换真实文本、读出干预和同一词位的缓存方式。未做新增训练。以下图均在教学报告内给出读图说明、适用范围与原始记录。

| 阅读顺序 | 矢量图 | 高清图 |
|---|---|---|
| 真实网页中的证据、读取和答案 | [SVG](loop_evidence/overview.svg) | [PNG](loop_evidence/overview.png) |
| 姓氏的权重回退与改答 | [SVG](loop_evidence/davies.svg) | [PNG](loop_evidence/davies.png) |
| 计算与缓存结构 | [SVG](loop_evidence/model.svg) | [PNG](loop_evidence/model.png) |
| L7–L9 展开 | [SVG](loop_evidence/unroll.svg) | [PNG](loop_evidence/unroll.png) |
| 差异维数与预测收益 | [SVG](loop_evidence/rank.svg) | [PNG](loop_evidence/rank.png) |
| 逐词重建的两种实现 | [SVG](loop_evidence/rebuild.svg) | [PNG](loop_evidence/rebuild.png) |
| 重建与整段历史替换 | [SVG](loop_evidence/storage.svg) | [PNG](loop_evidence/storage.png) |
| 同一残差与不同接收层 | [SVG](loop_evidence/bridge.svg) | [PNG](loop_evidence/bridge.png) |
| 识别与绑定能力 | [SVG](loop_evidence/roles.svg) | [PNG](loop_evidence/roles.png) |
| 换问后的事实与词位贡献 | [SVG](loop_evidence/readout.svg) | [PNG](loop_evidence/readout.png) |
| L8 五种路径 | [SVG](loop_evidence/paths.svg) | [PNG](loop_evidence/paths.png) |
| 将状态作用与后层查询分开 | [SVG](loop_evidence/carry.svg) | [PNG](loop_evidence/carry.png) |
| TokMix 进入注意力和专家的位置 | [SVG](loop_evidence/tokmix.svg) | [PNG](loop_evidence/tokmix.png) |


## L8 选事实能否指导 L9 选词

[交互讲解](b8w9/index.html) · [示意图 SVG](b8w9/swap.svg) · [高清预览](b8w9/swap.png)。前半复核 P5e 和 P5f。图中四组交叉替换是待验证的方案，数值为教学算例。

## 12 月 21 日晚至 22 日凌晨 · H16 理论讨论包

[下载 ZIP](1222_V7_Loop_Theory.zip) · [先读研究进展和讨论问题](loop_theory/00_README.md) · [组会稿](loop_theory/01_meeting.md) · [图文报告](loop_theory/02_report.html) · [测前约定选编](loop_theory/03_methods.md) · [关键对照](loop_theory/data/effects.csv) · [独立复核摘录](loop_theory/data/audit.csv) · [次日待测方案](loop_theory/04_proposal_NOT_RUN.html) · [包内校验清单](loop_theory/SHA256SUMS.txt)

冻结 V7 Base 的已测证据与次日讨论方案分开收录。保留 233 条统计、120 条对应复核、6 个样例和反例。未打包原始语料库、权重与全量激活。结论供研究者审阅。

## H17　L8 选句如何影响 L9 细读

[交互实测与八头示例](b8w9_test/index.html) · [控制实验图 SVG](b8w9_test/effects.svg) · [PNG](b8w9_test/effects.png) · [Anchor](../../research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H17_b8w9/anchor_cn.md) · [Protocol](../../research/small-model-moe/main/explore/1222_b8w9/protocol.md) · [日志和结果](../../research/small-model-moe/main/explore/1222_b8w9/log.md) · [统计表](../../research/small-model-moe/main/explore/1222_b8w9/effects.csv)

本文为 b8w9 方案执行后的单独实测。原教学算例和此前交付包保留原时点。七个条件均已完成冻结重放，L9 八词内的配比随上游干预定向移动，特定词配比带来的独立收益仍未确认。

## H18　最后一次 KV 写入，值得等到 L7 吗？

[中文交互图解](write_timing/index.html) · [研究问题](../../research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H18_write_timing/anchor_cn.md) · [测前判断](../../research/small-model-moe/main/explore/1222_write_timing/protocol.md) · [结果与复算](../../research/small-model-moe/main/explore/1222_write_timing/log.md)

四组写入和读取路径 [PNG](write_timing/paths.png) / [SVG](write_timing/paths.svg) · L6 更新的两条路径 [PNG](write_timing/branch.png) / [SVG](write_timing/branch.svg) · 主测增损与文章区间 [PNG](write_timing/effects.png) / [SVG](write_timing/effects.svg)

## H19　一份 KV 能服务几轮？

[离线图文解读](stage_write/index.html) · [组会简稿](meeting_report/stage_write.md) · [逐阶段决策表](stage_write/decisions.csv) · [Anchor](../../research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H19_stage_write/anchor_cn.md) · [日志与原始证据](../../research/small-model-moe/main/explore/1222_stage_write/log.md)

原生写入图与少写增损 [SVG](stage_write/stages.svg) / [PNG](stage_write/stages.png) · 等间隔输入 [SVG](stage_write/age.svg) / [PNG](stage_write/age.png) · 键与内容的对应 [SVG](stage_write/pairs.svg) / [PNG](stage_write/pairs.png)

## V7 跨轮 KV 复用与写入时机 · 理论讨论交接

[交接信](1222_V7_KV_Theory_Brief.md) · [完整资料包](1222_V7_KV_Theory_Handoff.zip)

收录学长发消息后的讨论、同层跨题与同题跨层对照、H17 至 H19 图解和数据。用于判断当前权重何时需要重写 KV，以及哪些问题仍需控制训练适应后再判断。

## V7-Reuse 与 Base 的验证损失及 V0 读出

[离线图解与可切换词频对照](v7_reuse/index.html) · [验证曲线 PNG](v7_reuse/loss.png) / [SVG](v7_reuse/loss.svg) · [L9 读出 PNG](v7_reuse/readout.png) / [SVG](v7_reuse/readout.svg)

[28 个共同验证点](v7_reuse/validation.csv) · [各词频组差值与分母](v7_reuse/frequency.csv) · [训练记录](../../research/small-model-moe/main/explore/1222_v7reuse/log.md) · [冻结分路结果](../../research/small-model-moe/main/explore/1221_loopstudy/confirm_effects.csv)

第 13,500 步快照。两版都使用五次 KV 写入。Reuse 在 L3、L6、L9 沿用早先的初始值读出。词频差是同一种子、相同验证材料上的事后描述。

## V7 读出复用与各词频组的损失差

[逐步交互查看](v7_reuse/frequency_trends.html) · [差值曲线 PNG](v7_reuse/frequency_trends.png) / [SVG](v7_reuse/frequency_trends.svg) · [29 次验证、五组分母和损失 CSV](v7_reuse/frequency_trends.csv)

首次验证在 250 步，最新共同点为 14,000 步。第 6,000 步起的阴影区间来自回看曲线，沿用同一验证集和单一种子。

## V7 直读复用与低频词预测

[机制分析与原始数据入口](reuse_mechanism/index.html) · [组内损失的读出交叉对照](reuse_mechanism/interaction.svg) · [低频损失拆分](reuse_mechanism/decomposition.svg) · [高频更新的跨批影响](reuse_mechanism/updates.svg) · [执行记录](../../research/small-model-moe/main/explore/1222_reuse_probe/log.md)

第 3000、6000、15259 步同步分析。较低频组的概率与组内选择可分开改变。第 15259 步，复用对组内选词的影响随训练后的权重改变。高频更新跨批影响主要出现在组概率项。

## V7 共享的 KV 要保住什么

[组会单页](meeting_report/key_alignment.html) · [配对图](meeting_report/key_alignment.png) · [可编辑 SVG](meeting_report/key_alignment.svg) · [按篇配对差值](../../research/small-model-moe/main/explore/1222_stage_write/meeting_pairs.csv) · [复算与绘图](../../Projects/small-model-moe/code/1222_stage_write/meeting_pairs.py)

基于 H19 既有两批文章的事后对照。冻结 L9，比较原生 K7 和诊断候选 K9* 的 NLL 差随融合值错位的变化。关于组会分工，以 12 月 21 日 KV 专项第二段 13:20 及星宇的澄清为准。旧版交接信将 03:05 的核对问题写成了明确分工，表述过强。写入间隔是解释现有设计的一个子问题。

## 重写 KV 能让预测改善多少？

[可离线操作的课堂讲义](write_lesson/index.html) · [逐点复算 CSV](write_lesson/values.csv) · [旧实验与投影对照](../../research/small-model-moe/main/explore/1219_loop/write.md#L71) · [复算与画图](../../Projects/small-model-moe/code/1222_write_lesson/draw.py) · [课堂交互](../../Projects/small-model-moe/code/1222_write_lesson/lesson.cjs)

- 实测。d160 Full 每次只跳过一轮写入 [PNG](write_lesson/cost.png) · [SVG](write_lesson/cost.svg)。另 31 篇检验 L7 输入和归一化投影 [PNG](write_lesson/projection.png) · [SVG](write_lesson/projection.svg)。
- 待验证。V7 C 仅改变 L8 的记忆读取 [PNG](write_lesson/switch.png) · [SVG](write_lesson/switch.svg)。数学教学算例。更新能量与真实读出 [PNG](write_lesson/spectrum.png) · [SVG](write_lesson/spectrum.svg)。
