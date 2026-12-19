# 12 月 16 日 · 公共判断与长尾学习

## 第 11 次组会会后分工

[两项任务、原话时间和周五检查清单](meeting_report/training11_todos.md) · [MoE 原型与工程验收](../../Projects/small-model-moe/code/1216_nested_moe/README.md)

星宇选定 MoE 拆分。分层 KV 压缩留给睿钧对接。先验证方法的实际收益，再解释有效的改动。

## Router 怎样从预测损失学会分工

[交互实测与失败起点](learned_router/index.html) · [移到自然语言模型的成本估算](learned_router/cost.html) · [主结果](learned_router/evidence.png) · [矢量图](learned_router/evidence.svg) · [所有世界和起点](learned_router/worlds.csv) · [预算逐次记录](learned_router/budget.csv) · [交互页数据](learned_router/summary.json) · [预算汇总](learned_router/budget.json)

去掉预聚类、仓库编号和历史示例后，前缀仍含可学习的线索。16 个世界按训练损失四选一，改答题 99.85%，随机单次平均 86.96%。保持负载只打乱已学路由降至 26.18%。[证据边界](../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_12_learned_router_anchor.md) · [实验记录](../../research/small-model-moe/main/explore/1216_learned_router/log.md) · [推理与复现](../../Projects/small-model-moe/code/1216_learned_router/README.md)

## 专家能学到怎样的预测改法

[交互实测与失效边界](function_moe/index.html) · [强制换专家图](function_moe/evidence.png) · [矢量图](function_moe/evidence.svg) · [逐世界数据](function_moe/worlds.csv) · [问题与判据](../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_11_function_moe_anchor.md) · [实验日志](../../research/small-model-moe/main/explore/1216_function_moe/log.md)

低频地点共同留出 64 种物品后，四个专家能分别学会四种仓位换法。固定参数只换路由，改答准确率从 100% 降到 26.66%。同组岭回归也能通过，主要证据指向按功能分组。仅限合成任务。

## 第一条结论　公共判断、低频组合与条件更新

[八页讲义](meeting_report/common_function/guide.pdf) · [离线阅读](meeting_report/common_function/guide.html) · [讲义源稿](meeting_report/common_function/guide.md) · [12 张高清图片](meeting_report/common_function/figures.zip) · [17 个系列及原始报告位置](meeting_report/common_function/inventory.csv)

第 1 页给组会说法。第 2–4 页说明操作复用、86.79% 与常规和低频的比较。第 5–6 页复核城镇实验。第 7 页是下一步提案。第 8 页按问题梳理研究记录。各项事后统计复用已存结果，未新增模型训练。

- 查表的[原问题](../../research/small-model-moe/main/problem_anchors/08_common_tail_attention_overlap/subanchors/08_01_common_tail_function_anchor.md)、[跨题操作](../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E13_first_read/shared_change.md)、[同一目标命中率](meeting_report/common_function/operation-scores.csv)、[逐世界增幅](meeting_report/common_function/paired-read.csv)和[过线与相关性](meeting_report/common_function/coincidence.csv)。
- 城镇的[分组和保持](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E09_regular_write/detailed.md)、[训练次数](meeting_report/common_function/town-exposures.csv)、[木工样本](meeting_report/common_function/town-example.csv)、[逐世界等待](meeting_report/common_function/paired-write.csv)、[开关分支的原始记录](meeting_report/condition_loop/data/health_replays.csv)、[逐世界统计](meeting_report/common_function/branch-worlds.csv)和[总体对照](meeting_report/common_function/branch-check.csv)。
- [原始读数复核](meeting_report/common_function/audit.py) · [汇总](meeting_report/common_function/results.json) · [绘图](meeting_report/common_function/plot.py) · [导出新图](meeting_report/common_function/render_figures.cjs) · [导出原图](meeting_report/loop_evidence/render_figures.cjs) · [生成讲义](meeting_report/common_function/build.cjs)

高清图　[各轮压缩](meeting_report/loop_evidence/01-loop.png) · [低频双对](meeting_report/loop_evidence/02-pairs.png) · [先筛后选](meeting_report/loop_evidence/03-retrieval.png) · [跨题换店](meeting_report/loop_evidence/04-transfer.png) · [两项命中](meeting_report/loop_evidence/05-joint.png) · [组合检验](meeting_report/loop_evidence/06-combination.png) · [换店时点](meeting_report/loop_evidence/07-rounds.png) · [取货码例题](meeting_report/loop_evidence/08-conditional.png) · [四轮维数](meeting_report/loop_evidence/09-loop-width.png) · [训练双对率](meeting_report/common_function/10-read.png) · [提前与代价](meeting_report/common_function/11-write.png) · [关闭输出修正](meeting_report/common_function/12-switch.png)

## 真实模型知识习得实验与起点复核

[电影例题与分发推演](fact_acquisition/index.html) · [问题 12.10](../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_10_fact_acquisition_anchor.md) · [E10 实验方案](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E10_fact_acquisition/protocol.md) · [设计记录](../../research/small-model-moe/main/explore/1216_fact_acquisition/log.md)

[24 部电影实际回答](fact_acquisition/entry/index.html) · [结果摘要](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E10_fact_acquisition/summary.md) · [记录与复核](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E10_fact_acquisition/detailed.md)

实测起点 0/192 道旧题符合原评分，低于 12 道的资格线。停止于开发起点。上面的实验推演只含教学算例。

| 读图问题 | 矢量 | 打印 | 300 DPI | 数据 |
|---|---|---|---|---|
| 旧题分母 | [SVG](fact_acquisition/entry/eligibility.svg) | [PDF](fact_acquisition/entry/eligibility.pdf) | [PNG](fact_acquisition/entry/eligibility.png) | [CSV](fact_acquisition/entry/breakdown.csv) |
| 问答复述长度 | [SVG](fact_acquisition/entry/position.svg) | [PDF](fact_acquisition/entry/position.pdf) | [PNG](fact_acquisition/entry/position.png) | [CSV](fact_acquisition/entry/positions.csv) |
| 预分配的交集 | [SVG](fact_acquisition/entry/routes.svg) | [PDF](fact_acquisition/entry/routes.pdf) | [PNG](fact_acquisition/entry/routes.png) | [CSV](fact_acquisition/entry/matched.csv) |
| 工程样例路由梯度 | [SVG](fact_acquisition/entry/gradients.svg) | [PDF](fact_acquisition/entry/gradients.pdf) | [PNG](fact_acquisition/entry/gradients.png) | [CSV](fact_acquisition/entry/gradients.csv) |

## 组会主稿　低频组合中的公共判断与四轮 Attention

[一页讲义](meeting_report/loop_evidence/speaker.pdf) · [Markdown 和一分钟口述](meeting_report/loop_evidence/speaker.md) · [交互例题与会前备答](meeting_report/loop_evidence/speaker.html)

第一条用合成查表解释 Common、Long-tail 和改变条件的功能。第二条用 DCLM 的下一个词元预测解释四轮对 Q、K、V、O 压缩的敏感性。两项实验分别计分。

[图 1　例题与同幅随机对照](meeting_report/loop_evidence/08-conditional.png) · [图 2　逐轮过线档](meeting_report/loop_evidence/09-loop-width.png) · [校验与绘图](meeting_report/loop_evidence/speaker.py)

## 机制备答　公共判断如何用于低频组合

[一页 PDF](meeting_report/loop_evidence/focus.pdf) · [Markdown 与一分钟口述](meeting_report/loop_evidence/focus.md) · [切换门店和商品](meeting_report/loop_evidence/focus.html)

先讲门店和商品两项判断能否组合复用，再讲第一轮的判断与第二轮选取记录的关系。依次比较单改、双改和随机改动。86.79% 来自 E13 补充模型的事后同题统计。

[图 1　组合复用](meeting_report/loop_evidence/06-combination.png) · [图 2　跨轮选择](meeting_report/loop_evidence/07-rounds.png) · [逐组合监督次数](meeting_report/loop_evidence/focus_exposure.csv) · [操作与对照](meeting_report/loop_evidence/focus_operations.csv) · [例题](meeting_report/loop_evidence/focus_case.json)

[换店逐世界计数](meeting_report/loop_evidence/focus_counts.csv) · [换店总体比例](meeting_report/loop_evidence/focus_rates.csv) · [复算](meeting_report/loop_evidence/focus_counts.py) · [绘图](meeting_report/loop_evidence/focus_plots.py) · [讲解页生成](meeting_report/loop_evidence/focus_build.py) · [前版复用图](meeting_report/loop_evidence/04-transfer.png) · [前版同题图](meeting_report/loop_evidence/05-joint.png)

## 背景对照　容量、读取与分组

[一页组会稿 PDF](meeting_report/loop_evidence/brief.pdf) · [Markdown 和一分钟口述](meeting_report/loop_evidence/talk.md) · [离线讲解与六处备答](meeting_report/loop_evidence/index.html)

同一轮压缩和跨轮沿用分别比较。合成查表以 E15 新世界复核为主。Qwen 的逐题例子说明先筛选的代价。跨题分部干预的同题交叉计数是对 E13 已存输出的补充复核，城镇训练另作备答。

[图 1　压缩与复用](meeting_report/loop_evidence/01-loop.png) · [图 2　低频双对](meeting_report/loop_evidence/02-pairs.png) · [图 3　分部筛选](meeting_report/loop_evidence/03-retrieval.png) · [数据](meeting_report/loop_evidence/values.json) · [复算](meeting_report/loop_evidence/recount.py) · [绘图](meeting_report/loop_evidence/figures.py)

## 公共条件、Loop 与长尾学习的组会实验

[单页讲义](meeting_report/condition_loop/brief.pdf) · [26 页投影稿](meeting_report/condition_loop/meeting.pdf) · [实验与文件索引](meeting_report/condition_loop/README.md) · [完整离线包](meeting_report/condition_loop.zip)

[一分钟口述](meeting_report/condition_loop/brief.md) · [离线互动组会](meeting_report/condition_loop/index.html) · [完整讲解](meeting_report/condition_loop/report.md) · [备答、反例和审核](meeting_report/condition_loop/audit.md) · [问题、协议和执行记录](../../research/small-model-moe/main/explore/1216_condition_loop/log.md)

四轮单头口令题检验常规操作能否用于低频组合。两层单头整句预测比较分批与分配注意力输出更新。原始评估按独立世界保留。两个任务的结果不合并。

## 组会对接

[一分钟口述与备答](meeting_report/attention/talk.md) · [同表换问题的离线演示](meeting_report/attention/index.html) · [会议要求、假设、分析与建议顺序](meeting_report/attention/progress.md)

本次汇总截至 12 月 15 日的已有实验。逐题核对了冻结 Qwen 的筛选代价，以及两个合成开发世界里只换分部后的原生预测。没有新训练或模型干预。

[冻结检索对照图](meeting_report/attention/retrieval.svg) · [512 次查询的逐题位置命中](meeting_report/attention/qwen_pairs.csv) · [10,240 对口令题的配对汇总](meeting_report/attention/e10_pairs.csv) · [文件校验](SHA256SUMS)

[上一版组会稿](../1215/rank_results/brief.md) · [四轮汇报](../1215/four_loop/meeting.md) · [V5 组会稿](../1214/meeting_report/v5/talk.md) · [E10 原始记录](../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E10_common_guided_selection/summary.md) · [E03 原始记录](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E03_acquisition/summary.md)

## 循环注意力与长尾学习

[离线读本与可切换实测](loop_literature/index.html) · [40 篇文献逐项比较](loop_literature/literature.md) · [原问题 H02](../../research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H02_kv_factorial/anchor_cn.md) · [事先判断、实测及事后核查](../../research/small-model-moe/main/explore/1216_loop_refresh/log.md) · [代码和字段说明](../../Projects/small-model-moe/code/1216_loop_refresh/README.md)

四轮冻结模型在 DCLM 上保留不同版本的 KV。改变 V 的保留位置能降低低频词预测损失。将概率拆成两项后，收益来自低频集合分到的概率。对即时策略加统一词频偏移，也能获得这样的低频改善。与方法线的训练和检索实验分开。

- [低频损失分解图](loop_literature/decomposition.svg) · [交叉比较](loop_literature/decomposition.csv) · [统一偏移](loop_literature/bias.csv)
- [按词频和前文分组图](loop_literature/frequency.svg) · [Q、K、V 分开替换图](loop_literature/components.svg) · [四批分表](loop_literature/token.csv) · [复核合并](loop_literature/pooled.csv)
- [初始实验](loop_literature/results.csv) · [保留位置覆盖](loop_literature/coverage.json) · [两种频率](loop_literature/frequency.json)

## 1213 方法构建与验证的 Agent 讨论包

[完整 ZIP](1213_agent_handoff/1213-long-tail-results.zip) · [单文件讨论版](1213_agent_handoff/Agent-fulltext.md) · [快速摘要](1213_agent_handoff/Agent-brief.md)

按 12 月 16 日 10:35 上海时间归档。含首轮读取、跨轮复核、例外习得与保持，以及 E09 的跨规则判定。

## Astra 决策与 Neon High 编码

[全局 Skill](../../../codex_skills/collaborative-coding/SKILL.md) · [交接协议](../../../codex_skills/collaborative-coding/references/handoff.md) · [续用会话版](astra-neon-high-v3.zip) · [旧版项目会话](astra-neon-high-v2.zip) · [旧版 CLI 备份](astra-neon-high.zip) · [容器恢复说明](../../../PERSISTENCE_RUNBOOK.md)

当前调用名为 `$collaborative-coding`。Astra 确定范围和验收条件，Neon High 只在副本上实现，Astra 审核并测试。最多返工一次。此前的 [Medium 单文件草案](astra-neon/SKILL.md) 仅留档。

在 Antigravity 的 Research_System 中搜索 `AN-4C5B418A9F`。已核实派工、Neon 写入、Astra 验收和双 ID 回复都在同一会话中。[双向交接记录](astra-neon/demo/交接记录.md) · [Neon 编写的 trace_pair.py](astra-neon/demo/trace_pair.py)。9 项独立检查通过。

第二轮 `AN-C4F2AA1311` 复用了首轮 Google 会话。Neon 依照上轮接口同时交付[分组函数](astra-neon/demo/trace_group.py)和[七项测试](astra-neon/demo/test_trace_group.py)。[两轮过程](astra-neon/demo/交接记录.md)包含独立验收结果。

[Neon 首次试写 metrics.py](astra-neon/demo/metrics.py) · [完整交接候选 merge.py](astra-neon/demo/merge.py)

两份代码均按原样从 CLI 临时项目保存，供在 Research_System 中查看。仅用于验证交接，未应用到研究代码。可在同一服务器用 `agy conversations list --sort age` 查找会话，编号前缀分别是 `c3c75c75` 和 `0401718a`。

实测两次合成任务。首轮检验派工脚本，完整交接再检验按有效 token 合并 loss。两次均由 Neon High 写出候选，各通过六项独立断言。完整交接的 Neon 回执为 48.74 秒、22,818 total_tokens。未测 Astra 独立完成相同任务的用量，节省率未知。空目录恢复和开机检查均通过，未重启实际容器。

可对照 [Google 的调用说明](https://antigravity.google/docs/faq/)、[Cospan 的 Codex Skill](https://github.com/keli-wen/cospan/blob/master/skills/agy/SKILL.md)、[CollabHub 的 Neon 实现与 Astra 审查](https://github.com/mortal7520/collab-hub/blob/main/docs/agy-neon.md) 和 [TaroBird 的 Astra 6.2 派工实例](https://linux.do/t/topic/3280076)。

## small_model 六层 U-Net 四万步结果

[逐段对照和终点读数](lishang-ppu/index.html) · [PPU 验证与吞吐记录](lishang-ppu/metrics.csv) · [三个片段的 765 个配对位置](lishang-ppu/paired.csv)

12 月 16 日核对，仓库仍停在 [ee4cca0](https://github.com/memxlife/small_model/commit/ee4cca0979781e3bff0787df065df79d02732d08)。相较于[上次看板记录](../1214/lishang-ppu/metrics.csv)，looped-layer 项目的 std6-unetmixtok-next、place、diffuse、stop 均在北京时间 12 月 14 日下午至 15 日凌晨到达 40,000 步。这里保留的是看板数据与本次解读。代码见[逐词预测](../../Projects/small_model/users/LiShang/looped_layer/experiment1.py#L2571)、[实际停层统计](../../Projects/small_model/users/LiShang/looped_layer/experiment1.py#L2718)和[结束记录](../../Projects/small_model/users/LiShang/looped_layer/experiment1.py#L3018)。

metrics.csv 的 record 列区分日常验证与结束记录。Stop Known 的 eval 按首卡各位置实际深度汇总，end 只含到达第六层的位置。逐词表使用对应的 -trace 记录，按片段编号和偏移对齐输入与目标。每段去掉无法核对下一词的末位。三段提前停下的位置损失增量均大于走完六层的位置。分组取自实际停层，不能单独识别早停的因果效应。

## Ouro-1.4B 的四轮注意力截断

[离线交互报告](ouro_rank/index.html) · [逐层逐轮 96 行表](ouro_rank/layers.csv) · [达标秩与区间](ouro_rank/rows.csv) · [损失曲线](ouro_rank/curves.csv) · [K、V 输出](ouro_rank/kv.csv) · [权重谱](ouro_rank/weights.csv) · [同秩损失差](ouro_rank/contrasts.csv) · [实验记录](../../research/small-model-moe/main/explore/1216_ouro_rank/log.md)

A 组独立测每一层以及 24 层联合截断。B 组复核整轮。主表为第四轮最终平均增损不超过 0.010 nat/词元的最低达标档。完整秩为 2048。逐层表的 16 表示最低测试档已过线。

## Ouro 上的条件组合和跨轮证据选择

[组会短稿](meeting_report/ouro_transfer/brief.md) · [离线示例与图](meeting_report/ouro_transfer/index.html) · [两项条件](meeting_report/ouro_transfer/01-transfer.svg) · [读取轮次](meeting_report/ouro_transfer/02-timing.svg) · [K 与 V](meeting_report/ouro_transfer/03-values.svg) · [组会材料包](meeting_report/ouro_transfer.zip) · [分析记录](../../research/small-model-moe/main/explore/1216_ouro_condition/log.md)

在被冻结的 Ouro-1.4B 上测末词与条件词位、提示内频率、跨轮读取的差异。数据见同目录 endpoint、positions 和 timing 开头的 CSV。训练频次需另行研究。

[给回旧店名后，第二轮的影响还在吗？](meeting_report/ouro_trace.html) 同一道取货题可切换五组逐轮 K、V。复算 32 张表的 128 问，区分第三轮注意力变化与第四轮最终答案。

### 早期换店能否保留，后续给回旧店名会怎样

[三道题可切换的逐轮回放](meeting_report/ouro_retention/index.html) · [逐题读出](meeting_report/ouro_retention/repeat_items.csv) · [18 种路径](meeting_report/ouro_retention/paths.csv) · [路径配对差](meeting_report/ouro_retention/paths_paired.csv) · [直接编辑与出口](meeting_report/ouro_retention/exits.csv) · [出口配对差](meeting_report/ouro_retention/exits_paired.csv) · [实验记录](../../research/small-model-moe/main/explore/1216_ouro_condition/log.md)

补齐前一页提出的遮挡对照。O、N、M 分别指给原店键值、换店键值和遮挡。三位依次为第 2、3、4 轮。出口比较另用 64 表，不主动回填。

## 组会口述与投屏　从理想分发到模型自己找证据

[三页投屏 PDF](meeting_report/route_brief/group.pdf) · [离线网页与讲者提示](meeting_report/route_brief/index.html) · [一分钟讲稿、两次会议出处和追问](meeting_report/route_brief/brief.md)

前两页讲常见判断如何用于少见组合，以及这些判断如何跨轮影响答案。第三页回应 V 的容量问题。仅整理已有结果。按图可查 [组合](meeting_report/route_brief/01-combine.svg)、[跨轮](meeting_report/route_brief/02-retain.svg)、[截断](meeting_report/route_brief/03-rank.svg) 和 [绘图源文件](meeting_report/route_brief/plots.py)。本地 PNG 预览与网页、打印脚本同目录。

## 丁毅的 Common 与 Long-tail 定义和注意力推导

[离线带读与两个可切换算例](dingyi-common-tail/index.html) · [词元与激活频率 SVG](dingyi-common-tail/01-frequency.svg) · [PNG](dingyi-common-tail/01-frequency.png) · [两位置读取与更新 SVG](dingyi-common-tail/02-attention.svg) · [PNG](dingyi-common-tail/02-attention.png)

第一图按丁毅[辨析 F.1](../../Projects/small_model/users/YiDing/theory/RESEARCH-clarify.md#L378)的三个词元和三个特征，把概率换成 100 个位置的计数。第二图沿用[两位置模型](../../Projects/small_model/users/YiDing/theory/derivations/attention-skeleton.md#L67)，将候选换成 heron 和 bank。固定两个 Value 为 1、0，目标为 1，普通梯度下降步长 0.1，只更新证据匹配分。两图为算例。页面另附[点云实测](../../Projects/small_model/users/YiDing/theory/RESEARCH-pointcloud.md#L39)的适用范围、[用户报告](../../Projects/small_model/users/XingyuDeng/report/2026-12-10_共享与分离注意力的长尾学习效率.md#L36)中方向抽样率的复算，以及有符号梯度与梯度幅度的区别。small_model 版本 ee4cca0。
