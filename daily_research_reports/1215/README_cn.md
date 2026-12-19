# 12 月 15 日 · 共享计算与长尾学习

## 单头模型学会例外后，原来的答案还在吗？

[实测交互页](acquisition_results/index.html) · [研究结论](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E03_acquisition/summary.md) · [完整证据与边界](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E03_acquisition/detailed.md) · [运行记录](../../research/small-model-moe/main/explore/1215_tail_acquisition/log.md)

开发世界的三档步长均未入围。未启动独立确认或定向拆分。先看[Ivy 第四轮](acquisition_results/ivy_replay.svg)，再看[步长 0.10 的累计达标率](acquisition_results/dev_0.1_success.svg)和[常规题准确率](acquisition_results/dev_0.1_guard.svg)。各档可在交互页切换。

- [句子](acquisition_results/sentences.csv) · [Ivy 逐轮](acquisition_results/ivy.csv) · [该职业其他镇](acquisition_results/ivy_old.csv) · [步长资格](acquisition_results/qualification.csv)
- [总表](acquisition_results/totals.csv) · [逐世界](acquisition_results/paired.csv) · [目标曲线](acquisition_results/curves.csv) · [常规曲线](acquisition_results/guards.csv) · [答对时间](acquisition_results/exploratory.csv)
- 事后复核保留[旧题分组](acquisition_results/guard_breakdown.csv)、[逐模型](acquisition_results/guard_audit.csv)、[联合计数](acquisition_results/joint.csv)和[逐规则](acquisition_results/joint_by_rule.csv)。[数据生成与复核](../../Projects/small-model-moe/code/1215_tail_acquisition/README.md) · [报告生成](acquisition_results/build.py) · [单图生成](acquisition_results/illustrate.py)

## 学会一条例外需要几次曝光

[阶段总结与交互审核页](acquisition_review/index.html) · [E03 习得干扰方案](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E03_acquisition/protocol.md) · [E04 定向拆分方案](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E04_selective_updates/protocol.md) · [判断记录](../../research/small-model-moe/main/explore/1215_tail_acquisition/log.md)

[上一轮整块 O 的分组图](acquisition_review/o_loss.svg)使用[起点分组数据](single_head_results/long/start_groups.csv)，由[生成程序](acquisition_review/build.py)从[逐题表](single_head_results/long/start_rules.csv)核对。四个开发世界的实测与尚未运行的审核方案分别标出。交互页可切换间隔内容与两种计分示例。

## Common 能否帮助模型选中长尾证据

[切换分部与物品，看预测怎样变化](common_selection/index.html) · [实测小结](../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E10_common_guided_selection/summary.md) · [E10 冻结方案](../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E10_common_guided_selection/protocol.md) · [08.02 研究问题与数学模型](../../research/small-model-moe/main/problem_anchors/08_common_tail_attention_overlap/subanchors/08_02_common_guided_selection_anchor.md) · [实验记录](../../research/small-model-moe/main/explore/1215_common_guided_selection/log.md)

主比较固定两边各细读两条记录。另用配对训练与第三轮到第四轮的干预检验公共判断的形成和使用。方案尚未冻结，实验未运行。

## 单头 Attention 的整块隔离和梯度干扰

[研究结论](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E02_single_head/summary.md) · [原问题](../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_02_single_head_anchor.md) · [方案](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E02_single_head/protocol.md) · [开发补充](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E02_single_head/dev_extension.md) · [执行日志](../../research/small-model-moe/main/explore/1215_single_head/log.md)

[混训 640 步](single_head_results/early/index.html) · [延长到 2,560 步](single_head_results/long/index.html) · [完整表格索引](single_head_results/README.md)

四个开发世界。两张图用相同刻度，先对照单步损伤，再看持续学习 8,192 句普通文本后的差距。原起点未通过，确认世界保持封存。以下链接保留了执行前的手算和设计演变。

[切换 FEST 并复算一笔 X](single_head_review/fest.html) · [早期 O 方案图](single_head_review/comparison.svg) · [专家重合演示](single_head_review/index.html)

## 把更新交给专家，能让模型记住例外吗？

[打开单文件交互讲解](attention_walkthrough/index.html) · [核对逐条记录](attention_walkthrough/paired-cases.csv)

从世界 12152 两条各出现 11 次的木工规则出发。先换公共定义，再手算一次跨句更新，最后用全部例外检验判断。网页独立运行，图与公式已内嵌。配对表来自 S1 原有训练记录，每行对应一个世界、一条规则和一种定义。列名中的 mixed 和 end 分别表示第 640 步和第 768 步。of3 记录三种措辞中答对几种。按两组都曾全对筛选是事后复算。正式判据仍用全部例外。

- [同一职业的两条规则](attention_walkthrough/01-town.svg) · [主实验的前向计算](attention_walkthrough/02-attention.svg) · [改变一次更新的去向](attention_walkthrough/03-step.svg)
- [停止提供例外后的损失](attention_walkthrough/04-loss.svg) · [问答的总收益与额外贡献](attention_walkthrough/05-transfer.svg) · [网页候选的选路和调幅](attention_walkthrough/06-web.svg)

讲解数据来自 [S1 训练记录](attention/tables/synthetic_results/syn-r2_curves.csv)、[R5 问答对照](attention/tables/real_results/steps.csv) 和[本轮实验原始文件](../../../MoE_Router/experiments/1215_attention_update_allocation/syn-r2/)。首页例题按预热后固定门、O 的 F 定义、共享 X 与等长专家比对。完整来源与图形代码随网页保存。

## 谁来学会例外

[打开交互报告](attention/1215_Attention拆分与长尾学习.html) · [下载复核包](attention/1215_Attention拆分与长尾学习_复核包.zip) · [离线使用说明](attention/README.md) · [120 组实测](attention/tables/matrix.csv) · [字段字典](attention/tables/README.md)

四种 Common 在真实 Q、K、V、O 上逐块检验。完整受控训练、真实问答与真实网页的分母分开。第三节切换分配方式，第七节重放同一镇不同职业的预测，第八节查看纯文本和有保护的选参。

- [研究问题](../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/anchor_cn.md) · [事前方案](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E01_attention_update/protocol.md) · [正式结论](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E01_attention_update/summary.md) · [执行日志](../../research/small-model-moe/main/explore/1215_attention_update_allocation/log.md)
- [表征与证据](attention/figures/01-jim.svg) · [首次写入](attention/figures/02-retention.svg) · [空白词元](attention/figures/03-pc2.svg) · [等量对照](attention/figures/04-end.svg) · [自学比例](attention/figures/05-alpha.svg) · [信号和波动](attention/figures/06-signal.svg)
- [投影选择](attention/figures/07-sites.svg) · [厨师的预测](attention/figures/08-cook.svg) · [恢复旧答案](attention/figures/09-recover.svg) · [幅度对照](attention/figures/10-scale.svg) · [真实网页](attention/figures/11-web.svg) · [旧题保护](attention/figures/12-guard.svg)
- [代码和复核入口](../../Projects/small-model-moe/code/1215_attention_update_allocation/README.md) · [真实 O 接入](attention/method/METHOD.md) · [包内校验清单](attention/SHA256SUMS) · [Drive 报告](https://drive.google.com/file/d/1H2D17U0r_Uj0kxyxcnL7g4EVyIgNEQhp/view?usp=drivesdk) · [Drive 复核包](https://drive.google.com/file/d/1pT6Ov6EU30XE3QV6BR52S9wxetoFP8SE/view?usp=drivesdk)

- [同职业的常规句和例外句用了哪些专家](attention-route-overlap.svg)。讲解补图。由 [S1 逐分支表](attention/tables/synthetic_results/syn-r2_arms.csv) 复算。取 O 混训结束时的 `mix_gate_self`、`mix_gate_samejob`、`mix_gate_cross`。以 12151 至 12154 四个世界等权平均。固定门取 F 等长专家臂，逐世界核对与普通随机门相同。普通可学门来自另训基线。路由的重合度无法代替实际迁移测量。

## 先前的研究讨论

[原对话](chatgpt-conversation://6b1f7c54-2a80-83e8-8021-b49728e11203) · [第一轮研究报告](https://drive.google.com/file/d/1yowIsAY92A_iBxQki25PtTtsZsK5L_j9/view) · [V5 原推导](https://drive.google.com/file/d/1qBSNs4vY5yHXQRZ5dLb-dY8a-3DOYMgJ/view) · [问题 11](../../research/small-model-moe/main/problem_anchors/11_compositional_routing/anchor_cn.md)

- [两种分工给出完全相同的预测](two-ways-to-share.svg)。教学示例。固定路由并让专家权重和为 1。共享读出的分数由 +3 改成 −2，同时给每个专家补上 5。普通镇和例外镇的完整预测都不变。图中分数是为说明等式而设定的数值。
- [额外专家计算与长尾正确率](expert-cost-and-quality.svg)。按原对话最后一条回复第三节重绘。上图按每词元两层、每次选两位专家，把报告中的矩阵乘加数按等成本的输入和输出映射分段。下图为两个规则世界、三个种子的六对均值。未取得该轮逐次运行表，未独立重跑。25% 指额外专家矩阵乘加的降幅。

[文件校验](SHA256SUMS)

## Attention 拆分的双线工作安排

- [Agent 指令 · 合成自然语言与学习规则](1215_Agent_Prompt_合成语言中的注意力拆分.md)。控制证据读取与答案写回，验证四种公共定义和更新归属。
- [Codex 指令 · 四卡与真实文本](1215_Codex_Prompt_四卡真实文本注意力拆分.md)。在独立真实文本上核对同一组假设，定位 Q、K、V、O。两份指令起草时尚未启动训练。后续按研究者授权执行第二份，结果见上方 E01。
- [按词频比较能量与强激活](frequency-energy-L23.svg)。依据 [L23 Attention 输出原始分箱](../../research/small-model-moe/main/explore/1208_token_frequency_pca/figures/L23_attention_out.csv)的 pooled、all、PC1 复算。每档总能量为档内留出词位数乘平均标准化投影平方，分母为全部六档之和。强激活率的分母只取本档词位。参见[原任务口径](../../research/small-model-moe/main/explore/1208_token_frequency_pca/readout_cn.md)和[组内 SD-MoE 正式论文](https://proceedings.mlr.press/v306/huang26i.html)。

## 从组会讨论到下一步检验

[找到证据以后，哪些细节还得保住？](task_conditioned_attention/index.html) 从真实名册题的删字段对照出发。交换医生和钢琴演奏家的徽章，区分找对人、保留细节和改变参数。固定题面推导与真实问答的波动分开计算。页面列出 12 月 14 日两份勘误转写的时间点、V5 与各实验的数据配比，以及尚未执行的检验建议。

- [名册字段对照](task_conditioned_attention/01-roster.svg) · [双位置教学算例](task_conditioned_attention/02-badges.svg) · [反序问答的同题信号与波动](task_conditioned_attention/03-ratio.svg) · [V 的单步收益分解](task_conditioned_attention/04-update.svg)
- [名册原表](../1214/meeting_report/v5/data/roster-fixed-drop.csv) · [徽章题面](../1214/meeting_report/v5/data/badge-768.jsonl) · [问答波动](attention/tables/real_results/noise.csv) · [步长对照](attention/tables/real_results/steps.csv) · [组合路由待审方案](../../research/small-model-moe/main/experiments/11_compositional_routing/E01_roster_routing/protocol.md)

## Attention 参数有效秩与任务所需维度

[实验计划与会前待办](effective_rank_plan/plan_cn.md) · [切换六个训练终点和逐轮干预](effective_rank_plan/index.html) · [参数有效秩](effective_rank_plan/01-weight.svg) · [V 中段的分轮依赖](effective_rank_plan/02-v-middle.svg)

依据 12 月 15 日的会前对接和方法对话，区分常规规则、实际曝光和四种公共计算候选。页面复算旧单头模型的参数有效秩与 135 个预测对照。保留多少维才能守住任务质量，是新草案准备回答的问题。没有启动新的训练或模型测量。

## 共享计算、跨镇更新与逐轮功能

[一分钟主讲与备答](rank_results/brief.md) · [离线交互图](rank_results/index.html) · [同职业更新](rank_results/01-conflict.svg) · [首末轮保留维数](rank_results/02-loop.svg) · [过程与证据](../../research/small-model-moe/main/explore/1215_rank_function/log.md)

同一批四轮权重，单轮截断的代价随轮次变化。配平城镇、措辞与更新长度后，检查默认规则对例外答案的干扰。城镇模型只余常规续训后的终点，归入诊断。

[参数与功能数据](rank_results/boundaries.csv) · [城镇配对](rank_results/conflict.csv) · [真实问答与照抄](rank_results/qa.csv) · [全部表格索引](rank_results/tables.md)

## 同一套 Q 在四轮中的作用

[交互式逐轮讲解](four_loop/index.html) · [对照会议的进度与证据边界](four_loop/meeting.md) · [同一句话的四次干预](four_loop/01-hour.svg) · [分轮维数](four_loop/02-rank.svg) · [高低频差异](four_loop/03-feature.svg)

第 2、3 轮只有七档。切到四轮共同档位，V 都在 768 维过线。首末轮另有更细的结果。原始词位、全体损失、分组和门槛复算表见[进度页](four_loop/meeting.md)。
