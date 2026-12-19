# 小模型怎样学会长尾

目标是在总体质量受控时，让稀有词和组合更早学会。先问目标词依赖什么信息，再定位模型在哪一步没有取得、使用或保留这些信息。下面按问题导航，编号沿用原记录，不代表优先级。

| 需要判断的环节 | 原问题与可直接核对的证据 |
|---|---|
| 常规更新会让例外多学几次，拆哪里能省回来 | [两阶段目的与审核点](main/explore/1215_tail_acquisition/log.md) · [E03 习得干扰草案](main/experiments/12_attention_update_allocation/E03_acquisition/protocol.md) · [E04 定向拆分草案](main/experiments/12_attention_update_allocation/E04_selective_updates/protocol.md) |
| 常用输入需要不同答案，谁来更新 | [12 Attention 更新归属](main/problem_anchors/12_attention_update_allocation/anchor_cn.md) · [E01 主对照](main/experiments/12_attention_update_allocation/E01_attention_update/summary.md) · [E02 单头结果](main/experiments/12_attention_update_allocation/E02_single_head/summary.md) · [E02 单头方案](main/experiments/12_attention_update_allocation/E02_single_head/protocol.md) · [实测图解](../../daily_research_reports/1215/attention/1215_Attention拆分与长尾学习.html) |
| 已有能力如何帮助低频组合 | [11 已有能力与分发](main/problem_anchors/11_compositional_routing/anchor_cn.md) · [交互名册](../../daily_research_reports/1214/compositional-routing/index.html) · [E01 四组对照，待审核](main/experiments/11_compositional_routing/E01_roster_routing/protocol.md) |
| 容量能否换成样本效率 | [01 宽度与专家数](main/problem_anchors/01_conditional_capacity/anchor_cn.md) · [首次对照](main/experiments/01_conditional_capacity/E01_narrow896_shared_fine/summary_cn.md) · [后续等质量比较](main/explore/1128_feature_grouping/log.md#11-月-29-日--同一-a0-的监督读出秩检验) |
| 远端证据如何到达预测位置 | [02 长程桥接](main/problem_anchors/02_long_range_reasoning/anchor_cn.md) · [07 语境与细节](main/problem_anchors/07_frozen_context_kv/anchor_cn.md) |
| 句内信息能否共享 | [E01–E03 实验索引](main/experiments/07_frozen_context_kv/README.md) · [实测图解](../../daily_research_reports/1213/E03/report.html) · [按句与错位对照](main/experiments/07_frozen_context_kv/E03_sentence_value_pooling/summary.md) |
| 共享计算是否真的有用 | [03 组合共享](main/problem_anchors/03_spectral_attention_training/anchor_cn.md) · [已给终点与完整查表](main/experiments/03_spectral_attention_training/E01_two_hop_training/summary_cn.md) · [另一任务中的反例](../from-attention-to-search/main/explore/1209_a17_operation_routing/log.md#跨任务复核) |
| 表征差异能否指导参数改造 | [06 词频与主方向](main/problem_anchors/06_token_frequency_spectrum/anchor_cn.md) · [04 独立 Q/K](main/problem_anchors/04_independent_qk/anchor_cn.md) |
| 公共信息什么时候帮助长尾 | [08.02 Common 能否帮助选中长尾证据](main/problem_anchors/08_common_tail_attention_overlap/subanchors/08_02_common_guided_selection_anchor.md) · [E10 两个开发模型的检索结果](main/experiments/08_common_tail_attention_overlap/E10_common_guided_selection/summary.md) · [E10 形成、选择与跨轮干预方案](main/experiments/08_common_tail_attention_overlap/E10_common_guided_selection/protocol.md) · [08.01 公共计算复用](main/problem_anchors/08_common_tail_attention_overlap/subanchors/08_01_common_tail_function_anchor.md) · [08 公共分差与更新重叠](main/problem_anchors/08_common_tail_attention_overlap/anchor_cn.md) · [注意力共享与拆分的图解和实验提案](main/research_notes/1213_attention_learning/README.md) · [自然语言共同起点](main/explore/1211_natural_retrieval/log.md) · [H07 后续公共更新](main/problem_anchors/10_loop_mechanisms/H07_update_overlap/anchor_cn.md) |
| 循环如何利用历史 | [05 共享层容量](main/problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [09 历史与路由](main/problem_anchors/09_history_readout_routing/anchor_cn.md) · [10 十二个机制问题](main/problem_anchors/10_loop_mechanisms/anchor_cn.md) · [H05 串联两条线](main/problem_anchors/10_loop_mechanisms/H05_context_router/anchor_cn.md#跨实验复核) |

## 追到原始记录

从 [Anchor](main/problem_anchors/) 进入[跑前预测和实际过程](main/explore/)，再查[命名实验](main/experiments/)和运行回执。同名 E 编号要带上所属问题和目录名。回到[科研流程](../../docs/iteration_protocol.md)看怎样更新认识。

[代码与复现](../../Projects/small-model-moe/README.md) · [理论原件](sources/theory/README.md) · [会议来源](sources/meetings/) · [前两轮研究](main/research_notes/1128_prior_work.md) · [教师路由历史对照](/data/250010109/MoE_Router/experiments/1127_qwen_hd4_oracle/runs/formal/Qwen-HD4-Oracle/paired_3000000000.csv) · [11 月 28 日组会](../../daily_research_reports/1128/meeting_report/feature_grouping_cn.md) · [11 月 29 日记录](../../daily_research_reports/1129/README_cn.md) · [历史与校验](history/README.md) · [协作仓来源](../../Projects/small_model/users/) · [系统项目表](../../PROJECTS.md)

本地完整工作区包含尚未纳入 Git 的记录和独立仓库。换机器时先核对来源是否可用。[访问说明](../../docs/project_access_cn.md)
