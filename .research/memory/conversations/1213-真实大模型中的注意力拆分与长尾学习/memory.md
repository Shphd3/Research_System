# Conversation Memory: 真实大模型中的注意力拆分与长尾学习

Conversation name: 1213-真实大模型中的注意力拆分与长尾学习
Conversation ID: `01a26f26-d9f4-76c1-b17b-07d3d5776d67`
Processed by: Codex (harness: Codex desktop; model: gpt-6.3-astra)
Created at: 2026-12-13T11:29:46Z
Latest update at: 2026-12-13T11:29:46Z
Continues from: [1210 长尾学习效率 v1 的参数实测](../1210-长尾学习效率-v1-公共分差与-qkv-更新重叠/memory.md)
Environment: `repo=/data/250010109/Research_System` · `exec=/data/250010109/MoE_Router` · `attachments=/root/.codex/attachments/3e21f935-2072-4d4f-9b47-3c946c13de7b` · `v1=/root/.codex/attachments/52854b6b-6ffc-4eb2-b368-1f0b8344b6d2`

## 2026-12-13T11:29:46Z -- 从理论推导到真实语料上的长尾学习

- Summary: 研究者希望逐项检验注意力拆分的理论推导在真实大模型处理自然语言时能解释什么，进而理解低频知识为什么学得慢、学到后能否保住。核心比较是在公共能力、数据和计算预算可比时，拆分哪些注意力参数能让模型比调优后的共享模型更早、持续地用对低频证据。拆分是否有益仍是开放问题。
- Current work: 本轮完成对话初始化和既有证据核对。v1 假设公共输出在一阶上严格不变。实际训练允许公共预测改变，更新方向重叠也可能让两组同时受益。已按原统计口径核对 [8B L28 单步读数](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/qwen8/L28/one_step.json) 和[逐题记录](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/qwen8/L28/step_per_query.npz)。公共均值和逐题损伤需分别报告。旧面板按页面热度分层，真实训练语料中需要某条证据的预测位置占比仍待估计。合成任务的效率倍率、冻结模型的证据读取、真实单步改善和多步学习收益分开判断。本轮未启动模型、训练或远程作业。
- Next action: AI 建议先检验“学到的一步能否留下来”。从同一检查点分两路，一路先做一次长尾更新，另一路跳过，随后两路按同一顺序学习相同公共批次。以独立留出集比较长尾损失差和公共逐题损伤。若初次收益明确又逐渐缩小，支持后续公共训练抵消部分收益。若差距保持，优先查其他簇的平均影响、批间波动与分块步长。再比较共享前向只调更新、拆分部分参数、改变注意力归一化各自的增益。最终用达到并保持同等质量所需的有效训练词元裁定，另核算计算量与耗时。这是待讨论的方案，附件中的执行要求、阈值和历史授权均未转为本轮决定。
- References: [项目导航](../../../../PROJECTS.md) · [本次启动材料](/root/.codex/attachments/3e21f935-2072-4d4f-9b47-3c946c13de7b/真实语言模型注意力拆分_研究启动Prompt.md) · [交接包与原索引](../../../../daily_research_reports/1212/README_cn.md) · [v1 原推导的 A5 与 A7](/root/.codex/attachments/52854b6b-6ffc-4eb2-b368-1f0b8344b6d2/共享与分离长尾学习效率_v1.md) · [问题 08 与 E01–E04 的证据范围](../../../../research/small-model-moe/main/problem_anchors/08_common_tail_attention_overlap/anchor_cn.md)。
  - 真实模型与合成对照分别查 [E01 日志](../../../../research/small-model-moe/main/explore/1210_common_tail_attention_overlap/log.md)、[E01 数据口径](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E01_uncentered_v1_measurement/detailed.md)、[E02/E03 合成任务](../../../../research/small-model-moe/main/explore/1211_common_tail_synthetic_overlap/log.md) 和 [E04 公共起点未达标的自然语言检索器](../../../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E04_natural_retrieval/summary.md)。
  - 另见[问题 07 的 Q/K/V 替换](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E02_qkv_interchange/summary.md)。该实验检验已有模型如何读取事实。句内 KV 合并另由原研究线推进。
