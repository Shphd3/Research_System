# Conversation Memory: 长程推理的低秩结构与中层 Attention 桥接

Conversation name: 1130 长程推理的低秩结构与中层 Attention 桥接
Conversation ID: 01a22d01-57ed-7703-9f91-7ea25279e1e5
Processed by: Codex (harness: vscode; model: gpt-6.2-sol)
Created at: 2026-11-30T15:15:22Z
Latest update at: 2026-12-01T17:37:00Z
Continues from: [1130 组会与 Attention 拆分](../1130-小模型-attention-拆分与长程组合学习/memory.md)
Environment: repo=/data/250010109/Research_System, exec=/data/250010109/MoE_Router, bucket=/mnt/bucket, shared=/data/share

## 2026-11-30T15:15:22Z — 建立 Round 1

- Summary: 在冻结的两个 Qwen 基座上检验局部操作与依赖边的低秩复用、多步组合新颖度和中层 Attention 的参数谱分工。ProofWriter 提供金标控制，OpenThoughts-114k 提供自然推理先导。用户要求定位至少 10 个实际错误步骤并展示真实案例。
- Current work: 已创建问题 Anchor 和阶段 0 日志。模型与字典的缓存、接口和 SHA256 正在核验，数据依赖项须先在本地通过审计。H4 的独立判据待确认。
- Next action: 完成当前资产审计，按每套数据的门禁结果各自决定是否构建面板。
- References: [问题 Anchor](../../../../research/small-model-moe/main/problem_anchors/02_long_range_reasoning/anchor_cn.md) · [Round 1 日志](../../../../research/small-model-moe/main/explore/1130_long_range_reasoning/log.md) · [项目索引](../../../../PROJECTS.md)

## 2026-11-30T15:23:38Z — 完成阶段 0，等待数据缓存

- Summary: 两套模型、全 24 层 Qwen-Scope、A22 与末层补充的资产身份和接口已核验。Qwen3.5 的中层 softmax Attention 用 L11/L15，L7/L19 作对照。两个模型的投影静态 SVD 已完成。
- Current work: Round 1 两套数据在已查本地缓存中均未找到，数据面板与前向均未运行。谱能量有结果，真边注意力、留出表征、模型错误案例和三图待测。H4 的独立判据待确认。
- Next action: 核验先到位的数据本地路径、版本和必需字段。通过后按任务族锁定该面板的发现集与留出集，并验证因果前缀下的逐步行为读数。另一面板独立等待其数据。
- References: [资产审计](../../../../research/small-model-moe/main/explore/1130_long_range_reasoning/asset_audit.md) · [研究日志](../../../../research/small-model-moe/main/explore/1130_long_range_reasoning/log.md) · [问题 Anchor](../../../../research/small-model-moe/main/problem_anchors/02_long_range_reasoning/anchor_cn.md) · [阶段报告](../../../../research/small-model-moe/main/explore/1130_long_range_reasoning/round1_long_range_report.md)

## 2026-11-30T17:04:20Z — 完成 Round 1 冻结分析与小模型 SAE 查找

- Summary: 用户授权后下载并校验 ProofWriter 与 OpenThoughts 指定分片，两个模型各完成两块面板。ProofWriter 找到可复核的共同错误。知识更新和 H1–H5／Attention 证据归 Round 1 报告及 Summary。
- Current work: 交付表征、Attention、行为与字典能量 CSV 和三图。自然轨迹原文算式未测出错误，无法分析这一子集的失败边。另已审计 <1B 的公开字典候选，包括 Qwen3-0.6B-Base L14/L21 和 Qwen3.5-0.8B-Base L5/L11/L17。候选来自发布接口检查。
- Next action: 由研究者裁定是否先在 ProofWriter 的共同失败题上比较真前提替换与匹配非边替换，并决定是否用 0.8B L11 作复核。方案与边界以 Anchor 为准。
- References: [Round 1 报告](../../../../research/small-model-moe/main/explore/1130_long_range_reasoning/round1_long_range_report.md) · [实验日志](../../../../research/small-model-moe/main/explore/1130_long_range_reasoning/log.md) · [问题 Anchor](../../../../research/small-model-moe/main/problem_anchors/02_long_range_reasoning/anchor_cn.md) · [资产查找](../../../../research/small-model-moe/main/explore/1130_long_range_reasoning/asset_audit.md)

## 2026-12-01 · Round 3 延续

从 [E03 Summary](../../../../research/small-model-moe/main/experiments/02_long_range_reasoning/E03_nonlexical_mlp_trace/summary.md) 和 [主报告](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round3_nonlexical_mlp_trace/round3_report.md) 恢复。两模型的原错题、无重合新题和自然题必须分别引用。比较旧头时使用相同的错题分母；自然传递须查同批 FP32 空分母。后续架构选择仍待研究者裁定。

## 2026-12-01T17:37:00Z　E03 实体两跳训练交付

训练主线已转到 1130 讨论的长尾数据效率。实体任务的 30 个微型模型、3 个 0.6B 共同课程与 18 个迁移专家模型均完成。两个规模应分别汇报，微型门控能分族而读取能力接近机会值，0.6B 的中间层 Q/O 赢过末层读出，真实分组与共享、同负载随机的差值尚不明确。研究者要求每次逐项交代数据、两种模型、路由、谱与语言保持。后续是否投入分族训练取决于严格同预算的稀有学习曲线。05 通用秩一底座预训练继续暂停。

[正式记录](../../../../research/small-model-moe/main/experiments/03_spectral_attention_training/E03_entity_routing/summary_cn.md) · [执行日志](../../../../research/small-model-moe/main/explore/1202_entity_routing/log.md) · [E03 报告与案例](/data/250010109/MoE_Router/experiments/1202_entity_routing/results/summary_1203_cn.md) · [E02 SAE 详报与图](/data/250010109/MoE_Router/experiments/1202_twohop_sae_routing/detailed_1202_sae_cn.md)
