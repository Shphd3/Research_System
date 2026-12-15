# Conversation Memory: 小模型 Attention 拆分与长程组合学习

Conversation name: 1130 小模型 Attention 拆分与长程组合学习
Conversation ID: 01a22b99-cdf1-7720-9e19-1c0ef0410627
Processed by: Codex (harness: Codex desktop; model: unknown)
Created at: 2026-11-30T09:22:01Z
Latest update at: 2026-11-30T14:31:52Z
Continues from: [1129 教师 SAE 与 Top-k](../1129-教师-sae-蒸馏与-top-k-低秩功能专家/memory.md) · [1125 V6 长尾动力学](../1125-V6长尾学习动力学/memory.md) · [1128 小模型研究](../1128-梳理小模型研究并创建项目/memory.md)
Environment: repo=/data/250010109/Research_System, exec=/data/250010109/MoE_Router, models=/data/250010109/model_cache, shared=/data/share

## 2026-11-30T09:22:01Z — 组会的模型选择与第一项判别

- Summary: 11 月 30 日讨论把长尾细化为常见步骤的少见组合，提出在中层 Attention 中给可复用关系分配独立参数。已梳理 Gemma 27B 表征观察、已有小模型后训练、约 0.6B rank-one 基座预训练三项用途。Qwen3-0.6B-Base 和零起算 L13 是 AI 建议。
- Current work: 已把附件原样存入项目、核对三条前序记录与冻结实验，并从逐题数据复核 Qwen 的三步关系反转失败。既有 E16 读末层 MLP 输入。新分支的参数化、因果门控、任务和训练收益为 Unknown。本轮完成文档与旧读数复核，新增运行数为 0。
- Next action: 先用旧题和新题族校准答案偏好，确定单步可答、组合会错的留出任务和成对评分。之后比较真实前缀与等负载错配对新增 Attention 分支的学习作用。架构选择和预算由研究者裁定。
- References: [组会逐字稿](../../../../research/small-model-moe/sources/meetings/1130-小模型讨论4-attention拆分-完整转写稿.md)定位原话，[原件校验清单](../../../../research/small-model-moe/sources/source_documents.tsv)保存附件哈希。[探索日志本轮条目](../../../../research/small-model-moe/main/explore/1128_feature_grouping/log.md#1130-中层-attention-拆分与长程组合学习)保存假设、架构歧义和判据，[关系题与反例](../../../../research/from-attention-to-search/main/experiments/A15/15_18_context_relation_organization_use/first_flow_v3/summary_cn.md)保存模型基线与适用范围。

## 2026-11-30T14:31:52Z — 协作写作与实验留痕

- Summary: 项目的规则用英文维护。组会、协作更新、最终报告和交接统一由 research-communication 承接，写作从初稿应用 anti-defensive-writing。已移除独立 sync gate 和 final report 入口。
- Current work: 协作 README 只导览，星宇的本轮正文集中在 report.md。重新核对了 5 亿 token 学生切换选路的即时损失 +0.2182 nat/token，原方案止于交接门槛。本轮整理已通过本地检查，未提交或推送。
- Next action: 若继续讨论 0.6B，先核对单步可解、组合易错的留出题。进入已授权实验时，Agent 自行互链 Anchor 与同一问题的日期日志，写明预测、实际运行、证据和失败或重试。后训练与从头预训练仍是两项独立的候选。
- References: [实验流程](../../../../docs/iteration_protocol.md) · [技能分工](../../../../docs/research_skill_roles.html) · [协作主报告](../../../../Projects/small_model/users/XingyuDeng/report.md) · [Attention 讨论与证据](../../../../research/small-model-moe/main/explore/1128_feature_grouping/log.md#1130-中层-attention-拆分与长程组合学习)
