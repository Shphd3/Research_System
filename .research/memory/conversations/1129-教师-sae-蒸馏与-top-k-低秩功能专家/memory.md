# Conversation Memory: 教师 SAE 蒸馏与 Top-k 低秩功能专家

Conversation name: 1129-教师 SAE 蒸馏与 Top-k 低秩功能专家
Conversation ID: 01a22750-fc15-7962-b52d-85362b39d526
Processed by: Codex (harness: Codex desktop; model: unknown)
Created at: 2026-11-29T14:26:19Z
Latest update at: 2026-11-30T08:43:06Z
Continues from: ../1128-梳理小模型研究并创建项目/memory.md
Environment: repo=/data/250010109/Research_System, exec=/data/250010109/MoE_Router

## 2026-11-29T14:26:19Z -- 从教师重建推进到原生 NLL

- Summary: 本对话前一轮完成 SAE 组合、候选低秩专家与线性桥的离线检验，证据由探索日志和执行报告承载。研究者现选择 E=8、共享秩 64 的双轨 Top-k 对照。
- Current work: 复用文档级切分和冻结 Qwen3/E16，离线平衡拟合，将各臂输出送回教师原有残差、最终归一化和词表头。学生训练不在本轮范围。
- Next action: 完成等激活秩和固定专家秩的配对 NLL，比较固定、随机、oracle 和 SAE 桥，记录是否支持 k>1。
- References: [探索日志](../../../../research/small-model-moe/main/explore/1128_feature_grouping/log.md) · [前轮报告](/data/250010109/MoE_Router/experiments/1129_e16_functional_distill/report.md)


## 2026-11-29T14:38:54Z -- 完成双轨评估

- Summary: 两条 Top-k 轨道已完成冻结教师真实 NLL 回插评估。等激活秩下保留 Top‑1 作参考，低频 SAE 的多路 oracle 信号与实际可读出的收益分开，具体读数由探索日志和报告承载。
- Current work: 12 个配置、1,024 条冻结 EVAL 序列、序列配对区间、两张图及 SHA256 已落盘。科学采信、是否改变学生蒸馏或架构为 Unknown。
- Next action: 研究者裁定是否验证按冻结教师下一词代价生成的软目标。若继续，使用同激活预算和全局线性对照。
- References: [探索日志](../../../../research/small-model-moe/main/explore/1128_feature_grouping/log.md) · [执行报告](/data/250010109/MoE_Router/experiments/1129_e16_topk_distill/report.md) · [复现入口](../../../../Projects/small-model-moe/code/e16_topk_distill/README.md)

## 2026-11-30T08:43:06Z -- HD4 因果补测与四卡 Spot 续接

- Summary: 主问题是稀有目标与低频 SAE 档的预测优势能否持续。500M→3B 的共同留出优势回吐 86.7%。冻结分支干预显示 L7 叶／根置零代价比从 16.7% 降至 5.6%，但叶的绝对干预代价还在增加。早期收益如何分给教师映射与确定性冷启动，以及放权能否保住长尾优势，仍为 Unknown。教师蒸馏相关的旧结果继续由同一探索日志的对应小节承载。
- Current work: 原四卡 Spot 作业 `pt-soen7t4g` 在四卡实机预检后被复用训练器内旧 H100 断言终止，首次参数更新前退出，无可恢复 checkpoint。逐 rank 设备检查已修正，同规格单节点 4×RTX 5090 32 GB Spot 重提为 `pt-ygrv674t`。正式对照仍用原种子、训练数据顺序和冻结匹配置换。置换匹配建图事件边际，须检查实际训练负载。H100 历史对照的硬件差异保留在解释中。
- Next action: 按 [重提执行记录](/data/250010109/MoE_Router/experiments/1130_hd4_causal_followup/receipts/5090_spot_retry01/execution.md) 核对 worker、有限 loss、有效 token、Smoke 断点和 500M 正式读数。500M 用 1,024 条相同 EVAL 序列配对统计优势保留率与长尾。短跑核验后才准做 500M 交接，瞬时总体 NLL 退化 <0.01 nat 才进入续训。历史固定 Oracle 缺同预算 1.5B 留出，3B 扩展条件为 Unknown。
- References: [探索日志与 Anchor 入口](../../../../research/small-model-moe/main/explore/1128_feature_grouping/log.md) · [共同留出轨迹](/data/250010109/MoE_Router/experiments/1130_hd4_oracle_decay/hd4_oracle_decay_diagnosis.md) · [分支干预和训练阶段报告](/data/250010109/MoE_Router/experiments/1130_hd4_causal_followup/hd4_causal_followup_report.md)。
