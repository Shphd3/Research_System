# 当前判断卡
① QK 先共享，到冲突出现再拆，能否学到未在本文出现的预测？  
② [主线证据](../../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e97-out)。E97 实训验收。相同更新下查询门对 E59 的首见 +.000077，新搭配 +.006361，旧搭配 −.069558。  
③ 把原有首见收益归给步长和已有主干。局部冲突是否值得拆还未裁定。  
④ E99 固定第 5 层 1536 步的分化点，比较从头、随机层、同点打乱与共享。并行安排独立低曝光测量。无需你决定。  

## 1216 组会拆分线的续接

[会话记录](memory.md) · 01a27e01-aa37-7fb2-9715-8db9f5cfade0 · CURRENT · 2026-12-17 17:46 UTC · Codex Desktop。判断卡是导航。正式证据留在原处。

星宇只负责 MoE 拆分与 Gating。聚焦旧知识如何指导新预测功能的学习、存储及调用。12 月 18 日研究者调整为直接推进真实语言端到端，冻结末层不再是前置条件。按用户授权，本地合成，Reserved 全部作业总计最多四卡，小试另可用一至两张 5090 Spot。保持 [执行范围](../../../../docs/execution_envelope.md)，不修改协作者仓库，不提交或发布。SAE 分析与 V5 训练由本会话统一记录。研究者指定编码交给 GPT-6.2 Sol。

先读[问题 12.15](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_15_qk_interference_anchor.md)和[当日记录末次判断](../../../../research/small-model-moe/main/explore/1217_unet_moe/qk_interference.md)。复用[代码](../../../../Projects/small-model-moe/code/1217_unet_moe/)和[已核查数据及权重](/data/250010109/MoE_Router/experiments/1217_unet_moe/)。按运行名查每个 remote 目录的 release、acp_receipts、results 和终检。提交前须复核状态与总卡数。未核查的任务不能重复提交。运行中断只补不完整的配置，保留首次失败。完成时核对同起点、曝光、旧题分母和留出结果。
