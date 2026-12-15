# Conversation Memory: 1202 小模型 Q/O 检索训练与四卡 H100 验证

Conversation name: 1202 小模型 Q/O 检索训练与四卡 H100 验证
Conversation ID: 01a232ba-091b-7703-8e71-ccb1eaae9869
Processed by: Codex
Created at: 2026-12-01T17:52:59Z
Latest update at: 2026-12-01T18:03:33Z
Continues from: [E03 原对话](../1130-长程推理的低秩结构与中层-attention-桥接/memory.md)

## 2026-12-01T17:52:59Z　确认目标并建立本轮记录

用户要求本地验证，随后提交单节点四张 H100 reserved，等待真实训练运行。E03 已完成，0.6B 的中间层 Q/O 优于仅改读出，规则分组相对共享的优势仍待验证，通用语言建模存在退化。本轮首发采用共享 Q/O 和语言保持训练。已通过应用接口设置并读回当前对话标题，打开正式协议和本轮实验日志。资源、实现与数据三项正在并行核实。

[训练记录](../../../../research/small-model-moe/main/explore/1202_qo_training/log.md) · [协议](../../../../research/small-model-moe/main/experiments/03_spectral_attention_training/E04_qo_training/protocol.md)

## 2026-12-01T18:03:33Z　完成本地双路核验，暂缓远程训练

用户在确认选项中指定本轮先看附件 HTML 与核验结果，暂缓四卡提交。E04 基于真实 0.6B 的本地单卡分区 smoke、四进程 CPU 梯度等价及恢复通过，留有正式执行入口。没有创建 E04 远程训练作业。附件谱双路与 E04 是独立实现；附件为 Q/K/V 分两路，Q/O 分专家，原上传单文件与 ZIP 内原件哈希一致。已在 8 层 A0 和 28 层随机权重 Qwen 上验证可执行分支；在真实官方 Qwen L13 做了单层首奇异方向重放。默认 20 步从零秩起步无法自然通过第一次稳定抽取，Qwen 配置还需匹配的原生 cosine 检查点与训练数据。

[附件验证报告](/data/250010109/MoE_Router/experiments/1202_qo_training/attachment_audit/verification_cn.md) · [交互演示](/data/250010109/MoE_Router/experiments/1202_qo_training/attachment_audit/qkv_attention_cn.html) · [E04 单卡恢复](/data/250010109/MoE_Router/experiments/1202_qo_training/receipts/mig_resume_smoke.json) · [四进程梯度](/data/250010109/MoE_Router/experiments/1202_qo_training/receipts/ddp_smoke.json)

## 12 月 2 日 03:08 北京时间 · E05 四卡准入监督结束

研究者此轮明确选择 A0 上的 L2–L5 Rank-One 双路与残差四叶 Q/O，单节点四卡 Reserved。R03 的 A0 正式参照为 3815 步、1000079360 词元；50B 为其共享母线与 LR 日程上限。七项验收和五步正式数据配置预检均已通过。真实首步 Q/O 叶有任务梯度，路由首步只有负载均衡梯度。2026-12-02 02:28:52–03:08:52 北京时间，ACP 创建阶段连续返回 MEMBER_QUOTA_EXCEEDED，零个 ID，正式更新零步。没有排队或继续重试的后台任务。[E05 运行记录](/data/250010109/Research_System/research/small-model-moe/main/explore/1202_a0_mid_split/log.md) · [配置与回执](/data/250010109/MoE_Router/experiments/1202_a0_mid_split/submission_receipt_cn.md)
