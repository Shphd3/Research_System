# Conversation Memory — Loop、共享 KV 与上下文路由的冻结表征分析

Conversation name: 1210-小模型｜Loop、共享 KV 与上下文路由的冻结表征分析
Conversation ID: `01a25fec-8831-7230-82b9-6263cf4f4972`
Processed by: Codex (harness: Codex desktop, model: gpt-6.2-sol)
Created at: 2026-12-10T12:52:34Z
Latest update at: 2026-12-10T12:52:34Z
Continues from: [1205 循环与共享 KV 的工作记录](../1205-小模型训练-6-loop-transformer-与共享-kv/memory.md)
Environment: `repo=/data/250010109/Research_System` · `exec=/data/250010109/MoE_Router` · `attachments=/root/.codex/attachments/e374f0da-cfb2-4dfa-b1fd-c33f55b35c2d`

## 2026-12-10T12:52:34Z — 完成首轮冻结表征分析

- Summary: 长期目标是提高依赖语境的长尾学习效率。候选思路是反复使用参数、让后续计算读共享 KV，再根据语境选择细粒度专家。目前用户要求先理解机制。会议所说的 alignment 是粗语境能否指回正确的细节位置。R1 测逐层信息与功能，R2 测 K/V 的独立压缩和复用代价，R3 测固定词面、位置和事实下交换语境后的定位。
- Current work: Qwen3-0.6B-Base 的 M2D2、ProofWriter 和两套独立模板的配对检索均已完成。报告与 Anchor 拥有具体数字。影响下一轮的是，给定真实语境组时深层读取可达 95.5%，当前预测语境组为 72.3%，原生直接读取为 80.5%。L13 Key 可部分映射到 L19，L3 的结果弱于其置换对照。真实长章节、路由收益和训练效率仍待验证。
- Next action: 用户讨论结果后，优先判断能否在真实有章节或模块边界的文本上，用同一深层细读头和固定候选预算提升语境覆盖与细节命中。训练与架构尚待研究者决定。晚期 Common 重叠推导同步保留共享大／小稠密与分离 QKV 三个对照，并沿用完整输入的条件化读取。A 是公共项造成的分差，参数更新投影比例与真实达标 token 比需要各自证据。
- References: [冻结表征报告](../../../../research/small-model-moe/main/explore/1210_frozen_context_kv/2026-12-10_冻结模型的逐层表征与语境检索.md) · [Anchor](../../../../research/small-model-moe/main/problem_anchors/07_frozen_context_kv/anchor_cn.md) · [执行日志与回执](../../../../research/small-model-moe/main/explore/1210_frozen_context_kv/log.md) · [1209-[DR]-Loop相关工作](chatgpt-conversation://6b1960e5-4e18-83ea-8a0d-234a7abc28ce) · [1209-完善长尾推导建模](chatgpt-conversation://6b1a6e31-4a94-83e8-b50e-165268562687)
