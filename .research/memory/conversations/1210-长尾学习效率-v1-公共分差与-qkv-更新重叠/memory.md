# Conversation Memory — 长尾学习效率 v1 的参数实测

Conversation name: 1210-长尾学习效率 v1｜公共分差与 QKV 更新重叠
Conversation ID: `01a2604b-0619-7730-b380-84d647248bf0`
Processed by: Codex (harness: Codex desktop, model: gpt-6.2-sol)
Created at: 2026-12-10T14:15:21Z
Latest update at: 2026-12-10T14:15:21Z
Continues from: none
Environment: `repo=/data/250010109/Research_System` · `exec=/data/250010109/MoE_Router` · `attachments=/root/.codex/attachments/52854b6b-6ffc-4eb2-b368-1f0b8344b6d2` · `shared_models=/data/share`

## 2026-12-10T14:15:21Z — 对齐已确认 v1 与真实模型的测量对象

- Summary: 研究者希望结合 Loop 的参数复用、YOCO 的 KV 复用和基于语境的 MoE 路由，让小模型保留已学的公共预测，并以更少数据学会依赖上下文的长尾事实。本轮承接已确认的 v1。理论保留 D10、D1、M1。M1 的 Common 与 Long-tail 分支都看完整输入，各用独立 QKV 与 Softmax，最后相加输出。v1 的达标倍率来自合成任务的递推。
- Current work: 两个待测量是 \(A\) 和 \(\kappa\)。\(A\) 是竞争位置减正确证据位置的公共分数差，用真实缩放后的 QK 分数估计，保留含公共分量的交叉项。至少同时看全上下文的证据注意力和答案损失。\(\kappa\) 的 v1 口径是先求各长尾簇的条件平均 QKV 梯度，再按簇频率汇总投影平方范数和总平方范数。逐样本梯度二阶矩对应另一聚合尺度。Common 参数敏感方向由独立 Common 样本的输出 Jacobian 估计。1209 提案中的经验 Fisher 可用作低秩代理，需在留出 Common 样本上验证。报告公共空间秩、长尾梯度有效维度和同秩随机对照。继续使用联合 QKV 的一个 \(\kappa\)。
- Current model candidates: 先用 Qwen3-0.6B-Base 校准，复用 1210 的 QKV 取值与成对语境样本。1209 草案的主模型是 Qwen3-8B-Base，Block24 主测，Block28 复核，层号从零起。已检查本地配置、五个权重分片和两层 QKV 的张量头部。A0 的 0.5B、19B、37B 有效预测词元里程碑有本地 manifest 和状态文件，可考虑用于同轨迹训练阶段比较。Qwen3-8B-Base 的本地副本提供最终基座。模型和数据选择是提案。资产未用于新实验。
- Next action: 确定公共预测保留集和真实语义长尾频率口径。用固定查询及候选位置的证据／竞争配对校准 \(A\)。在同一固定层读取 Common 敏感方向和长尾 QKV 梯度。对同批样本比较原始和投影的 SGD 单步更新，检查两组独立留出损失，再决定共享、投影共享、完整分离 QKV 的同起点续训。用同一 Common 保留门槛和长尾目标比较达标词元。将训练数据量和计算量各自报告。结合 Loop 和共享 KV 时，固定循环次数与缓存预算，检查语境覆盖和精确证据命中。参数实测、干预、续训均待执行。
- References: [已确认理论 v1，测量定义与附录](/root/.codex/attachments/52854b6b-6ffc-4eb2-b368-1f0b8344b6d2/共享与分离长尾学习效率_v1.md) · [1209 讨论和独立实测草案](chatgpt-conversation://6b1a6e31-4a94-83e8-b50e-165268562687) · [1210 冻结语境和 KV 的 Anchor](../../../../research/small-model-moe/main/problem_anchors/07_frozen_context_kv/anchor_cn.md) · [1210 冻结实测及配对对照](../../../../research/small-model-moe/main/explore/1210_frozen_context_kv/2026-12-10_冻结模型的逐层表征与语境检索.md) · [循环模型证据](../../../../research/small-model-moe/main/problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [A0 训练轨迹与架构](/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline/README_cn.md) · [Qwen3-8B-Base 本地配置](/data/share/Qwen3-8B-Base/config.json)。
