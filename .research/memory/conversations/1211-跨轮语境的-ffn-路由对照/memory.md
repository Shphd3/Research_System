# Conversation Memory — 跨轮语境的 FFN 路由对照

Conversation name: 1211-跨轮语境的 FFN 路由对照
Conversation ID: `01a260ec-db77-70a3-9d3a-8d90155f0ff0`
Processed by: Codex (harness: Codex desktop, model: gpt-6.2-sol)
Created at: 2026-12-10T17:15:27Z
Latest update at: 2026-12-10T20:20:42Z
Continues from: [冻结表征分析（共享工作区）](/data/250010109/Research_System/.research/memory/conversations/1210-小模型-loop-共享-kv-与上下文路由的冻结表征分析/memory.md)
Environment: `repo=/data/250010109/Research_System` · `exec=/data/250010109/MoE_Router`

## 2026-12-10T17:15:27Z — 建立独立实验记录

- Summary: 用户授权基于 K1 V3 运行零、真实、乱配三种语境路由，训练后完成 D1–D3。一次只用本机 H100 MIG 或单张 H100 Reserved。
- Current work: 已固定上游提交及历史结果。正在核验原始数据、依赖与训练门禁。
- Next action: 完成输入和等价性资格检查，依次训练 seed 0 的 A0、A1、A2，保留对齐的检查点和留出比较。
- References: [Anchor](../../../../research/small-model-moe/main/problem_anchors/09_history_readout_routing/anchor_cn.md) · [Protocol](../../../../research/small-model-moe/main/experiments/09_history_readout_routing/E01_ffn_router_context/protocol.md) · [日志](../../../../research/small-model-moe/main/explore/1211_history_readout_routing/log.md)

## 2026-12-10T17:30:55Z — 数据分支与首轮故障

- 用户批准用重建 DCLM 数据匹配三组。采用 Gemma 词元，重建 16,384 词表和 512 长度的面板。上游历史值只提供参照。
- 首次 A0 作业 `pt-0d2h7dck` 获得一张完整 H100 Reserved，完成 45 步后停滞并已提交停止请求。该批无计划检查点，仅作故障记录。相同数据上的同步排障正在本机 H100 MIG 运行。
- 下一步核实时序与故障位置，在相同修复路径上从头依次运行 A0、A1、A2。[执行日志](../../../../research/small-model-moe/main/explore/1211_history_readout_routing/log.md) · [持久产物](/data/250010109/MoE_Router/experiments/1211_history_readout_routing)

## 2026-12-10T17:44:51Z — A0 重试通过前两个里程碑

- 本地同步回放在存在空专家时停滞。只将非空专家送入 grouped GEMM 后，通过满形状 128 步和空专家算子的输出/梯度对照。三个条件共用 `release_active`。
- A0 重试 `pt-doy1sc11` 获得一张完整 H100，已验证前两个正式里程碑。第 1,000 步固定面板总体 CE 3.79598，尾桶 8.38689。A1、A2 尚待依次提交。
- 续接入口为运行目录下 `acp_receipts/certificate-a0-r1.md` 和 `seed0/A0/curve.jsonl`。完成当前作业后，使用同一发布依次执行 A1、A2，再运行冻结诊断并写 Summary。

## 2026-12-10T18:25:10Z — A0 已完成，A1 已过 2,000 步

- A0 重试 `pt-doy1sc11` 已 `SUCCEEDED`。全量留出总 CE 3.533028，尾桶 7.725962，分别基于 1,046,528 和 10,369 个目标。训练 3,000 步，累计 98,112,000 个有效目标。
- 本地半卡已完成冻结 A0 的 D1/D2。自然文本主题读出从 L0 18.0% 到 L9 43.0%，固定后缀两个端点均为 24.2%。L9 中 KV3 得到的注意力概率质量小于 KV6，屏蔽后带来的 CE 增量更大。完整条件、样本与区间见 [实验详细记录](../../../../research/small-model-moe/main/experiments/09_history_readout_routing/E01_ffn_router_context/detailed.md)。
- A1 `pt-zydvdxwk` 领取一张完整 H100，已过 2,000 步。核验它成功后，提交唯一单卡 A2，以同一 `release_active` 执行四跳供体策略。A1 终点可单独启动 D3，A2 结束后补齐负载和前向耗时。训练或报告工作以持久日志为准。

## 2026-12-10T19:02:00Z — seed 0 完成并开始独立复核

- seed 0 三组作业 `pt-doy1sc11`、`pt-zydvdxwk`、`pt-k8j2gg6f` 均成功，冻结 D1–D3 和三组前向计时完成。A1 的尾桶 CE 比 A0 低 0.03313，比 A2 低 0.02098。后者的 95% 区间上界为 −0.00015。两个总体 CE 区间跨零。
- 32 对保持后缀的远端语境干预保留 91.4%–96.1% 的 Top-4，CE 几个区间都跨零。等数替换专家使 L6/L9 锚点 CE 上升。报告收录实际对照、分母和四张图。[seed 0 报告](../../../../research/small-model-moe/main/experiments/09_history_readout_routing/E01_ffn_router_context/summary.md)
- 原方案允许资源足够时做 seed 1 配对复核。A0 `pt-4wdr2nn9` 已获一张 H100 并通过首步。代理 `/root/routing` 负责监控和验收后依次提交 A1、A2。接续优先核查 `acp_receipts/seed1_execution.md`、`seed1/*/metrics.json` 和 `paired_seed1.json`，避免重复提交。

## 2026-12-10T20:20:42Z — 实验完成，等待研究者审核

- 两个种子各三组训练全部完成。每组单张完整 H100 Reserved，按 A0、A1、A2 顺序。冻结诊断用本机 H100 MIG。六个正式作业终态和二十四份检查点通过验收。
- Seed 0 A1 尾桶相对 A0/A2 分别 −0.03313/−0.02098 nats。Seed 1 对应 +0.00790/−0.00884，区间均跨零。Seed 1 只有 A0 在 98.112M 有效目标观察点达到锁定的同谱系门槛。
- 两个种子都测得 L6 屏蔽 KV6 或等数替换专家增加 CE，L9 的具体槽位依赖随初始化改变。后续设计判断交研究者审核。完整证据以 [报告](../../../../research/small-model-moe/main/experiments/09_history_readout_routing/E01_ffn_router_context/summary.md)、[详细记录](../../../../research/small-model-moe/main/experiments/09_history_readout_routing/E01_ffn_router_context/detailed.md)、[日志](../../../../research/small-model-moe/main/explore/1211_history_readout_routing/log.md) 为准。
