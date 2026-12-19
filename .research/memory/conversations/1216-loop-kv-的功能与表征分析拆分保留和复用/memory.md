# Conversation Memory: Loop KV 的功能与表征分析

Conversation name: 1216-Loop KV 的功能与表征分析、拆分、保留和复用
Conversation ID: 01a27d36-4410-71e1-9267-41fde26509ea
Processed by: Codex (harness: Codex; model: gpt-6.3-astra)
Created at: 2026-12-16T04:59:44Z
Latest update at: 2026-12-16T05:04:22Z
Continues from: [1213 注意力拆分与长尾学习](../1213-真实大模型中的注意力拆分与长尾学习/memory.md)
Environment: repo=/data/250010109/Research_System · exec=/data/250010109/MoE_Router

## 2026-12-16T04:59:44Z -- 单独追踪跨轮的键和值

- Summary: 研究者把这条对话用于 Loop KV 的功能、表征、拆分、保留与复用。核心问题是哪些旧信息在后续轮次仍有用，以及如何保护少见证据的识别。
- Current work: 核对已有 R4 实测和可用于独立验证的开放权重。与另一条知识习得和更新分组的研究分开。现阶段仅检索和讨论。
- Next action: 核对候选模型的实际循环结构、K/V 生成位置和公开权重，讨论最小可比较干预。研究者指定 astra-neon，代码另议。
- References: [项目导航](../../../../PROJECTS.md) · [H02](../../../../research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H02_kv_factorial/anchor_cn.md) · [逐轮表征](../../../../research/small-model-moe/main/explore/1215_rank_function/log.md) · [保留策略和低频反例](../../../../research/small-model-moe/main/explore/1216_loop_refresh/log.md)。

## 2026-12-16T05:04:22Z -- 核对已有实验与公开模型

- Summary: 已核对 R4、K1 及现有第三轮到第四轮替换、保留、词频评分的范围。下一步要区分同一位置在各轮的状态复用、解码时对历史的缓存复用和训练参数拆分。低频词整体概率改变可混淆具体证据的辨别力。
- Current work: 仅核查公开模型、代码、配置和权重目录。没有下载权重、启动模型、派工或训练。当前对话调查了 Ouro 1.4B/2.6B、Huginn-0125、Dory 1.0 4B、OSU PreNormLoop 0.6B 和 ARLoop 0.6B/1.2B、OrbitLM 1.8B Thinking。
- Next action: AI 建议先讨论 Ouro-1.4B 第 4 轮同层换第 3 轮 K、V 的测试。先独立替换，再比较联合替换和只换历史位。核对在不传 labels 且 exit_at_step=3 时的最后一轮原生输出。按层汇报，跟踪相同频率下正确答案与干扰项的分差。另用 Dory 对照历史缓存方向。方案未执行。按 astra-neon 约定，讨论结束再确认开发范围。
- References: [项目](../../../../PROJECTS.md) · [R4 和 K1](../../../../research/small-model-moe/main/experiments/10_loop_mechanisms/E02_kv_factorial/summary.md) · [版本实验日志](../../../../research/small-model-moe/main/explore/1216_loop_refresh/log.md) · [复核面板](../../../../daily_research_reports/1216/loop_literature/pooled.csv) · [现有实现](../../../../Projects/small-model-moe/code/1216_loop_refresh/replay.py) · [Ouro 固定版本](https://huggingface.co/ByteDance/Ouro-1.4B/blob/574fa66cb8bf5abdc979642d01cf2b79b16bfab1/modeling_ouro.py) · [Dory §6.1](https://arxiv.org/html/2611.03998v1#S6.SS1)。
