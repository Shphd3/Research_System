# Conversation Memory: 小模型训练第 11 次组会与 MoE 拆分

Conversation name: 1216-小模型组会分工与方法验证｜MoE 专家拆分和分层 KV 压缩
Conversation ID: 01a27e01-aa37-7fb2-9715-8db9f5cfade0
Processed by: Codex (harness: Codex desktop; model: unknown)
Created at: 2026-12-16T08:49:37Z
Latest update at: 2026-12-16T11:21:43Z
Continues from: [1216 Loop KV](../1216-loop-kv-的功能与表征分析拆分保留和复用/memory.md) · [1213 注意力拆分](../1213-真实大模型中的注意力拆分与长尾学习/memory.md) · [1213 方法构建](../1213-方法构建与验证-真实任务中的长尾学习与抗遗忘/memory.md)
Environment: repo=/data/250010109/Research_System · exec=/data/250010109/MoE_Router · attachments=/root/.codex/attachments/7be0f102-5912-41f8-a367-fed670d6c341

## 2026-12-16T08:49:37Z -- 先还原组会任务，再选择主责方向

- Summary: 尚老师在主讨论一 09:44–11:00 给星宇和睿钧两题，允许自行分工。主二 02:14 明确周五（12 月 18 日）要有结果。星宇在本会话梳理完录音后选择主攻 MoE 的加专家和门控，分层 KV 压缩留给 hrj 对接。录音未记睿钧个人认领。神经元段的调研听者未确认。
- Current work: 研究者要求先构造有实际收益的方法，再分析起作用的改动。已查三个原会话和组会转写。按 astra-neon 协作，仅开发增设与路由最小原型，未授权本轮训练。高损失的相似前缀跨批触发与公共路径上加修正是 AI 原型选择，非导师指定细节。
- Next action: 核验新增专家时的输出连续性、路由只读前缀、未选分支梯度和恢复。再讨论能否比同容量随机与固定分组更早学会例外并守住旧题。实验尚未裁定。
- References: [项目](../../../../PROJECTS.md) · [周五清单和三段原文](../../../../daily_research_reports/1216/meeting_report/training11_todos.md) · [主一派题](/root/.codex/attachments/7be0f102-5912-41f8-a367-fed670d6c341/1216-小模型训练11-主要讨论-勘误转写稿.md#L158) · [主二要求](/root/.codex/attachments/7be0f102-5912-41f8-a367-fed670d6c341/1216-小模型训练11-主要讨论-勘误转写稿.md#L169) · [问题 12](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/anchor_cn.md) · [人工分组与旧题代价](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E09_regular_write/summary.md) · [原型](../../../../Projects/small-model-moe/code/1216_nested_moe/README.md) · [Neon 交接](../../../runtime/astra-neon/AN-53E026A4AC/handoff.md)。

## 2026-12-16T08:54:01Z -- 最小原型已接入前向检查

- Summary: Neon High 实现增设和前缀路由。第一版极端尺度下同向漏选，原会话返工后纠正。已核对交接、落地文件和两端索引。保留公共输出，按需激活预留的零初值子专家。这是固定规则的候选方法。
- Current work: 16 项 CPU 单测、520 批逐条参考比较、两层单头模型第二层 O 前缀检查均通过。随机初始化和手工反馈只用于工程验收。未训练，尚未检验学习效率、长期保持、U-Net 或 KV 压缩。hrj 对接状态未变。
- Next action: 与星宇决定首个方法对照。AI 建议先比较共享、相同启用时刻和调用预算的随机分组及按簇分流。核对例外与同职业旧题连续达标的练习次数及旧题损失。先检验实际收益，再分析机制。
- References: [周五清单](../../../../daily_research_reports/1216/meeting_report/training11_todos.md) · [原型接口和复核命令](../../../../Projects/small-model-moe/code/1216_nested_moe/README.md) · [独立验收](../../../../Projects/small-model-moe/code/1216_nested_moe/check_prefix.py) · [AN-53E026A4AC](../../../runtime/astra-neon/AN-53E026A4AC/handoff.md)。

## 2026-12-16T09:52:10Z -- 预测功能分组与训练内验收的四轮合成实验

- Summary: 星宇明确授权现在做合成实验，优先让方法产生实际收益。按公共预测误差能否共用改法分配专家。先测工具，再共同留出仓位码，随后用训练内验收筛选专家。分层 KV 继续留给 hrj。
- Current work: 四轮探索、反例、强制换路与逐题复核已完成。换位任务同组岭回归也有效，显式属性和历史标签仍是重要前提。单次验收会漏掉稀少规则，轮流验收在极少地点时仍有失败。没有真实语料或遗忘结论。Neon 两轮交接均已落地，任务 AN-2D3BC16308、AN-8B3BFAB72C。
- Next action: AI 建议去掉显式属性，保留同组回归、检索与 Soft，对比仅从公共隐状态预测未见组合的能力。下一阶段尚未启动。
- References: [判断边界](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_11_function_moe_anchor.md) · [预测、原始产物及失败](../../../../research/small-model-moe/main/explore/1216_function_moe/log.md) · [实测交互](../../../../daily_research_reports/1216/function_moe/index.html) · [复现说明](../../../../Projects/small-model-moe/code/1216_function_moe/README.md)

## 2026-12-16T11:21:43Z -- 从预聚类转到共享 Router 由前缀自行学会分工

- Summary: 研究者指出上一版外部聚类已经做完选路，授权继续合成实验。12.12 已完成历史版、无分组前缀版和独立预算对照。优先区分普通预测与需要特殊改法，再让不同专家凭整码预测学习分工。当前是探索证据，科学判断归研究者。
- Current work: B4 不接收规则、编号或历史，按训练集公共预测正确率初始化一个公共截距。在新前缀和留出商品上四选一有效，单次不稳。C3 去中心化没有通过总体优效判据。E 同预算未证明提前筛选优于直接长训。Neon 的 AN-314BD8F41C 和 AN-CE302AB08A 已落地。未运行真实 LM。
- Next action: AI 建议先验证公共预测带噪声时能否仍有优势。这个实验未运行。引用数据应核查世界、起点和选模口径。
- References: [问题和证据边界](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_12_learned_router_anchor.md) · [实验及回执](../../../../research/small-model-moe/main/explore/1216_learned_router/log.md) · [交互与失败起点](../../../../daily_research_reports/1216/learned_router/index.html) · [推理入口](../../../../Projects/small-model-moe/code/1216_learned_router/README.md)
