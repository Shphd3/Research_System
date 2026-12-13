# Research System

我们研究小模型怎样用更少的数据和计算学会长尾。先说出你的观察或困惑。Agent 会追到原实验，解释哪个组件在什么条件下改变了预测，再找最值得区分的一步。

**[小模型研究](research/small-model-moe/README.md) · [表征、路由与共享学习](research/from-attention-to-search/main/README_cn.md) · [项目与仓库](PROJECTS.md)**

## 先看问题和证据

- [跨轮历史能否改善选专家](research/small-model-moe/main/problem_anchors/09_history_readout_routing/anchor_cn.md)展示了怎样从观察提出可证伪的问题。共享工作区的 H05 另有跨实验复核。
- [从一个想法到一次认识更新](docs/iteration_protocol.md)说明每次实验前先讲什么、结果回来后怎样修正判断。日常讨论直接交流。组会、阶段报告和对外交接按需准备。
- 在仓库根目录运行 `python tools/research_context.py 历史 路由` 查出处，或给 `--source` 一个研究记录路径查看引用关系。工具只定位材料，Agent 回到原文检验推论。

## 从当前工作进入

| 想做什么 | 从哪里开始 |
|---|---|
| 继续具体问题或实验 | 直接打开对应的探索日志、Anchor 或实验记录；找项目时看[项目表](PROJECTS.md)。 |
| 写代码、复现实验 | `Projects/<项目>/` 保存可执行代码、配置和启动入口。外部运行目录、资产 ID 与结果由实验记录串联。[资产目录](assets/README_cn.md) · [训练代码复用](docs/training_reuse_index.md) |
| 写报告或准备组会 | [科研报告与交流](.agents/skills/research-communication/SKILL.md)给出组会、合作者阶段总结和最终报告的写法与位置。已有组会稿[按日期阅读](daily_research_reports/README_cn.md)。 |
| 查旧工程、路径或跨仓记录 | [归档工程](Projects/archive/README.md) · [旧路径与独立仓库](docs/project_access_cn.md) · [历史交接材料](sync/README.md) |

## 记录放在哪里

每次实验从问题的 Anchor 和 `research/<项目>/main/explore/` 下的日期日志进入。两者互相链接，沿日志可以找到跑前预测、实际运行和结果。命名实验的 Protocol、Summary 和 Detailed 保存在实验目录。[实验流程](docs/iteration_protocol.md) · [正式记录](docs/formal_lane.md)

`daily_research_reports/` 保存组会材料。`.research/memory/conversations/` 保存跨会话续接线索。执行回执、原始日志、数据和检查点保存在执行工作区，默认位于 `/data/250010109/MoE_Router/`。归档项目通过[位置表](docs/research_locations.json)找回历史路径。

[系统组织图](docs/system_map.html)说明各层职责。新对话从[科研场景与技能](AGENTS.md#read-the-skill-for-the-task)进入。复合任务会组合使用相应技能。专项工作见[技能索引](docs/skills.md)。系统仓维护上述研究记录与系统自有代码，独立项目由各自的 Git 仓维护。
