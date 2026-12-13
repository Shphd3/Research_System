# from-attention-to-search 项目入口

[English](README.md) · [研究路线图](roadmap_cn.md) · [项目规则](../AGENTS.md) · [研究地图](research_map_cn.md)

按问题选择原始记录。先读与眼前推断相关的跑前预期和反例，再查对应的实现。下列入口不指定研究优先级。

| 要推断什么 | 线索与对照 |
|---|---|
| 一次更新能否帮助长尾，收益能否保留 | [信噪比与 R03、R04](explore/1109_snr_longtail/log.md) · [增益来源](explore/1110_a5_gain_checks/log.md) · [公共方向干预](explore/1127_attention_aliasing/log.md) |
| 共同激活是否意味着相同计算 | [A15_18 关系证据](experiments/A15/15_18_context_relation_organization_use/first_flow_v3/summary_cn.md) · [语料中的共同项和细节](explore/1121_sae_corpus_model/log.md) · [特征簇](explore/1126_sae_feature_clusters/log.md) |
| 路由收益来自分组还是计算复用 | [层级分发](explore/1113_hd4/log.md) · [早期领先与后期趋同](explore/1124_hd4t_dynamics/log.md) · [A17 按操作与共享混训](explore/1209_a17_operation_routing/log.md#跨任务复核) |
| 同一机制在小模型里是否适用 | [小模型问题入口](../../small-model-moe/README.md) · [代码和复用边界](../../../docs/training_reuse_index.md) |

读通一条路径后再查完整[路线图](roadmap_cn.md)。工作区缺少未提交或跨仓记录时，按[项目访问说明](../../../docs/project_access_cn.md)核对。

## 11 月 4 日地图快照

[谱、组合、局部干预与训练效用](research_map_update_20261104_cn.md)：166个正式问题，85父问题、81子问题。先看七组新增证据，再查完整树。

## 10月31日地图更新

[新增内容与归类核对](research_map_update_20261031_cn.md)：159个正式问题，84个父问题、75个子问题。七组阅读入口覆盖新增轮次，原问题的优先级与科学判断保持原记录。

## 研究地图与离线交互版

[中文研究地图](research_map_cn.md)和[英文入口](research_map.md)说明各研究线、父问题与局部子问题的作用；[research_map.json](research_map.json)是它们的派生导航数据。科学设计、研究判断与结果仍由原 Anchor、日期日志和实验记录持有。

从项目根目录运行 `python scripts/render_research_map.py --data main/research_map.json --output <execution-side-html>`，将输出参数换成执行侧 HTML 文件路径，即可生成可离线打开的交互版。[本机已生成文件](/data/250010109/MoE_Router/research_reading/20261104_project_map/research_map.html)是本地阅读产物，不是跨机器网页地址；其他机器从同一数据重新生成。

## 和 AI 一起推进研究地图

你直接用自己的话说想法、疑问或看不懂的地方。我负责找到最相关的已有问题，
说明它与当前讨论的关系，并用真实例子确认我们谈的是同一件事。

接着先分清：已有解释需要讲清，还是确实缺少证据。需要继续研究时，
我会把已有发现、竞争解释和剩余缺口连起来，提出一个具体的下一步分叉，
说明各条路能多回答什么。研究取舍与机制结论由你判断。

新证据改变判断时，先更新对应问题的原记录，标明 AI 建议与研究者决定。只在正式纳入地图或明确需要时更新派生视图。新想法先讨论，不自动建立实验。

## 文件归属

| 位置 | 持有的内容 | 不能代替 |
|---|---|---|
| [explore/](explore/) | 跑前预测、实测、认识变化和来源 | 不授予运行权限 |
| [problem_anchors/](problem_anchors/README_cn.md) | 按 A 编号登记的科学设计 | 研究优先级和执行批准另行确认 |
| [experiments/](experiments/README_cn.md) | 精确协议、结果摘要与完整证据 | 不以执行完成代替科研接受 |
| [datasets/](datasets/README.md) | 数据身份、来源与视图登记 | 原始数据及激活仍留执行侧 |
| [research_notes/](research_notes/) | 推导、讨论、来源包与支持笔记 | 不成为第二份当前设计 |
| [stories/](stories/) | 跨轮次阅读叙述 | 不改写冻结结果或科学状态 |
| [organization_migrations/](organization_migrations/20261022/README_cn.md) | 组织迁移、原路径与新编号映射 | 不创建新假设、批准或结果 |

[归属登记](anchor_ownership.json) 区分父 Anchor、局部子 Anchor、语言伴随版、实验归属及旧身份。A00 只作历史定义重定向；archive、sources、supporting_records 与 historical_support 是保存材料，不是额外正式 Anchor。

## 两种已登记布局

- `parent_subanchor`：每个独立父问题有自己的目录；局部控制、修复和竞争解释位于其 `subanchors/`。依赖不自动产生父子关系。
- `registered_flat`：已登记旧研究线 A01 / A05 / A07 / A09 / A10 保留平铺形式，不与嵌套形式混用。A01 实验目录名 `A01_common_operator` 已显式登记。

正式实验记录按其 A 研究线及 owner 归类。协议、摘要、详细记录各有职责；模型、原始输出、大缓存与未筛选日志留在执行仓库。新增工作遵循 [项目规则](../AGENTS.md) 和 [系统规则](../../../AGENTS.md)。

本入口只导航。问题身份、语言权威、研究判断与批准边界均保留在原记录中。[PROJECTS.md](../../../PROJECTS.md) 负责选择项目，项目内工作流由 [路线图](roadmap_cn.md) 和各 owner 定位。
