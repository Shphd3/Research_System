# Projects

## 从科学问题进入

| 想弄清什么 | 去哪里查 |
|---|---|
| 容量、检索、专家选择怎样影响长尾预测 | [小模型问题与对照](research/small-model-moe/README.md) |
| 特征分组、路由和共享更新何时有用 | [表征与计算复用](research/from-attention-to-search/main/README_cn.md) |
| 为什么做一次实验，结果改变哪条认识 | [研究流程](docs/iteration_protocol_cn.md) |
| 定位到组件后，哪个仓库值得复用 | [代码与适用范围](docs/training_reuse_index.md) |

研究者确定优先级。这里保留入口，问题的当前判断回到 Anchor，跑前预测和实测回到日期日志。历史候选题仍保留在项目中。页面顺序不代表优先级。

[科研系统组织图](docs/system_map.html) · [归档项目](Projects/archive/)

## Project Surfaces

| Project | Role | Entry |
|---|---|---|
| ntp-learning-mechanisms | 已归档，保留独立仓库和复现实验入口。 | [Research route](Projects/archive/ntp_learning_mechanisms/main/roadmap.md) · [中文](Projects/archive/ntp_learning_mechanisms/main/roadmap_cn.md); [local entry](Projects/archive/ntp_learning_mechanisms/README_cn.md); [runtime-asset registry](Projects/archive/ntp_learning_mechanisms/asset_manifest.json); [cross-machine rules](Projects/archive/ntp_learning_mechanisms/docs/working_cycle_cn.md); [GitHub project](https://github.com/Shphd3/ntp-learning-mechanisms) |
| from-attention-to-search | 表征、条件计算与共享学习的原始研究线 | [Research route](research/from-attention-to-search/main/roadmap.md) · [中文](research/from-attention-to-search/main/roadmap_cn.md) |
| small_model | 组内协作与供应仓，只读引用，系统维护不改动 | [成员目录](Projects/small_model/users/) |
| small-model-moe | 小模型的长尾学习、信息读取和计算复用 | [研究入口与历史副本](research/small-model-moe/README.md) · [项目代码与执行入口](Projects/small-model-moe/README.md) |
| diffusion-language-models | 已归档，保留研究记录 | [Literature audit](Projects/archive/diffusion-language-models/main/literature/2026-07-17_diffusion_language_model_evidence_audit.md) |
| router-representation-coupling | 已归档，保留梯度反馈实验的 Anchor 与结果 | [Research route](Projects/archive/router-representation-coupling/main/roadmap.md) · [中文](Projects/archive/router-representation-coupling/main/roadmap_cn.md) |
| decommon-router-training | Retained model/data/checkpoint helpers; old training retired | `Projects/archive/decommon-router-training/` |
| decommon-router-evaluation | Retained evaluation tools; legacy loader requires explicit adaptation | `Projects/archive/decommon-router-evaluation/` |
| kv_cache | 已归档，保留 main 分支 | `Projects/archive/kv_cache/` |

## Reading And Access

- Research records for each project are in `research/<project>/` (explore logs, Anchors, results, map); read them directly — no sync copies are needed.

- [Daily reading](daily_research_reports/README_cn.md): meetings and short date indexes.
- [Project access](docs/project_access.md) ([中文](docs/project_access_cn.md)): complete workspace, incomplete checkout and portable reading bundles.
- [Asset registry](assets/README.md) ([中文](assets/README_cn.md)): checkpoint, representation and dataset locations, access snapshots and required-asset checks.
- [Legacy path resolver](tools/research_paths.py): find migrated files from earlier chats and receipts.
- [Earlier project map](docs/archive/project_map_20260926_before_refactor.md): historical context.

A System clone alone does not include independent repositories under `Projects/`.
Run `python tools/check_current_entrypoints.py` in a full checkout. During local
edits use `--working-tree`; report unavailable sources or untracked files honestly.
A navigation check supplies no scientific judgment or execution approval.

The from project uses its existing `Xingyu` branch and the verified
`/data/250010109/MoE_Router/` execution workspace. Inspect the checkout and owning
Protocol before operations; a path is not authorization. Independent projects
remain independently owned. Graph, external sync, commit and push keep their
explicit scope.
