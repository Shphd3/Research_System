# 本地项目与工作树

[项目索引](../PROJECTS.md)按科学问题导航。[系统组织图](../docs/system_map.html)说明研究流程。[归档索引](archive/README.md)保存旧项目入口。

- 小模型研究从 [small-model-moe](small-model-moe/README.md) 进入，[small_model](small_model/users/) 是供应和协作仓，核对上游版本时只读。
- from-attention-to-search 当前检出 Xingyu 分支，其 [main](from-attention-to-search/main/) 指向系统内的研究记录。
- `auto-research/` 是独立工作台，定位组件后从[复用索引](../docs/training_reuse_index.md)选择已有实现。系统维护不修改其调度和实验逻辑。
- [多节点训练技能](sco-control/skills/sco-control-training/SKILL.md) 从 sco-control 维护并安装到本机。
- KV、旧 SCO、NTP 和路由梯度反馈工程见[归档索引](archive/README.md)。
