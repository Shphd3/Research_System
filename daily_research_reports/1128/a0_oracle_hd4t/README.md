# 深层树路由能否改善长尾预测？

**建议理论 AI 先读 [三模型评估](REPORT.md)，再读 [从共现到专家路径](clustering/METHOD.md)。** 两份文档分别回答「模型学到了什么」和「我们把什么先验放进了模型」。本包以 2026-11-28 已完成的共同留出评估为准，最晚共同检查点约为 30 亿训练 tokens。

| 想核对什么 | 打开什么 |
|---|---|
| 三模型在每个频率档的预测损失、差值和区间 | [绝对损失](evaluation/scores.csv) · [配对差](evaluation/paired.csv) · [比较图](figures/three_models_3b.png) |
| 某个特征到底在哪条路径 | [Oracle 的完整字典分组](clustering/Qwen-HD4-Oracle_feature_membership.csv) · [HD4-T 的完整字典分组](clustering/HD4-T_feature_membership.csv) |
| 每片叶子有多少特征、多少位置会走到它 | [双教师逐叶汇总](clustering/leaf_summary.csv) · [Oracle 建树核验](clustering/map_audit.json) · [HD4-T 建树核验](clustering/e16_tree_manifest.json) |
| 共现、切分、投票和模型前向究竟怎样实现 | [方法与源码索引](clustering/METHOD.md) · [服务器源路径与校验值](server_sources.json) |
| 在包内复核 | 解压后运行 `python evaluation/replay.py`（仅需 NumPy）。它用逐序列统计量重算全部分档结果与配对区间。运行 `python figures/plot.py` 重画三模型图（另需 pandas、matplotlib）。 |
| 回溯早期探索 | [离线分组与正式训练的关系](offline_precursors/README.md) |

重建完整教师树需要服务器的原始激活、教师和 SAE 权重。包内保留两棵已经冻结的树、全部特征 ID、对应源码和评估统计，供离线阅读、分析和重算。源训练代码保留当时的工程路径。完整包校验可在此目录执行 `sha256sum -c SHA256SUMS`。
