# 千问表征验证的执行与原始证据

[问题 Anchor](../../problem_anchors/01_conditional_capacity/anchor_cn.md) · [跑前方案](protocol_cn.md) · [读数清单](readout_cn.md) · [执行日志](log.md)

## 数据、模型与实验轮次

从三份冻结 DCLM 原文归档逐条定位原始行号。两代模型使用相同的文档，分别采用各自分词器的前 64 个有效 token。按训练、重建、留出划分文档，去除任一分词器下重复的前缀。流程的三轮样本是嵌套的，首次实验批次使用此前准备好的 1126 文档子集。正式扩大留出包含滚动检查和一个额外的独立文档池。文档的来源、行号、文本散列、两种前缀散列与既有集合交集逐条保存在清单。

| 轮次 | 建组文档 | 重建文档 | 留出文档 | 独立新增留出 |
|---|---:|---:|---:|---:|
| 首轮 | 768 | 768 | 640 | — |
| 扩样一次 | 1,536 | 1,536 | 1,200 | — |
| 扩样两次 | 8,192 | 4,096 | 3,072 | 1,536 |

大轮次合计 16,896 篇原文，每模型 1,081,344 个词位，用过的首轮位置已包含在总数中。单个模型的最大普通留出是 196,608 个词位，独立留出是 98,304 个词位。最大轮的独立留出与历史 1126 建组、测试池及已登记队列均无文档交集。嵌套轮次用于检验加样对指标的影响，统计证据的独立单位为文档。两个模型没有相同的架构、层位、字典宽度或原生 Top-k，因此每个模型的对照都在本模型内配对。

模型与表征锁定为 Qwen3‑0.6B‑Base L27 MLP 输入的 E16 Top‑32 SAE，以及 Qwen3.5‑2B‑Base L23 residual post 的 QwenScope Top‑50 SAE。Qwen3 在当前 GPU 完整重放旧程序的首批校验，所查原生系数与支持完全一致。Qwen3.5 保留原缓存的 2,176 篇首轮激活，新增文档从同一权重和 SAE 重新推理。当前依赖环境对全部首轮文本单独重放，Top‑50 成员重合为 99.17%–99.18%，按幅度排序的系数相对 L2 差约 0.56%，按同一协议重新定义的首轮长尾名单 Jaccard 为 0.965–0.970。最大轮独立留出全部采用同一新环境提取。模型训练、SAE 训练与实际路由部署均不在这轮表征测量内。

[原始资源检查](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/assets_strict_20261204.json) · [模型、词器与 SAE 权重散列](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/extraction_weights_sha256.txt) · [三源 DCLM 散列](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/dclm_source_checksums.json) · [16,896 篇文档的行号与文本散列](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/scale_8192/document_provenance.csv) · [Qwen3.5 运行环境对照](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/qwen35_uniform_pilot_replay/)

## 三项审查

**科学识别。** 首轮问题固定为稳定、低维、异频实际分组与隐藏尾部可选性。匹配随机分组的对照保留真实的 token 稀疏激活。乱归属、乱组负载、允许访问真实尾部情况下的同预算最优与所有组可用，分别隔离成员归属、选择信号和调用预算。频率样本中各组可同时命中，拟合分数只衡量边际概率。条件 PCA 衡量实际分量的重建能量，次矩仅描述表征在截取子空间的耦合，不能代替语言目标的 Hessian。

**数据与统计。** 路由、PCA、边际频率由发现集拟合，重建集检查可复现性，留出集给出对照差。方法清单中同词位补归属与同词位组再按文档补归属并列报告。各表保留匹配随机和无归属分母。覆盖与 PCA 的区间按留出文档配对，频率在 DCLM 来源内分层重抽。区间条件于固定模型、字典、拟合与分组方法。两代模型和扩样轮次分报。量化不同覆盖要求、命中阈值、拓扑和组数量会改变哪些结论。

**实现与数值。** 模型和 SAE 参数冻结，PCA 与频率曲线为离线统计拟合。每轮检查字典尺寸、原生 Top-k、有效系数、输入来源散列、一致的文档 ID 和去重。逐文档覆盖数组可复算主表，检查隐藏选择覆盖不超过全组可用，且同预算知道真实尾部的最佳选择不低于隐藏选择。量测 PCA 的居中、全局基、随机分组和支撑不足组各有单独口径。统计源文件使用同一实验路径，分组和显式数据清单足以重放主要图形。

## 从原始数据到论文图

| 读数 | 对应原始数据 |
|---|---|
| 特征激活 | [最大轮原生索引与系数](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/scale_8192/)。文件 qwen3 和 qwen35 的 build、replicate、fresh、fresh_independent 含文档 ID、原生 Top-k ID 与系数。 |
| 分组、稳定性和覆盖 | [三轮分组与逐文档读数](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/routing/)。各轮有成员标签、独立重建标签、混淆矩阵、逐文档覆盖分子和分母、匹配随机与实际负载。 |
| 特征受众、重建和空间重叠 | [半字典、条件 PCA 和坐标](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/structure/)。半字典的两个固定种子保留逐上下文计数。重建文件保留实际拟合与评分位置和按文档的分量能量。 |
| 组频率和 Zipf | [秩频、候选模型与联合命中原始表](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/frequency/)。组标签出生轮次区分年龄，逐文档次数和组 ID 可独立复算。 |
| 长尾名单和来源敏感性 | [论文汇总与逐来源覆盖](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/paper_tables/)。 |

[执行与图表源码](../../../../../Projects/small-model-moe/code/1203_qwen_representation_hypothesis/)

覆盖终态复算了 12 个模型面板的 20,898 个结果与对照读数。逐文档数组重算与发布 CSV 一致，并核验隐藏覆盖不超过同预算最佳和全组上限。频率、重建、受众、试验次数和异频尺度均在对应目录保留。八组与 32 组不等于相同有效隐藏宽度，源码和图注均把预算标明为实际组调用。[覆盖逐文档复算审计](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/routing/coverage_reaggregation_audit.json) · [输出与源码的散列清单](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/artifact_manifest.json) · [新资产严格访问复核](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/asset_completion_check.json)
