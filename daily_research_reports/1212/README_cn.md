# 逐层表征、句内相似度与事实读取

**[交互带读 · 位置找对了，为什么还会答错？](attention_readout/index.html)**　从 Alice 的外套换柜开始，跟着一个注意力头读完这道题。把算例里的新位置数从 0 调到 3，再切换实测问法。网页可单独离线打开。[预览](attention_readout/preview.png)

读图可以单独打开[原故事](attention_readout/jacket-4.svg)、[换柜后](attention_readout/jacket-6.svg)、[注意力结构](attention_readout/attention.svg)、[加权和算例](attention_readout/weights-example.svg)、[问物品名](attention_readout/outcomes-name.svg)和[问用途](attention_readout/outcomes-use.svg)。[数据复核](attention_readout/evidence.py)从已保存的前向输出重算交叉计数，[生成脚本](attention_readout/build.cjs)使用同一份数据绘图与排版。这里演示如何解释已有结果，没有新增模型实验。

**[12 页研究报告](2026-12-12_句内相似性与具体事实读取.pdf)** · [原始 ZIP](1212_表征分析_组会与实验交接.zip) · [会话续接](../../.research/memory/conversations/1212-表征分析-冻结语言模型的逐层表征与句内-kv-合并/continuation.md)

在冻结的 Qwen3-0.6B-Base 上，区分“两个位置的内容看起来很像”和“只留一份还能否答对细节”。这次测量止于前者和原模型能否追踪事实。图中曲线和热图都来自本地实测。图 1 用实测分数解释注意力，图 9 是检验逻辑的数学例子。

阅读时，先用第 1–3 页的相机和柜子理解问题。第 4–6 页解释 CKA 和同句比较。第 7–10 页联系表征、事实和答案。第 11 页讨论平均化会丢失什么，第 12 页列出核验依据。

| 从哪里开始 | 入口 |
|---|---|
| 看原文、假设、四步分析与读图方法 | [报告正文与数据](../../research/small-model-moe/main/explore/1212_representation_geometry/2026-12-12_句内相似性与具体事实读取.md) · [固定故事四个版本和答案](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/fixed_story.json) |
| 对照组会与研究计划 | [组会追溯与旧实测](../../research/small-model-moe/main/research_notes/1212_sentence_kv.md) · [1212-梳理研究计划](chatgpt-conversation://6b1cabf2-ee30-83e8-b541-95663579571e) · [原提示词](/data/250010109/MoE_Router/research_record_archives/20261212_representation_analysis/materials/00_表征分析_Agent提示词.md) |
| 查预测、口径、原始数据、代码 | [问题 07](../../research/small-model-moe/main/problem_anchors/07_frozen_context_kv/anchor_cn.md) · [本轮日志](../../research/small-model-moe/main/explore/1212_representation_geometry/log.md) · [复核说明](../../Projects/small-model-moe/code/1212_representation_geometry/README.md) |
| 看原理 | [一个头怎样读出内容](../../research/small-model-moe/main/explore/1212_representation_geometry/figures/how_attention_reads.svg) · [取均值会丢掉什么](../../research/small-model-moe/main/explore/1212_representation_geometry/figures/two_values.svg) |
| 直接读单图 | [固定原文](../../research/small-model-moe/main/explore/1212_representation_geometry/figures/fixed_story.svg) · [原文 CKA](../../research/small-model-moe/main/explore/1212_representation_geometry/figures/fixed_cka.svg) · [自然文本 CKA](../../research/small-model-moe/main/explore/1212_representation_geometry/figures/cka.svg) · [句界](../../research/small-model-moe/main/explore/1212_representation_geometry/figures/boundary.svg) · [问题与颜色](../../research/small-model-moe/main/explore/1212_representation_geometry/figures/fixed_reading.svg) · [换事实](../../research/small-model-moe/main/explore/1212_representation_geometry/figures/semantic.svg) · [定位与回答](../../research/small-model-moe/main/explore/1212_representation_geometry/figures/reading.svg) |

## 资料归档

原包主存放位置为 `/data/250010109/Research_System/daily_research_reports/1212/1212_表征分析_组会与实验交接.zip`。这是附件的逐字节副本，4,945,986 字节，17 个文件，未重新打包。校验值见 [SHA256SUMS](SHA256SUMS)。在本目录执行 `sha256sum -c SHA256SUMS` 可核验原包。

[展开后的材料索引](/data/250010109/MoE_Router/research_record_archives/20261212_representation_analysis/materials/01_材料索引.md) 与[同内容的备份及逐文件校验](/data/250010109/MoE_Router/research_record_archives/20261212_representation_analysis/README.md) 保留在执行盘。后续对话有同一共享挂载即可使用。仓库忽略 ZIP，单独克隆仓库不会带上原包。来源材料保留历史措辞，实际执行范围以研究者当前授权为准。
