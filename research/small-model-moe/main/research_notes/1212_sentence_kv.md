# 同一句里的历史 KV 能否合并而保留预测所需的细节？

**旧实验发现了层间差异。哪一层能把整句存成一条记录，同时保住具体事实，仍没有实测答案。** 例如旧题中，主分店的瓶子口令是 brown，远程分店的是 yellow。只换提问中的分店名，答案就要跟着换。即使两句话整体很像，模型也得分清哪个颜色属于哪家店。[原题，test 的 pair 1](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/retrieval/paired_prompts.jsonl)

[本次 28 层实测与读图](../explore/1212_representation_geometry/2026-12-12_句内相似性与具体事实读取.md) · [System 原包与校验](../../../../daily_research_reports/1212/README_cn.md) · [材料索引](/data/250010109/MoE_Router/research_record_archives/20261212_representation_analysis/materials/01_材料索引.md) · [问题 07](../problem_anchors/07_frozen_context_kv/anchor_cn.md) · [研究日志](../explore/1210_frozen_context_kv/log.md) · [原分析与图](../explore/1210_frozen_context_kv/2026-12-10_冻结模型的逐层表征与语境检索.md)

## 组会的问题怎样变了

- **12 月 8 日。** 恒杰从高频特征何时帮助筛选、何时干扰长尾学习讲起。尚老师强调稀有细节往往依赖公共背景。他用“先定位代码模块，再找一条指令”说明生成时如何从粗语境回到细节。这里的对应关系指一条粗记忆覆盖哪些原文位置。会上也有人提出，层间可能主要有组织表征、处理关系和解码的分工。[Loop 架构设计 00:26–01:19](/data/250010109/MoE_Router/research_record_archives/20261212_representation_analysis/materials/01_1208组会/1208-小模型训练8-Loop架构设计-勘误转写稿.md) · [问题理解第一段 05:17–06:51、15:01–20:22](/data/250010109/MoE_Router/research_record_archives/20261212_representation_analysis/materials/01_1208组会/1208-小模型训练8-问题理解-勘误转写稿.md) · [恒杰讨论 07:21–09:48](/data/250010109/MoE_Router/research_record_archives/20261212_representation_analysis/materials/01_1208组会/1208-小模型训练8-恒杰学长讨论-勘误转写稿.md)
- **12 月 10 日。** 讨论稿将语义粒度逐层变粗、计算功能不同、多种信息交错保留列为可同时成立的解释。作者建议先冻结已有模型，分开查表征、合并代价和定位能力。层号本身不能决定哪一项成立。[《1209-[DR]-Loop相关工作》物理页 74–77、89–92、96–102](</data/250010109/MoE_Router/research_record_archives/20261212_representation_analysis/materials/02_1209讨论解析/1209-[DR]-Loop相关工作.pdf>)
- **12 月 11 日。** 尚老师把架构讨论落到 U 形编码与解码的基线。编码时汇集上下文，解码时把全局信息和浅层细节结合起来。保留什么历史、占多少存储仍是开放问题。睿钧在会前提出逐层合并一句话的 KV，看预测受损多少。星宇提出分析各层信息的粗细。会上睿钧报告部分中层的句内相似度高于浅层，趋势不单调。现有材料和协作仓中未定位到他这项观察的脚本、权重身份或按句干预结果。[主讨论 04:45–08:15、11:14、23:01–25:13](</data/250010109/MoE_Router/research_record_archives/20261212_representation_analysis/materials/03_1211组会与会前对齐/1211-小模型训练9-主讨论-勘误转写稿(1).md>) · [会前 03:14–05:12](/data/250010109/MoE_Router/research_record_archives/20261212_representation_analysis/materials/03_1211组会与会前对齐/1211-会前对齐.md) · [睿钧 00:00–01:05、尚老师 01:50–02:21](</data/250010109/MoE_Router/research_record_archives/20261212_representation_analysis/materials/03_1211组会与会前对齐/1211-小模型训练9-睿钧学长讨论-勘误转写稿(1).md>)

长期目标仍是在公共能力相当时，让稀有知识用更少的训练词元学会。此前六个层位的长尾单步更新都降低了公共与长尾两组的平均留出损失。仅凭梯度重叠无法断定存在干扰。合成推导的倍率也无法给出真实语料的训练收益或 KV 压缩比例。[公共分差与更新重叠](../problem_anchors/08_common_tail_attention_overlap/anchor_cn.md)

## 旧实测能回答什么

以下三项来自冻结的普通 **Qwen3-0.6B-Base**。层号 L 从 0 起，H13 指经过 13 个块后的隐藏状态。各项样本独立说明。

| 证据 | 决定判断的比较 | 可以得出的认识 |
|---|---|---|
| R1，能读出什么 | M2D2 固定当前词为 `the` 的 498 条留出记录上，八类主题平衡准确率从词嵌入的 12.5% 升到末层的 88.6%。另取 768 个常用词位置，末层词元身份仍有 89.1%。ProofWriter 同距匹配的 89 对留出依赖边来自 43 个题族，嵌入、H13、末层分别为 48.3%、61.8%、52.2%。[词元与主题](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/natural/readouts.csv) · [依赖边](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/proofwriter/proofwriter_by_layer.csv) | 中间状态更容易读出某些关系，深层仍保留词面和主题。探针读出的信息能否影响下一词，还要看干预。 |
| R2，改变同层历史内容 | 512 条自然文本上，四个相邻位置共享 K 和 V 后，28 层的局部注意力输出相对误差为 6.0%–45.1%。最终预测只测了 64 条记录共 1,088 个目标。相对同实现的未合并回放，单独改 L3、L13、L23 分别增损 0.0090、约 0、0.0034 nat/目标。后两层的 95% 区间跨零。[局部输出](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/natural/kv_pooling.csv) · [最终预测及区间](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/natural/frozen_nll.csv) | 固定四个位置共用内容的代价随层变化。原位置全部保留，既未按句分组，也未缩短缓存。区间跨零不足以认定无损。 |
| R3，先选范围再找口令 | 同一 L19 第 4 号查询头，256 对共 512 次留出查询。给定正确语境时命中 489 次（95.5%），直接读四条命中 412 次（80.5%），先自己选语境再读命中 370 次（72.3%）。[逐头分数](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/retrieval/per_head_scores.npz) · [同一读头的对照](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/key_alignment/readout.csv) | 这里计的是证据位置。模型只在 376 次把正确位置留在候选中，因此 142 次错误中有 136 次发生在选范围这一步，另 6 次发生在细读。 |

还有一个重要反例。换用原实验的浅层细读头时，按语境分组和在开发集选出的最佳位置分组分别命中 227 和 228 次，分母均为 512。差值的 95% 区间为 −4.3 到 +3.7 个百分点。给对范围的好处不能证明真实句界比位置分组更有用。[位置对照](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/retrieval/retrieval.csv) · [配对差](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/retrieval/paired_differences.csv)

**循环模型提供了单独的提醒。** R4 末轮只改用上一轮的 V，4,031 个目标平均增损 0.0219 nat，其中 74 个最低频目标增损 0.190 nat。这说明平均损失可能掩盖少数目标的损伤。这里动的是轮次。本题动的是同一层中的历史位置。需要找回具体事实的题也不一定是低频题。[R4 与 K1 干预](../experiments/10_loop_mechanisms/E02_kv_factorial/summary.md) · [R4 分桶](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_r4_review/H02_H04_H11.json)

## 最近一步更新 · 已完成全层冻结观察

研究者补充要求先锁定一段事实清楚的原文，把 CKA 和语义对应一起看。已完成 [28 层冻结观察和图解](../explore/1212_representation_geometry/2026-12-12_句内相似性与具体事实读取.md)。平均相似和事实定位各有独立证据。直接干预尚未执行，后续决策以[问题 07](../problem_anchors/07_frozen_context_kv/anchor_cn.md) 和 [12 月 12 日日志](../explore/1212_representation_geometry/log.md) 为准。

### 最初的三层提案 · 历史草案

下文保留核查旧资料时的思路。它早于研究者补充的范围，已由上面的逐层观察和新的下一步建议替代。

12 月 10 日的记录把长章节定位列为候选。结合会前讨论，我建议先缩小到一句话，检验**相同缓存预算下，真实句界是否比错开句界更能保住细节**。这能排除一种简单解释，即相邻词本来就相似，换一种等长分法也能达到相同效果。

1. **先核对未改动模型能否使用细节。** 沿用 0.6B 基座和旧样本编号，标出查询前已完整可见的句子。另用成对事实题，固定末句提问和位置，只交换两个人名对应的编号。检查原模型的答案偏好是否随之翻转。保留全样本和基线能跟随证据的子集，避免把原本就不会的题算作合并无损。
2. **首批只比较 L3、L13、L23，每次只动一层。** 在同一批目标上比较原样、整句合成一个位置、相同位置预算的错位分组。两种合并尽量匹配块长分布、可见范围和保留的近端位置。K 用来找位置，V 提供内容。将同句与跨句的 K、V 相似度分别按词距、重复词和标点匹配，K 区分旋转位置编码前后。新干预要实际减少历史位置，统一代表位置与组大小的注意力修正。旧四合一回填只作数值参照。
3. **这一步的交付是一张按层对齐的图。** 上图放同句相对跨句的相似度差，下图放下一词负对数似然增量和细节题命中率变化，注明保留位置数与配对区间。按句相对错位有稳定优势，才支持边界有用。若两者相近，优先保留局部邻近解释。若平均损失小但细节明显退化，该层不能据此判为可合并。相对优势与绝对损失能否接受要分开判断，容许界限尚未确定。

写下这份 AI 草案时仅完成资料归档与旧结果核验。此后已依研究者指示补做本地冻结前向。**Qwen3-8B-Base** 是后续复核候选，在另一项 [PopQA 实验](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/qwen8/receipt.json) 用过。它在本题上的细节能力仍需另验。

## 可复核入口

- **模型身份。** [自然文本回执](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/natural/natural_receipt.json) 记录了权重和分词器散列，本次在 [本地快照](/data/250010109/model_cache/Qwen3-0.6B-Base-official/) 重算均一致。[模型卡](/data/250010109/model_cache/Qwen3-0.6B-Base-official/README.md) 标注预训练阶段，[配置](/data/250010109/model_cache/Qwen3-0.6B-Base-official/config.json) 为 28 层、16 个查询头和 8 个 KV 头。下载元数据的版本为 `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`。[关系回执](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/proofwriter/proofwriter_receipt.json) 与 [检索回执](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/retrieval/retrieval_receipt.json) 指向同一路径，未各自记录独立权重散列。
- **实现和样本。** [加载与注意力回放](../../../../Projects/small-model-moe/code/1210_frozen_context_kv/native.py) 保留最初 8 位和最近至少 16 位。K 在旋转前求均值，回到每个原位置再旋转，V 也按组共用。每篇 256 个词元，[计分脚本](../../../../Projects/small-model-moe/code/1210_frozen_context_kv/analyze.py) 从索引 119 到 247 每隔 8 位预测下一个词元，目标索引为 120、128、…、248。[逐记录文件](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/natural/frozen_nll_by_record.npz) 只存每条的 17 个目标平均值。[样本表](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/natural/natural_records.csv) 可按 `sample_id` 回到 [原文和词元](/data/250010109/MoE_Router/experiments/20260920_sae_representation_21b_audit/data/N8_v1/test.jsonl)。
- **核验范围。** [六份脚本散列](/data/250010109/MoE_Router/experiments/1210_frozen_context_kv/source_sha256.txt) 均通过。用逐记录数据复算了 R2 的九个均值，用逐头分数和候选所属语境复算了 R3 的三组命中数。R1 和区间取自原表。研究记录与协作仓的本地 HEAD 分别为 `ebf86540` 和 `7cb2e839`。组会转写、讨论稿和旧提示词保留原状，正式结论回查原问题与实验记录。
