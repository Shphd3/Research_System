# 逐层几何与事实对应关系

[问题 07](../../problem_anchors/07_frozen_context_kv/anchor_cn.md) · [两轮组会和旧证据](../../research_notes/1212_sentence_kv.md) · [讨论来源](chatgpt-conversation://6b1cabf2-ee30-83e8-b541-95663579571e)

## 2026-12-12 · 冻结观察 · 跑前

记录于 2026-12-12T09:01:14Z。研究者明确授权本地冻结 Qwen3-0.6B-Base 前向和语义分析。保留原生注意力、权重和缓存语义，只改变输入文本。无训练、无探针拟合、无 KV 合并或替换。

**要区分的解释。** 组会报告中层句内相似度升高。此前可读出主题与词面，语境选择却有明显漏选。若不同层形成有用的粗语境，跨层几何应有可重复的变化，句内相似度可能在部分中层相对跨句升高，预测位置还应区分与问题相关和无关的事实变化。竞争解释是残差传递、词距与重复词造成高相似，回答靠匹配原词。三项证据独立判断。以下均为 AI 跑前预测，非研究者裁定。

1. 从 DCLM 留出分片选择 384 条有可对照句段的独立记录，各取开头 256 个词元。层号 L0–L27。对齐每篇 8 个分散的非标点位置，比较各块输出 H、归一化旋转前 K、旋转后 K、V、块更新量的线性 CKA。预测 H 有连续相似带，若仅 H 高且更新与 KV 不跟随，优先考虑残差。检查同一矩阵两半样本的稳定性、打乱文档对应和固定故事内的参考图。无清晰分界时不划分固定层段。
2. 每篇在相同词距、相同起点位置区间内，取不同词面的字母词元，匹配同句、同段跨句、跨段三类。换行作段落代理，标点作句界代理。K、V 逐原生头算余弦，按头和文档等权。先看同句减同段跨句，再看同段跨句减跨段。预看浅 L0–8、中 L9–18、深 L19–27 三段均值和整条曲线。若中段没有稳定增量则削弱中层更集中的判断。若差异跨零或依赖旋转，保留位置解释。
3. 固定 Alice、Emma 各自放相机和外套的两段话及提问。在前文交换相机颜色或外套颜色。改变相同数量的词，按查询对象区分相关和无关交换。固定例原样展示，不按答对与否选择。另做 128 个随机故事，每个故事均衡四个问题、两种交换状态的全部组合。原词提问和功能描述提问分列。若跟踪事实，最后相同词位对相关交换的余弦距离应更大，正确颜色相对另一人的同种物品颜色的分差应随交换翻转。若只在原词题成立，保留词面匹配解释。报告全体、两版都正确的子集及四选一结果。原模型不能辨别时只做诊断。
4. 区间按记录或故事整体配对重抽，逐点 95% 区间不作多层筛选结论。若几何和语义同向，仍只为后续功能实验提名。若几何相似而答案不变或错误，回查相同位置的计算。不能用此轮判定信息可删、压缩率或长尾学习收益。

复用[冻结读取代码](../../../../../Projects/small-model-moe/code/1210_frozen_context_kv/native.py)。[严格检查](/data/250010109/MoE_Router/experiments/1212_representation_geometry/assets.json) 的输入 ID 为 `model_qwen3_0p6b_base_official_a5`、`tokenizer_qwen3_0p6b_base_official_a5`、`dclm_raw_holdout_global02`。配对题在本地确定性生成。先以小批次检查分词、编号位置、张量形状、因果前缀一致与原生输出，再使用同一设置执行。故障与重试留存。

## 2026-12-12 · 输入与工程检查

[输入清单](/data/250010109/MoE_Router/experiments/1212_representation_geometry/inputs/manifest.json) 包含 384 条合格 DCLM 记录、8,853 组匹配三元组和 4,128 个提示。先取 8 条记录与固定故事的 32 个提示，确认 28 层张量完整、结果有限、读取代码接入前后原生输出和首个变动词以前的状态最大差均为零。[小批回执](/data/250010109/MoE_Router/experiments/1212_representation_geometry/smoke/receipt.json) · [代码](../../../../../Projects/small-model-moe/code/1212_representation_geometry/)。完整样本沿用上文预测、原生计算与相同的代码。固定故事独立展示，不计入 128 个故事的统计。

## 2026-12-12 · 完整前向与事后检查的预测

[完整回执](/data/250010109/MoE_Router/experiments/1212_representation_geometry/full/receipt.json) 确认未启用任何参数梯度或替换。固定故事的原词问法在原文、换相机、换外套三个条件下，开放词表首选依次是 red、green、red。自然文本的 V 在 L12–L14 局部出现接近 1 的 CKA，L14 到 L15 降低。答案前的相关变化与无关变化到 L19 附近拉开。这些是从完整样本先看到的现象。

**AI 事后诊断，先记录再复算。** 直接使用这次保存的向量和分数。若 V 的突变仅由极大向量主导，按每层中心化后的行范数做单位化再中心化，或统一去掉 L12–L14 中心化能量最高的 1% 位置后，原边界应明显缩小。若仍存在，保留跨位置的几何变化解释。另查读取与答案是否同向。将查询末词对正确颜色与另一人同物品颜色的原生 QK 分差逐头列出。若出现偏好正确位置的头，仍需检查其他头和全词表输出。若没有，保留间接读取解释。这是同一批数据上的探索，不据此认定具体头有因果贡献。

## 2026-12-12 · 同一前文换问题的事后预测

原词题 L19 第 4 号查询头在四个颜色位置中选对 97.8%，全词表首选答对 72.9%。两者分母相同，仍需逐题核对交集。AI 补充检查使用原分数。若只偏爱固定位置，保持四句话的词元完全一致，只更换问题中的主人，两问不可能都定位正确。若两问可同时选对但开放预测出错，则下轮需分别检查定位和答案形成，不能以定位率替代答题率。只比较换人前后提问长度也相同的题对，另列保留数量。该结果不能证明某一头对输出有因果作用。

## 2026-12-12 · 观察结束与判断更新

[四步分析报告](2026-12-12_句内相似性与具体事实读取.md) · [12 页 PDF](../../../../../daily_research_reports/1212/2026-12-12_句内相似性与具体事实读取.pdf) · [问题 07](../../problem_anchors/07_frozen_context_kv/anchor_cn.md) · [代码和复核说明](../../../../../Projects/small-model-moe/code/1212_representation_geometry/README.md) · [归档和来源](../../../../../daily_research_reports/1212/README_cn.md)

**以下为 AI 对照跑前预测的解读。** 同一预训练权重，原生前向，384 篇留出文本与 4,128 个提示。完整前向回执记录用时 22.32 秒，峰值已分配显存 7,937,707,008 字节。小批和完整运行的原生对照误差均为 0。没有训练、激活替换、缓存操作、SAE 拟合或新模型下载。计分和稳健性复查读已有数组。初次出图时删除了一处无效的绘图库导入，未改变数据和统计量。图解导出时另修正分页，最终图和数字只依赖以下数据。

1. **层间几何。** [自然文本 CKA](figures/cka.svg) 与 [同一故事 CKA](figures/fixed_cka.svg) 支持 H 有连续相似带。ΔH 相邻层均值较低。V 的最显眼分界受幅度影响。中心化后 L12–14 能量最大的 31 个位置来自 30 篇，约占这三层各自能量的 31%–33%。重算原矩阵误差为零，去掉这组位置后原分界缩小，等长后缩小更多。保留几何差异，撤回依靠该边界标定语义层段的依据。[分半与错配](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/cka.csv) · [幅度诊断](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/energy.json)
2. **同距句界。** [三组词位比较](figures/boundary.svg) 部分支持预期。相对浅层，中层 V 同句优势增加 0.00931，按文章配对 95% 区间为 [0.00590, 0.01273]。相对深层的区间跨零。旋转后 K 的中层同句差也跨零。没有统一的中层 KV 峰值结论。[预设层段与区间](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/summary.json)
3. **语义对应。** [固定例](figures/fixed_story.svg) 和 [128 组故事](figures/semantic.svg) 都观察到答前词位对所问关系更敏感。换用物品用途后仍出现差异。两种问法分别有 886 和 861 对通过两色双向比较，但只有 631 和 525 对的全词表首选两版都正确，分母各 1,024。削弱了只靠重复物品名的解释，不能排除模板、位置和将要输出的颜色。[逐层分差和正确子集](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/query.csv) · [答案与分母](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/answers.csv)
4. **事后定位检查。** [固定前文换问题](figures/fixed_reading.svg) · [跨头比较](figures/reading.svg)。L19 第 4 号头对目标与另一人同种物品位置的平均 QK 分差，原词为 +1.418，用途为 +1.855。用途题的四位置命中仍较低，说明只比较同一物品的两个人会漏掉其他物品的竞争。保留两种问法全部等长换人题对，原词 979/1,024 对两次均定位正确，用途 503/1,024。固定位置偏好不足以解释结果。该头正确且全词表错误的原词题有 527 次。不能据此把错误归给某一层或某个头。[交叉计数](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/paired_read.json) · [完整按头表](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/attention.csv)

**下一次有区分力的比较。** 同一个基座，先对齐 L3、L13、L23，每次只改一层的 V。在原位置比较原样、已结束句子的均值回填和匹配块长的错位回填，检查按句的细节代价是否更小。用同批目标的单词损失和具体事实保留做判断，区分全体与原本两版都能答对的题。若只在整体损失上相近，不能认定细节保住。此为 AI 建议，未执行。该项不改变[跨轮历史](../../problem_anchors/10_loop_mechanisms/anchor_cn.md)或[长尾更新](../../problem_anchors/08_common_tail_attention_overlap/anchor_cn.md)的证据。研究者保留是否进入干预的决定。

[输入清单与种子](/data/250010109/MoE_Router/experiments/1212_representation_geometry/inputs/manifest.json) · [原生数组](/data/250010109/MoE_Router/experiments/1212_representation_geometry/full/) · [可重绘数据与逐题输出](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/) · [印刷版单图](/data/250010109/MoE_Router/experiments/1212_representation_geometry/figures/) · [校验清单](/data/250010109/MoE_Router/experiments/1212_representation_geometry/SHA256SUMS)

## 2026-12-12 · 从一个故事读懂实测结果

依研究者要求，报告从相机和外套换柜讲到注意力、CKA、词距和定位。图 1 引用固定例的实际分数，图 9 是二维数学例子。用已存向量计算[讲解用的三个词对和权重比](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/worked_example.json)。故事中的三个词对用于示范，选取的例子不参与自然文本汇总。没有新增模型前向或干预。

<a id="owner-item"></a>

## 2026-12-13 · 同一前文里，查到人和查到物品能否分开？

[问题 07](../../problem_anchors/07_frozen_context_kv/anchor_cn.md) · [原分数](/data/250010109/MoE_Router/experiments/1212_representation_geometry/full/stories.npz) · [原题](/data/250010109/MoE_Router/experiments/1212_representation_geometry/inputs/stories.jsonl)

研究者追问答前信号反映了什么，词面匹配能解释多少。**AI 事后复核，计算前记录。** 前一日的“两色”只比较两人同一件物品，未直接检验同一个人两件物品的取舍。本次只对存档分数重新分组，沿用原题、原头 L19 第 4 号和 128 个故事。固定完整前文，变换问题中的人或物品。只比这两处颜色的 QK 分数和两个词表分数，每对问题都排对才算对。四位置和开放词表另计，交叉核对原记录。主表含所有故事，另查两种问法各自换物品前后长度都相同的共同故事。按故事配对重抽。未重新运行、训练或干预模型。

若用途描述主要影响物品选择，同人换物的两次正确率会比同物换人下降更多。若两种都下降相近，优先检查通用句式和位置。如果限制等长后趋势消失或不确定，不能据此选特定关系。改问用途伴随模板与长度改变，即使有差别也不直接判定词面因果或推理能力。

### 复核结果与干预选择

![同一前文下只换人或只换物品，两次均排对的题对比例](figures/question_contrasts.svg)

**先解释两种判定。** 以问 Alice 的相机为例。只换人时，第二问改问 Emma 的相机，只比较两台相机所在的两处颜色。只换物品时，第二问改问 Alice 的外套，只比较 Alice 的两个颜色。左图比答前末词指向两处证据的 QK 分数。右图比模型最后给两个颜色词的分数。两问都必须严格偏向各自正确的一方。模型原有计算没有删掉任何候选。前文保持不变，每种问法有 128 个故事 × 4 种柜色排列 × 2 对问题，共 1,024 对。这和昨天固定问题、交换柜色的配对不同。

| 改问用途前后 | 只换人，物品固定 | 只换物品，人固定 |
|---|---|---|
| L19 第 4 号头，两个证据位置 | 1,022 → 1,024 | 985 → 504 |
| 最终输出，两个颜色词 | 882 → 854 | 493 → 254 |
| 最终输出，开放词表 | 490 → 285 | 475 → 265 |

**AI 解读。** 结果支持改问用途时，困难在同一人两件物品的区分上更明显。把“原词减用途”的降幅按换物减换人，单头的两位置差为 47.2 个百分点，95% 区间 [43.1, 51.4]，最终两色差为 20.6 个百分点 [15.2, 26.3]。每次以完整故事为单位配对重抽，共 5,000 次。限制在两种问法内部换物前后均等长的 58 个共同故事，换物时该头从 452/464 降至 249/464，两色从 213/464 降至 142/464。原词和用途模板彼此仍有长度、句法及词面差别。对照不能把差值全归给重复词，也不排除姓名匹配、固定顺序、物品和用途的常见搭配。

**两个容易混淆的地方。** 用途题在已给定正确物品时，该头两处全对。恢复四处竞争时，换人两问都定位正确的是 503/1,024，复算吻合原记录。开放词表看两问全部答对时，上表两列的降幅相近，因为问哪一个人也得同时选对物品。另核对原报告图 7 的 Emma 拍照例，模型最终给绿色和黄色的分数都为 24.125。原生取最大索引时选中了绿色。该例能说明头排序和返回词有区别，不能说明输出严格偏好绿色。

**下一项区分机制的建议，未执行。** 若要检验模型怎样用事实，先看同词集合、同一提问下能否跟随临时规则反转。把规则放在放柜事实之后，让“拍照”这个游戏口令一版指相机，另一版指外套，另一口令对应关系也交换。平衡句序和正确位置。若基座能跟随两版，在同一层同一头的答前末词，仅替换这两个证据位置间的权重比例，保持权重之和以及原有 V 不变。正反方向都查正确色相对竞争色的分差，用改另一人的两个位置和强度匹配的其他头作对照。若有特异的双向偏移，支持该头传递选择结果。若没有，不能独立认定该头必要或无用。若原模型不跟随规则，先检验任务能力。该方案检验查询选择，先前 V 回填提案检验内容共享，二者均未执行。

[复核表和区间](/data/250010109/MoE_Router/experiments/1213_representation_pair_review/summary.csv) · [逐对记录](/data/250010109/MoE_Router/experiments/1213_representation_pair_review/pairs.csv) · [输入与代码散列](/data/250010109/MoE_Router/experiments/1213_representation_pair_review/receipt.json) · [复算](../../../../../Projects/small-model-moe/code/1212_representation_geometry/contrast_questions.py) · [出图](../../../../../Projects/small-model-moe/code/1212_representation_geometry/plot_contrast_questions.py) · [逐层响应](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/query.csv)
### 2026-12-13 · 追加的替换实验已经完成

保留上面提出预测时的记录。后续研究者授权的定向替换见 [E02 执行日志](../1213_qkv_interchange/log.md) 和[实测对照](../../experiments/07_frozen_context_kv/E02_qkv_interchange/summary.md)。观察阶段的 [E01 回填方案与证据](../../experiments/07_frozen_context_kv/E01_representation_geometry/protocol.md) 与 E02 共用[问题 07](../../problem_anchors/07_frozen_context_kv/anchor_cn.md)。均值回填和缩短缓存仍未执行。
