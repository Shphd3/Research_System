# E21 · 从测前问题到可复算的证据

[H21](../../../problem_anchors/10_loop_mechanisms/H21_semantic_write/anchor_cn.md) · [测前协议](protocol.md) · [日志](../../../explore/1223_semantic_write/log.md) · [裁定摘要](summary.md) · [证据索引](detailed.md) · [组会 A](../../../../../../daily_research_reports/1223/meeting_report/semantic_write/A_语义与写入.md) · [组会 B](../../../../../../daily_research_reports/1223/meeting_report/semantic_write/B_重合与读取.md) · [离线演示](../../../../../../daily_research_reports/1223/meeting_report/semantic_write/index.html)

## 0. 先看改变判断的两组证据

同一次读取换到较新的 KV，在网页上减少预测损失。将较新 KV 解读成专门支持考点的证据较弱。换成等长指令，考点分差收益变号。主比较见第 3–5 节。每幅图的读法、解释和源表分别见 [A 版](../../../../../../daily_research_reports/1223/meeting_report/semantic_write/A_语义与写入.md)与[B 版](../../../../../../daily_research_reports/1223/meeting_report/semantic_write/B_重合与读取.md)。

- K 用来给候选历史位置打分，V 是一次产生的原始值，F 是供注意力读取的融合值。V0 还有直读通路。L 是展开计算层，非训练步。令 b 为 L6 读 L5 相比读 L4 的正确项分差增量。网页使用负对数似然下降量，两者均以正为得益，不能比较绝对大小。
- 6 个架构共 26 个时点，P0 已完成。实验二、三使用 Base 第 61,036 步。实验四主测 Full 第 3,000 步，再测同次训练规定的第 6,000 步。分支未过门时不解释分支效应。H1 对题干均值成立，H2 未支持，H3 在第 6,000 步列名称时有条件成立。没有新训练或独立种子。
- 本次复核一份题库中的双措辞、另一份同作者题库以及旧 MMLU 题包。时间、改写、重排、分类器和自助法重复都不增加独立训练次数。首次未过数值检查的输出作废，守卫和同源复算见第 7 节。

## 1. 研究范围和会议依据

这是星宇批准的本机冻结分析。没有新训练、远端提交、重置或写入已有 checkpoint。保持训练中模型的真实权重和参数共享。指定的每次干预都在网络前向中执行。分析代码、题库、门槛和追问由 AI 设计。[原始冻结清单](../../../explore/1223_semantic_write/freeze.sha256) 保留了结果出现前的版本。S1 至 S9 是看到部分结果后提出的鉴别。[实验时间线](../../../explore/1223_semantic_write/log.md)区分了测前信息、观测和对应的补充。

| 讨论 | 如何进入检验 |
| --- | --- |
| 12 月 11、14、16 日的讨论 | 区分题材、学科层次和对细节的需要。这里用数学、物理三级二选一，仅操作化分类层次 |
| [17 日会前](../../../../../../daily_research_reports/1221/meeting_chat/meetings/1217_before.md)、[18 日主会](../../../../../../daily_research_reports/1221/meeting_chat/meetings/1218_main.md)、[KV 专项](../../../../../../daily_research_reports/1221/meeting_chat/meetings/1218_KV.md) | 区分表征重合、继续循环、记忆是否要更新和跨词证据。人名与盒子、两题换问用来限制外推 |
| [21 日对接](../../../../../../daily_research_reports/1221/meeting_chat/meetings/1221_before.md)、[恒杰](../../../../../../daily_research_reports/1221/meeting_chat/meetings/1221_CHJ.md)、[recipe](../../../../../../daily_research_reports/1221/meeting_chat/meetings/1221_recipe.md)、[KV 后段 13:20](../../../../../../daily_research_reports/1221/meeting_chat/meetings/1221_KV.md#L352) | 在恒杰已经训练的结构中解释功能。冻结替换仅测口径内的依赖，不声称导师指定了固定写入间隔 |
| [睿钧 04:06、07:22、09:08](../../../../../../daily_research_reports/1223/kv_overlap/会前对接逐段解读.md) | 固定层换题和固定题包换层分报，分析谱，最后让实际 Q 读。没有睿钧原始实现，这里复建问题和比较 |
| 侧对话“推进1216小模型机制分析” | 检查出现时间、区分分类与多事实绑定、以相同的 L6 分开换 K 和 F，再检验真正的交叉组合 |

## 2. 材料、计数与能力门槛

[模型和题库登记](../../../explore/1223_semantic_write/assets.json)列出模型源码、每个权重、原始 MMLU 面板、分词器和三个题库的 ID、绝对路径和哈希。模型统一 d384、种子 42，每更新步 130,944 个有效训练目标。[网页登记](../../../explore/1223_semantic_write/web_assets.json)的 h21_fresh_269 是 H19 已用的同一批 256 篇，绝不能当成两次独立抽样。每篇使用 128 个输入位置，评分后 32 个下一词。实际分母为 8,192，重抽单位为篇。

| 模型 | 已测时点数 | 最高步 | 学科 | 分支 | 考点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 10 | 61036 | 0011111111 | 0001000111 | 0000001111 |
| Full | 6 | 6000 | 001111 | 000000 | 000111 |
| L5 | 2 | 6000 | 11 | 00 | 01 |
| L8 | 2 | 6000 | 11 | 00 | 11 |
| Nomix | 3 | 61036 | 111 | 000 | 011 |
| Unet2 | 3 | 61036 | 111 | 100 | 111 |

表内按时间排列，1 表示本次通过，0 表示未过。Base 时间点为 100、250、500、1,000、3,000、6,000、15,259、30,518、45,777、61,036 步。Full 用上述前六点。L5 和 L8 只有 3,000、6,000，NoMix、U-Net2 再有 61,036。[逐项过线](../../../explore/1223_semantic_write/timing.csv) · [每种措辞](../../../explore/1223_semantic_write/p0_semantics.csv) · [细分领域](../../../explore/1223_semantic_write/p0_nodes.csv) · [交换顺序](../../../explore/1223_semantic_write/order.csv) · [外部题](../../../explore/1223_semantic_write/p0_real.csv) · [原题行号](../../../explore/1223_semantic_write/real_rows.csv)。

一题族有两种表达。八个考点各 64 族，按每八族整块交替分成拟合与留出，每折 256 族。每题问三个层次，每个层次两个候选名，各排前一次。以完整正确项和竞争项的自回归对数概率差为 m，先在两个次序上取均值，再按正负判正误，平手计半。不是自由作答。两种表达各自的准确率区间下限都超过一半，才允许对该粒度作主解释。同一级的节点合并过线不保证每个节点过线。按八个叶子各重抽 32 族，5,000 次，保留配对。每个主假设报告 95% 和三项校正的 98.33% 区间。补充比较未经全表多重校正，不单靠其显著性作科学结论。

[矩阵与耦合摆等 128 对题，两种措辞](../../../explore/1223_semantic_write/field_pairs.csv)的横纵坐标使用同一个数学减物理的分差。校正用拟合折的平均值为阈值。排序只比较一对题的相对高低，校正与否对它没有影响。

**何时能分。** 主问法的首次过线、截至末点的连续过线、同一对名称下的相对排序是不同标准。考虑同一模型多个时点的区间后，Base 分支首次过线从 1,000 变为 45,777 步。考点第一次仍为 15,259 步，但 45,777 步这次未过更严格标准。时间顺序不能解释为恒定的能力成熟时间。外部 256 道原题仅核查学科，不用 MMLU 原有答案。本次没有量过模型解题的正确率。

**原模型两个输出之间的比较。** 第 3,000 步 Base 考点逐题 251/512，预配的 128 对异类题各两种措辞，173/256 对排序正确，只有 7/256 对各自都对。打乱每道题的词元顺序并保持词表计数后，仍有 173/256 对排序正确。这里同一个题对两个表述联合重抽。相同总数不意味着逐对不变。[逐对分类](../../../explore/1223_semantic_write/pair_cells.csv) · [behavior21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/behavior21.py)。

自编主卷和额外题库来自同一作者。即使按题族隔离，术语、出题风格或相似的公式仍可能跨折出现。[全部留出题干](../../../explore/1223_semantic_write/test_stems.csv) · [128 族额外题](../../../../../../Projects/small-model-moe/code/1223_semantic_write/newdeck.txt) · [逐题原始对数分数](../../../explore/1223_semantic_write/each.csv) · [示例](../../../explore/1223_semantic_write/examples.csv)。

## 3. 三项主判断

| 主量 | 估计及配对 95% 区间 | 三个假设校正后 98.33% 区间 |
| --- | ---: | ---: |
| H1 · F 学科变化减考点变化，百分点 | +6.25 [2.73, 9.96] | [2.08, 10.74] |
| H2 · L2 学科高减低损伤 | −0.00143 [−0.00400, 0.00095] | [−0.00461, 0.00142] |
| H2 · L2 考点高减低损伤 | −0.00024 [−0.00126, 0.00073] | [−0.00153, 0.00095] |
| H3 · 3,000 步配平后 学科 | −0.10012 [−0.11185, −0.08783] | [−0.11464, −0.08514] |
| H3 · 3,000 步配平后 考点 | +0.00888 [−0.02634, 0.04600] | [−0.03333, 0.05376] |
| H3 · 3,000 步配平后 考点减学科 | +0.10899 [0.07388, 0.14689] | [0.06559, 0.15468] |
| H3 · 6,000 步配平后 学科 | −0.03820 [−0.05781, −0.01840] | [−0.06291, −0.01451] |
| H3 · 6,000 步配平后 考点 | +0.05671 [0.03050, 0.08301] | [0.02477, 0.08867] |
| H3 · 6,000 步配平后 考点减学科 | +0.09491 [0.06449, 0.12574] | [0.05788, 0.13228] |

第一行为百分点评分，其余为 nat。H1 统计单位为题族，不把题干位置或四个 KV 头当成额外题目。H2 的方向组只用拟合折提取，K 含位置旋转。每题每头同一注意力移动量 TV = ½Σ|a′−a|，四种方向能够达到的共同最小量再以 0.05 封顶。H3 的 b 是固定 L6 后读 L5 减读 L4 的正确项分差。参考难度采用未干预 L6 的 m，分箱后每档使用两个层级中较小的权重，逐次重抽重新配平。[覆盖与区间](../../../explore/1223_semantic_write/matched.csv) · [所有换读](../../../explore/1223_semantic_write/effects.csv) · [正反向改答](../../../explore/1223_semantic_write/flips.csv)。

- **二。** 题干均值串联各头后进行中心化岭读出。措辞甲拟合、乙评估，再对调。三个层次分别拟合同一容量的二分类器，分支和考点在各自父节点内区分。[各层 K、V、F](../../../explore/1223_semantic_write/probes.csv) · [分层差](../../../explore/1223_semantic_write/probe_deltas.csv) · [节点](../../../explore/1223_semantic_write/probe_nodes.csv) · [20 个随机词表](../../../explore/1223_semantic_write/lexical.csv)。
- **三。** 取前八方向，按主角余弦分 H、L 各四个。在最后一个提问位置把指向题干的打分改为 s′ = s − α qᵀP Pᵀk/√128，再由模型运算。主预测要求两个层级分别往两个方向变化，同时超出对照。不把接近零当成无效的证明。[改动量](../../../explore/1223_semantic_write/movement.csv) · [逐头](../../../explore/1223_semantic_write/perqueryhead.csv) · [扩大屏蔽](../../../explore/1223_semantic_write/stronger.csv)。
- **四。** K 和 F 是两次真实写入的缓存。Full 依然计算 L4、L5 和 L6，改变 L6 读取层可见的 K、F。当前 Q、原始 V0、后续槽和窗口不变。后续隐状态自然重算。以下补回只在 K4、K5 上重新拟合轴，取 K4 + P Pᵀ(K5−K4)，F5 固定。下表为原幅恢复的分差变化，两组改变量可以不同。等 TV 的补查见 B8。[补回与替旧](../../../explore/1223_semantic_write/shares.csv)。

| 步数 | 分层 | 高组 | 低组 | 高减低 |
| --- | ---: | ---: | ---: | ---: |
| 3,000 | 学科 | +0.01094 [0.00877, 0.01320] | −0.00876 [−0.01105, −0.00648] | +0.01970 [0.01607, 0.02339] |
| 3,000 | 考点 | +0.01133 [0.00523, 0.01735] | −0.00510 [−0.01160, 0.00098] | +0.01643 [0.00815, 0.02444] |
| 6,000 | 学科 | +0.00029 [−0.00209, 0.00263] | +0.00524 [0.00283, 0.00769] | −0.00496 [−0.00861, −0.00125] |
| 6,000 | 考点 | +0.00028 [−0.00472, 0.00549] | −0.00789 [−0.01348, −0.00254] | +0.00817 [0.00096, 0.01539] |

## 4. 网页和考点的写入比较

| 步数 | L5 读 L4 | L6 读 L5 | L6 读 L4 | 固定 L6 的差 | 相邻两次换读之差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 500 | 0.0402 [0.0328, 0.0476] | 0.0093 [0.0060, 0.0125] | 0.0228 [0.0181, 0.0273] | 0.0135 [0.0091, 0.0178] | 0.0309 [0.0220, 0.0398] |
| 1,000 | 0.0944 [0.0839, 0.1055] | 0.0139 [0.0100, 0.0179] | 0.0533 [0.0464, 0.0604] | 0.0393 [0.0333, 0.0456] | 0.0805 [0.0694, 0.0919] |
| 3,000 | 0.0689 [0.0591, 0.0786] | 0.0280 [0.0232, 0.0328] | 0.0954 [0.0855, 0.1053] | 0.0674 [0.0591, 0.0758] | 0.0408 [0.0313, 0.0506] |
| 6,000 | 0.0547 [0.0463, 0.0634] | 0.0354 [0.0298, 0.0412] | 0.1139 [0.1015, 0.1275] | 0.0785 [0.0687, 0.0889] | 0.0192 [0.0109, 0.0277] |

前三列是相对完整模型 NLL 增量，正数为受损。固定读取层差是第三列减第二列，相邻差是第一列减第二列。不能用前一个差推出跨阶段规律。[网页逐条件](../../../explore/1223_semantic_write/web.csv) · [同层单路](../../../explore/1223_semantic_write/web_delta.csv)。

令 aₛ = softmax(Q₆Kₛᵀ/√128)，省略相同因果掩码。L6 门前两路拼接的读出 Rₛ = aₛ [V₀, Fₛ]。于是

> R₅ − R₄ = (a₅ − a₄)[V₀,F₄] + a₅[0,F₅−F₄]。

这条恒等式解释了为什么换 K 会改变两路，换 F 只改变一路。它没有假定下一词损失也线性相加。对预测效应分别计算先换 K 和后换 K 的增益，取平均。F 同理。总收益为两项之和。两者之差 F 减 K 就是网页损失 L(K5,F4)−L(K4,F5)。

| 步数 | 量 | 总收益 | K 分摊 | F 分摊 | 固定 K5 的 F 收益 | 加 V5 | 重配旧值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,000 | 网页 NLL 下降 | +0.06740 [0.05906, 0.07582] | +0.00872 [0.00613, 0.01124] | +0.05868 [0.05109, 0.06649] | +0.05778 [0.05007, 0.06557] | +0.02317 [0.01734, 0.02897] | +0.03461 [0.02979, 0.03979] |
| 3,000 | 考点正确项分差提高 | +0.05565 [0.03383, 0.07929] | +0.02045 [0.01065, 0.03023] | +0.03520 [0.01512, 0.05551] | +0.04381 [0.02268, 0.06579] | +0.02473 [0.00648, 0.04358] | +0.01908 [0.00554, 0.03286] |
| 6,000 | 网页 NLL 下降 | +0.07849 [0.06869, 0.08885] | +0.01057 [0.00771, 0.01346] | +0.06793 [0.05852, 0.07772] | +0.06948 [0.05970, 0.07967] | +0.02645 [0.01939, 0.03339] | +0.04303 [0.03637, 0.05042] |
| 6,000 | 考点正确项分差提高 | +0.04143 [0.01916, 0.06415] | +0.02288 [0.01418, 0.03166] | +0.01856 [−0.00094, 0.03907] | +0.01347 [−0.00699, 0.03457] | +0.00182 [−0.01494, 0.01878] | +0.01164 [−0.00007, 0.02373] |

最后三列固定 K5。用 g 表示当前词位、当前头给 V5 的权重。令 I=g(V5−F4)，D=F5−F4−I，则只注入为 F4+I，只重配为 F4+D。两个动作先后顺序也各取一次平均。这一轮的总收益为固定 K5 下替换 F 的收益，不能与前一轮的平均 F 分摊混加。最后只换新槽为 F5+g(V4−V5)，用于检验旧原始值能否代替新槽。[S9 交叉格](../../../explore/1223_semantic_write/web_mix.csv) · [逐篇效应](../../../explore/1223_semantic_write/web_mix_docs.csv)。

## 5. 新题与竞争解释

| 步数 | 问法 | 原生过门 | 答对数变化 / 512 | 考点排序变化，百分点 | 平均分差变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,000 | 列名称 | 是 | 282 → 306 | +3.85 [1.71, 6.04] | +0.05565 [0.03383, 0.07929] |
| 3,000 | 等长指令 | 是 | 331 → 309 | +2.39 [1.03, 3.77] | −0.03963 [−0.07139, −0.00697] |
| 6,000 | 列名称 | 是 | 298 → 304 | +2.99 [1.09, 4.90] | +0.04143 [0.01916, 0.06415] |
| 6,000 | 等长指令 | 是 | 321 → 320 | +1.70 [−0.35, 3.82] | −0.06053 [−0.10200, −0.01834] |

排序为各对考点内部 AUC 的等权均值，表示互异类别的两题被相对排对的比例。所有题对共享原始样本，区间按原题族计算。无论正负，若对应原生行为不通过，只保留诊断解释。[新题门槛](../../../explore/1223_semantic_write/extra_gate.csv) · [新题、排名和校准](../../../explore/1223_semantic_write/extra_effects.csv) · [提示敏感性](../../../explore/1223_semantic_write/format_gap.csv) · [固定折及双折重抽](../../../explore/1223_semantic_write/offset_cells.csv)。

### 补充鉴别清单

**S1 题干和其余位置。** 在 L4 与 L5 两个起点间，将题干、问题提示、已输入的答案前缀各自的 K、F 列分别切换，遍历 2⁶ 种组合。表内前五项是每 512 条的正确数。后二项分别是 512 条中的单条数、256 族中两种措辞同时改变的族数。题干以外的位置同样看过题干，不能把它们都解释成无语义的格式。[S1–3 记录](../../../explore/1223_semantic_write/supplement.md) · [总计](../../../explore/1223_semantic_write/four_cells.csv) · [按组件](../../../explore/1223_semantic_write/split_effects.csv) · [外部原题](../../../explore/1223_semantic_write/split_real.csv) · [转对和转错](../../../explore/1223_semantic_write/double_flip.csv)。

| 步数 | 都旧 | 只换题干 | 只换题干外 | 都新 | 完整模型 | 转对 · 单条 / 两措辞 | 转错 · 单条 / 两措辞 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,000 | 282 | 277 | 291 | 306 | 303 | 41 / 6 | 17 / 2 |
| 6,000 | 298 | 303 | 300 | 304 | 293 | 21 / 2 | 15 / 1 |

**S2 融合值来源。** 原始 V0 直读不变。仅这一次 L7 读取中，F7 重新去掉 V0 后其余槽归一。L8 和 L9 仍读未经替换的 F7。Base 末期探针变动 −10.16 个百分点，原模型的考点命中从 299/512 到 289/512，正确减竞争的分差却增加约 0.1500 nat。[权重](../../../explore/1223_semantic_write/slot_weights.csv) · [读出](../../../explore/1223_semantic_write/slot_probes.csv) · [实际读取，原分差减干预后](../../../explore/1223_semantic_write/slot_action.csv)。

**S3 同题换问。** 末期 Base 只有 38/512 次同一对题换问对象时两问都对，互换题序后四次都对为 0/256。人盒颜色两步题 509/1,024。固定短标签也可能造成复述失败，这项不能确证模型缺少关系能力。[双题](../../../explore/1223_semantic_write/dual.csv) · [配色](../../../explore/1223_semantic_write/p0_binding.csv) · [复述](../../../explore/1223_semantic_write/codes.csv)。

**S4 提示位置是否带着题目信息。** 第 3,000 步，按相同词元长度对齐，原生提示增量相对类别平衡的拟合折原型差为 −0.00381 [−0.01439, 0.00693] nat。464 条有可用对照。按题族配对。将原型换到同类相对异类有差，但选择时知道正确类别，不能据此称原模型会检索。[s4.md](../../../explore/1223_semantic_write/s4.md) · [不同拟合覆盖](../../../explore/1223_semantic_write/context.csv) · [排序](../../../explore/1223_semantic_write/context_auc.csv)。

**S5 提示控制。** 固定两种完整答案，另算首个答案词元。相同提示词元数并不意味着提示语义相同。[s5.md](../../../explore/1223_semantic_write/s5.md) · [门槛](../../../explore/1223_semantic_write/format_gate.csv) · [条件](../../../explore/1223_semantic_write/format_effects.csv) · [拆分](../../../explore/1223_semantic_write/format_alloc.csv)。

**S5 复核后增补。** 以下只对已存分数做事后统计。原题、两种措辞、两类提示和两步都保留。Full 第 6,000 步等长指令的 G1 与 G3 均过门。配平时，列名称的考点减学科 +0.09491，等长指令 −0.18017 [−0.26104, −0.09581]。配平的分箱重合权重为 394/512、291/512，分档会改变两种问法的题目权重。全卷固定原权重时，对照差仍是 +0.18787 [0.14368, 0.23329]。第 3,000 步两种问法配平后考点减学科都为正。两步全卷的考点分差变化都是列名称为正、换指令为负。另一位审阅者独立读取保存的分数计算，方向和原始均值一致。[两步交叉结果](../../../explore/1223_semantic_write/prompt_audit.csv) · [review21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/review21.py)。

**S6、S6b 方向使用和更新。** 去掉某组系数与换成上一写入的系数，都用原生 F。补回从旧 K 出发。按行配平后检验局部幅度，不能直接外推到完全替换的效果。[s6.md](../../../explore/1223_semantic_write/s6.md) · [s6b.md](../../../explore/1223_semantic_write/s6b.md) · [控制项](../../../explore/1223_semantic_write/dose.csv) · [配对差](../../../explore/1223_semantic_write/dose_effect.csv) · [主空间与换读代价](../../../explore/1223_semantic_write/shares_signal.csv)。

在 Full 第 6,000 步，同一 L6 的学科、考点、网页三项恢复收益的高组减低组分别为 −0.00357、+0.00591 和 −0.00125。后两者按 98.33% 区间均含零。旧高组系数与清零在配平前的网页增损差为 0.00284，配平后清零减替旧为 −0.00005 [−0.00114, 0.00102]。不能靠原幅结果判断旧方向是否承载语义。详见 [图 B8](../../../../../../daily_research_reports/1223/meeting_report/semantic_write/B8_repair.svg)。

**S7 新情境。** 八个考点各 16 族，128 个独立题族、256 条判断。原题库和新题库不合并。[s7.md](../../../explore/1223_semantic_write/s7.md) · [分考点](../../../explore/1223_semantic_write/extra_nodes.csv)。

| 步数 | 新题问法 | 原生命中 | 两种措辞 | L5 比 L4 多答对，百分点 |
| --- | ---: | ---: | ---: | ---: |
| 3,000 | 列名称 | 141/256 | 未过 | +4.30 [1.17, 7.42] |
| 3,000 | 等长指令 | 157/256 | 通过 | −3.52 [−6.64, −0.39] |
| 3,000 | 题前列名称 | 146/256 | 未过 | +5.08 [0.78, 9.77] |
| 6,000 | 列名称 | 161/256 | 通过 | +3.52 [0.00, 7.42] |
| 6,000 | 等长指令 | 146/256 | 未过 | −5.08 [−9.38, −0.78] |
| 6,000 | 题前列名称 | 170/256 | 通过 | +3.91 [0.78, 7.03] |

**S8 评分偏好。** 在拟合折估每对名称的平均对数偏好，其余为题目相对分数。四格替换分摊答对数，两个折各自重抽。平衡标签的平均正确项分差不随同一常数改变。不能用固定偏好解释观察到的全部分差或排序。[s8.md](../../../explore/1223_semantic_write/s8.md) · [参数](../../../explore/1223_semantic_write/cal_params.csv)。

配平后 6,000 步学科题中数学和物理的权重为 43.48% 与 56.52%。另一个拟合折估计的数学偏好增加 0.21985，按两类权重差折算成 −0.02868 nat。扣除后，学科余项 −0.00952 [−0.02265, 0.00351]，考点余项 +0.04951 [0.02676, 0.07320]。后者仍可能受词面、难度和分数尺度影响。保留测前 H3 判据，不用余项替代它。[各档权重](../../../explore/1223_semantic_write/match_mass.csv) · [分数分解](../../../explore/1223_semantic_write/match_parts.csv) · [match_audit21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/match_audit21.py)。

**S9 网页交叉换读。** 见第 4 节。[s9.md](../../../explore/1223_semantic_write/s9.md) · [3,000 步终端记录](../../../../../../../MoE_Router/experiments/1223_semantic_write/webmix01.log) · [6,000 步终端记录](../../../../../../../MoE_Router/experiments/1223_semantic_write/webmix02.log)。

## 6. 会前讨论的几何复建

MMLU 两批分别是 16 小科 × 32 或 16 题，各取前 20 个词元。每包 8 题构成逐头 160×128 的矩阵。前八个右奇异向量作列，重合 O = ‖UᵀV‖²_F / 8。先在同层比较两包不同题，再固定同包比较两个写入。四个 KV 头在同一比较内平均，五次分包给敏感性范围。固定每科八题组成可独立重排的 128 题区组，只有 4 和 2 组。报告范围，不能当成数百个独立观测。[两批](../../../explore/1223_semantic_write/bag_summary.csv) · [同层](../../../explore/1223_semantic_write/bag_within.csv) · [两层](../../../explore/1223_semantic_write/bag_draws.csv) · [区组范围](../../../explore/1223_semantic_write/bag_range.csv) · [分写入](../../../explore/1223_semantic_write/bag_depth.csv) · [自编题分组](../../../explore/1223_semantic_write/geom_hierarchy.csv)。

固定真实 K 投影输入，对各头的奇异值调平但保留矩阵总平方和、奇异向量和实际位置处理。噪声输入是单独的充分性对照。调平会改变各向异性，不能把重合差解释成语义占比。[真实输入](../../../explore/1223_semantic_write/geom_projection.csv) · [噪声](../../../explore/1223_semantic_write/noise.csv) · [各头方向](../../../explore/1223_semantic_write/common_axes.csv) · [历史提取差异](../../../explore/1223_semantic_write/depth_sources.csv)。

## 7. 技术失败、保护与复查

首次在真实题改变提问后缀时，2/152 行前缀的隐状态偏差超过 10⁻⁴，最大 0.123512。专家得分接近并列，变长矩阵乘法的舍入造成换路。此次数据作废。将专家乘法行数固定到 128 的整块，仍依原参数、门和 top-3 前向。两种实现逐模块直接比时，额外检查绝对峰值 0.000214，未过 10⁻⁴。相对 L2 小于 3×10⁻⁶，峰值相对量低于 10⁻⁵。对身份、原样替换、未来位置的原检验保留 10⁻⁴ 阈值。使用原生变长实现另外核对 Base 61,036 和 Full 的原生回答及 Full 两种换读。九组 6,000 步候选比较的改答数均为零。对比两种算子时，原始分数尾差并非全零。个别换读的峰值到 0.00106 nat，在分支题。该差异和相同实现下的同值替换分开记录。[原实现复算](../../../explore/1223_semantic_write/numerics.csv) · [回放核查](../../../explore/1223_semantic_write/p0_qa.csv) · [首次失败](../../../../../../../MoE_Router/experiments/1223_semantic_write/p0a01.log) · [定位](../../../../../../../MoE_Router/experiments/1223_semantic_write/diag01.log) · [算子绝对差](../../../../../../../MoE_Router/experiments/1223_semantic_write/check02.log) · [相对差](../../../../../../../MoE_Router/experiments/1223_semantic_write/check03.log)。

复算包括 26 个模型时点的 P0 体检、39 项统计的额外重抽。第二条路径用矩阵内积与原生 SVD 复核 2 批 × 5 次分包 × 4 个均值，40 项误差均低于 10⁻¹⁴。[独立矩阵复算](../../../explore/1223_semantic_write/bag_check.csv) · [independent21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/independent21.py)。

复算直接读取逐题 logp。独立实现按类别分层的重抽，重做分类器、H2 方向正交与移动量、H3 分箱、拆分控制、网页收益和 S9。用原种子和 5,000 次重抽核数后另用种子 52017 重抽 8,000 次。这是分析核对，不能替代新题或新训练。[复核表](../../../explore/1223_semantic_write/recheck.csv) · [check21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/check21.py)。

## 8. 最短复算与档案

在 Research_System 根目录，下列命令只读取已保存的分数，并重新生成复核表，不运行模型。

\`\`\`bash
source Projects/small-model-moe/code/1223_semantic_write/env.sh
python "$SX/check21.py"
python "$SX/review21.py"
\`\`\`

- **原始执行档案**　[1223_semantic_write/](../../../../../../../MoE_Router/experiments/1223_semantic_write)。p0_* 为完整候选对数分数，feats_* 与 maps_* 为读出输入和方向，h2_*、h3_* 与 aux_* 为干预和强度，slice_* 是六类位置组合，web_* 与 webmix_* 是逐目标损失，share_* 是补回。weights 文件由各模型目录持有。[原始输出哈希](../../../explore/1223_semantic_write/archive.sha256) · [代码和统计哈希](../../../explore/1223_semantic_write/analysis.sha256) · [成品哈希](../../../explore/1223_semantic_write/delivery.sha256)。
- **运行与数据**　[env.sh](../../../../../../Projects/small-model-moe/code/1223_semantic_write/env.sh) · [sources.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/sources.py) · [tasks.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/tasks.py) · [runner21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/runner21.py) · [stable21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/stable21.py) · [behavior21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/behavior21.py) · [times21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/times21.py)。模型改变按严格权重登记，未来前缀检查按首批执行。[第 6,000 步逐项顺序](../../../../../../Projects/small-model-moe/code/1223_semantic_write/repeat21.sh) 中 gate 必须先执行。S9 在 primary 后按相同步数单独运行。这里不需要重新启动。
- **实验二、三、四**　[extract21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/extract21.py) · [probes21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/probes21.py) · [edits21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/edits21.py) · [editstats21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/editstats21.py) · [recheck21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/recheck21.py) · [strength21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/strength21.py) · [webmix21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/webmix21.py)。
- **重合与语义诊断**　[geom21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/geom21.py) · [extra_geom.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/extra_geom.py) · [layers21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/layers21.py) · [slot21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/slot21.py) · [contrast21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/contrast21.py) · [split21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/split21.py) · [decompose21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/decompose21.py) · [context21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/context21.py) · [format21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/format21.py) · [shares21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/shares21.py) · [dose21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/dose21.py) · [deck21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/deck21.py) · [interpret21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/interpret21.py) · [bias21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/bias21.py)。
- **图和教学**　[plots21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/plots21.py) · [plotsB21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/plotsB21.py) · [extrafig21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/extrafig21.py) · [mixfig21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/mixfig21.py) · [field21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/field21.py) · [focus21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/focus21.py) · [brief21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/brief21.py) · [reports21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/reports21.py) · [teach21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/teach21.py) · [page21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/page21.py) · [records21.py](../../../../../../Projects/small-model-moe/code/1223_semantic_write/records21.py)。
