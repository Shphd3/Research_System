# Round 1 长程推理与中层 Attention 谱桥接

**认识更新（AI 解读）。** 局部操作可读、局部簇复用、多步顺序新颖、参数谱读取真前提，是四个需要分别成立的预测。在本轮面板上，局部状态和依赖边可以有很高的簇覆盖，可读性也有局部信号。给定已见的边原语，ProofWriter 的多步顺序比置换更常复现。两模型对 Attention 谱切片的功能词偏好方向相反，严格匹配下未观察到跨模型稳定的剩余谱远端前提优势。下一步值得直接检验的是，模型的答案会不会随真前提的改变而变，且比匹配非边的改动更敏感。[问题 Anchor](../../problem_anchors/02_long_range_reasoning/anchor_cn.md) · [Protocol](../../experiments/02_long_range_reasoning/E01_frozen_edge_spectrum/protocol.md) · [资产审计](asset_audit.md) · [日期日志](log.md)

## 失败定位

冻结模型各回放 150 道 ProofWriter 和 30 条 OpenThoughts。ProofWriter 各深度 2/3/5 有 50 题，发现/留出各 90/60；有 1,202 条结构化 gold 边和 511 个可核验结论探针。给相同已知事实和先前的 gold 步骤，以平均候选 NLL 作二选一。高 NLL 的步骤另外保存。留出 205 个步骤中有 **69 个位置被至少一个模型选错**，其中 29 个共同选错。

| 冻结模型 | ProofWriter 留出步骤 | 选错位置 | 留出最终推导 | OpenThoughts 留出原文算式续接 | OpenThoughts 留出独立代码读出 |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B-Base | 150/205 | 55 | 39/60 | 22/22 | 4/5 |
| Qwen3.5-2B-Base | 162/205 | 43 | 42/60 | 22/22 | 4/5 |

ProofWriter 改用累计 NLL 时两个模型分别为 149/205、162/205。OpenThoughts 科学组为物理，15/15 条按来源和模板留出。规则识别得到 140 条边。全体 46 个原文前缀算式候选在两模型上均答对。6 个算式位置有入边，其中 3 个在留出集。算式的局部操作数已经出现在前缀内。两个模型在独立代码提示上各错 1 个，关联步骤的轨迹 Attention 仍为单独测量。[任务族行为区间](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_results/attention_behavior/behavior_family_summary.csv) · [失败逐行记录](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_results/attention_behavior/behavior_failures.csv) · [逐步 NLL](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_results/attention_behavior/teacher_forced_steps.csv)

## Attention 读取谱

按同文档、同 token 距离、相同 key 长度配真前提和非边。主读取距离至少 32 token，按任务族重采样。0.6B L13 共有 90 条合格匹配边，跨 48 个题族；2B L11/L15 共有 71 条，跨 41 个题族。匹配质量取源步骤末尾至多 16 个 token，CSV 同时保存完整源跨度质量。约 3/10 的远端边进入可配对主比较；不同目标 query 可形成完全同距配对，同 query 子集另列。

| ProofWriter 留出远端对照（pp/每 key token，95% 题族区间） | Qwen3-0.6B L13 | Qwen3.5-2B L11/L15 |
|---|---:|---:|
| 原生真边 − 非边 | −0.140 [−0.218, −0.060] | +0.176 [−0.022, +0.415] |
| 剩余谱 − Top 10% 的真边相对非边优势 | −0.022 [−0.131, +0.076] | −0.125 [−0.275, +0.008] |
| 剩余谱 − Top 10% 的局部功能词质量 | −0.524 [−0.695, −0.359] | +0.325 [+0.212, +0.446] |
| 仅选错步骤的真边优势差，探索性 | +0.238 [+0.076, +0.401]，25 边／18 族 | −0.002 [−0.231, +0.197]，17 边／11 族 |

放入全部精确匹配距离时，谱分量的真边优势差为 +0.991 和 −0.260 pp/token，跨模型符号相反。两模型在三个秩切片上的局部功能词方向始终相反。0.6B 选错子集上的正效应可用来提名个案，2B 上未复现。开放轨迹的原文算式失败子集为空。注意力图的两支各有 softmax 分母，按原生 Q/K 分母做 logits 分解时混合项不可省略。原生输出重算最大相对误差 0.5792%，四项加和最大误差 \(2.10\times10^{-5}\)。OV 另固定原生概率测 V 写入范数。第一位置为实际文本首 token。[谱效应和区间 CSV](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_results/attention_behavior/attention_family_effects.csv) · [匹配覆盖](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_results/attention_behavior/attention_match_coverage.csv) · [数值校验](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_results/attention_behavior/attention_numeric_summary.csv) · [Fig. 3 PNG](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_results/attention_behavior/fig3_midlayer_attn_svd_edges.png) · [Fig. 3 PDF](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_results/attention_behavior/fig3_midlayer_attn_svd_edges.pdf)

## 字典与 PCA 能量

Qwen-Scope 使用原生 resid_post 直入编码器，PCA 只用于分析表征与拆解解码贡献。两面板共 516,026 个已编码 token／层位置的第 50 个激活均为正，发布示例的 Top50 和 Top50 后 ReLU 在这些位置相同。2B L12 的 SAE 重构误差占原生残差平方能量，在 ProofWriter 为 23.28% [23.08%, 23.48%]，OpenThoughts 为 17.72% [17.15%, 18.34%]。把解码器偏置单列后，Top16 PCA 分量占解码和能量的 39.82% 和 28.34%。各特征贡献的非正交交叉项占解码和能量的 55.13% 和 57.85%。对这一组向量解释能量时，逐特征平方范数之和需要加上交叉项。0.6B L13 的 A22 共享编码解码误差占原生能量的 17.29% 和 18.49%。E16 独立保留 L27 MLP 输入重构读数，A17 完成资产审计。 [字典能量 CSV 目录](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_results)

## 表征与多步组合

以 0.6B L13 和 2B L12 为阅读点，使用剔除句首连接词后的步骤均值。发现集独立拟合 PCA、聚类和线性探针。剔除主子空间的主读数是 16 维，其余秩和步骤末 token 口径保留在 CSV。依赖判别使用同文档的精确同距非边，平衡准确率的机会水平为 50%。

| 面板与层 | 状态 BAcc 原生 → 去 Top16 | 精确依赖边覆盖 | 关系 BAcc 去 Top16／去随机16 | 配对差，pp 与 95% 区间 |
|---|---:|---:|---:|---:|
| ProofWriter 0.6B L13 | 60.33% → 58.91% | 89 对／43 族 | 58.43%／60.11% | -1.69 [-7.69, +4.00] |
| ProofWriter 2B L12 | 64.12% → 66.32% | 57 对／35 族 | 53.51%／54.39% | -0.88 [-4.72, +2.94] |
| OpenThoughts 0.6B L13 | 43.52% → 39.96% | 20 对／11 族 | 57.50%／47.50% | +10.00 [-3.13, +21.88] |
| OpenThoughts 2B L12 | 50.74% → 42.03% | 17 对／8 族 | 61.76%／64.71% | -2.94 [-14.29, +6.25] |

放宽为近距匹配时，OpenThoughts 去 Top16 相对去随机同维提高 +18.42 pp [8.33, 30.77] 和 +12.34 pp [4.63, 19.39]。精确配对的点估计跨模型方向不同，区间均跨零。放宽距离后覆盖更高，同时对照条件改变，现有结果还不能分开这两个因素。

PCA 的发现集位置审计显示，0.6B L13 的 PC1 在两个面板分别解释 99.74%／99.59% 的中心化方差，首 token 贡献其中 99.17%／99.21% 的投影能量。排除位置 0 重拟合后，PC1 方差占比变为 8.69%／7.61%，与原方向的绝对余弦仅 0.003／0.098。2B L12 的相应 PC1 方差只有 9.18%／5.49%，排除首位置前后方向余弦均约 0.998。相同的 PCA 操作在两个模型上移除了不同结构。此处重拟合用于诊断方向来源，后续留出读出仍用原先的发现集 PCA。[位置审计](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_representations/pca_position_audit.csv)

操作低秩有局部支持。OpenThoughts 0.6B 的 compare_cases 有效秩 9.22，对照为同长度 10.37 与相似词汇 10.17，配对秩差区间分别为 [−2.09, −0.31] 和 [−1.93, −0.03]，来自 12 族、3 域。2B 的 state_conclusion 为 7.69，对照 9.87 与 9.14。操作按规则标注，这些是各类别的名义区间。ProofWriter 两个模型的单前提与合取操作在两类对照上的配对区间均跨零。

| 面板与层 | 状态／1-edge 复用率 | 2-hop 真有序新颖率／距离置换 | 3-hop 真有序新颖率／距离置换 |
|---|---:|---:|---:|
| ProofWriter 0.6B L13 | 94.63%／93.46% | 0.00%／1.76%，n=310，差 -1.76 [-3.67, -0.16] pp | 1.73%／31.07%，n=173，差 -29.33 [-32.06, -26.48] pp |
| ProofWriter 2B L12 | 92.68%／91.98% | 0.33%／3.45%，n=299，差 -3.12 [-4.27, -1.85] pp | 1.81%／33.15%，n=166，差 -31.34 [-35.44, -27.08] pp |
| OpenThoughts 0.6B L13 | 98.89%／86.90% | 38.89%／78.73%，n=18，差 -39.84 [-55.45, +21.49] pp | 覆盖不足 |
| OpenThoughts 2B L12 | 99.56%／96.43% | 56.00%／75.78%，n=25，差 -19.78 [-27.92, +21.48] pp | 覆盖不足 |

复用判据要求步骤或边落入发现集中跨至少两个任务族的簇半径。路径新颖率的分母只包括其边原语已见的路径，n 为该分母。两套自然轨迹在发现集都没有可用于比较的 3-hop 路径。模型、面板和簇字典始终分别拟合。[汇总表征 CSV](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_representations/representation_metrics_all.csv) · [ProofWriter 0.6B L13 指标](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_representations/proofwriter/qwen06/representation_metrics.csv) · [ProofWriter 2B L12 指标](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_representations/proofwriter/qwen35/representation_metrics.csv) · [OpenThoughts 0.6B L13 指标](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_representations/openthoughts/qwen06/representation_metrics.csv) · [OpenThoughts 2B L12 指标](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_representations/openthoughts/qwen35/representation_metrics.csv) · [Fig. 1 PNG](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_representations/figures/fig1_pca_sae_relation_readout.png) · [Fig. 1 PDF](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_representations/figures/fig1_pca_sae_relation_readout.pdf) · [Fig. 2 PNG](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_representations/figures/fig2_h1_h2_reuse_vs_novelty.png) · [Fig. 2 PDF](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_representations/figures/fig2_h1_h2_reuse_vs_novelty.pdf)

## 成功、失败与簇内样本

下表列 8 条模型实例，共 5 个独立题目。真前提质量为同一 head 内目标跨度总概率。完整案例给出候选 NLL、精确 query token、前提和匹配非边，以及每个切片权重最高的 5 个 token。[可读案例](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_results/attention_behavior/attention_cases_readable.md) · [案例数据](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_results/attention_behavior/attention_cases_selected.jsonl)

| 模型与位置 | 真前提或评分题面 | 金标与预测 | 真前提质量，原生／Top10／剩余 |
|---|---|---|---|
| 0.6B，ProofWriter D5-860 步 26 | The bear is kind. | The bear eats the cow.，正确 | L13 h15，3.85%／5.86%／0.22%，距离 203 |
| 0.6B，ProofWriter D5-404 步 21 | The cow is big. | The cow likes the lion. → The cow likes the dog. | L13 h4，3.63%／4.99%／0.91%，距离 178。Top10 的高权重含 The，余谱含 then。 |
| 2B，ProofWriter D5-860 步 24 | The bear is kind. | The bear needs the tiger.，正确 | L11 h1，72.43%／9.70%／11.55%，距离 193。原生最高词为前提中的 The。 |
| 2B，ProofWriter D5-369 步 24 | The cow likes the tiger. | The cow is cold. → The cow is kind. | L15 h1，6.39%／4.80%／3.94%，距离 192 |
| 0.6B，OpenThoughts 06269 步 24 | \(E_1=-13.605698\) eV | \(-12.093954\) eV，正确 | L13 h9，2.79%／3.17%／1.36%，距离 86，配距误差 1 |
| 2B，OpenThoughts 06269 步 24 | 同一能级前提 | \(-12.093954\) eV，正确 | L15 h4，3.12%／1.52%／0.44%，距离 85，配距误差 1 |
| 0.6B，OpenThoughts 03176 | 独立代码测试，原轨迹写 “So the code is correct.” | 4 → 3，平均 NLL 1.444 → 0.944 | 独立提示 |
| 2B，OpenThoughts 03176 | 同一独立代码测试 | 4 → 3，平均 NLL 2.946 → 2.571 | 独立提示 |

0.6B L13 的去 Top16 句均值在 ProofWriter 簇 4 收纳了跨题族的属性推导 “The bald eagle is big.” 和 “The cat is nice.”。OpenThoughts 单独拟合的簇 4 收纳了步骤 “Let's set y = x², then the equation becomes y² − 15y + 56 = 0.” 和 “Let me solve the quadratic inequality \(y^2-6y+8\leq 0\).” 两条自然轨迹的操作标签都是 derive_expression。[ProofWriter 簇样本](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_representations/proofwriter/qwen06/cluster_examples.csv) · [OpenThoughts 簇样本](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_representations/openthoughts/qwen06/cluster_examples.csv)

## 判决

| 假设 | 本轮判决 | 实测依据和适用范围 |
|---|---|---|
| H1 同类操作跨题族低有效秩 | 存疑 | 自然轨迹个别规则操作同时低于两个匹配对照。两模型支持的具体类别不同，整体预测待有更多题族和可审查操作标签验证。 |
| H2 局部复用且多步组合更独特 | 证伪（ProofWriter 的超置换预测） | 两模型主读层的状态与单边复用率都超过 91%。给定已见原语，两个模型的 3-hop 新颖率分别为 1.73% 和 1.81%，置换为 31.07% 和 33.15%。步骤均值下，跨两模型的 17 个层位比较方向一致，区间均低于零。OpenThoughts 2-hop 区间较宽，3-hop 发现集缺覆盖。 |
| H3 状态和依赖关系可聚类、可读出 | 支持（有界） | 可读性主要见于步骤操作标签和部分边设置。精确边配对的样本数低，自然轨迹的规则标签和词汇、格式仍可能相关。 |
| H4 | 存疑 | 独立判据待研究者定义。失败位置及其因果前缀已提供。 |
| H5 去前主成分比去随机同维更保留关系信息 | 存疑 | 四组主读层精确边配对差的区间均跨零。自然轨迹的近距配对两组为正。0.6B PC1 明显集中于首 token。 |
| Attention 参数谱桥接 | 存疑 | 远端精确匹配主读数未支持稳定的余谱优势。局部功能词偏好随模型反向。0.6B 的选错子集有正效应，2B 未复现。 |
