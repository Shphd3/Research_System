# 长程推理的局部低秩结构与中层 Attention 桥接

## 1. Problem Definition

在冻结的 Qwen3-0.6B-Base 和 Qwen3.5-2B-Base 中，跨题可复用的低秩状态与依赖边是否足以把中层 Attention 的参数谱分量列为后续干预靶点？11 月 30 日讨论将罕见组合与常见局部单元联系起来。Round 1 检验这一假设的表征和注意力预测，范围为冻结前向、SVD/PCA 与离线探针。[1130 讨论及旧题证据](../../explore/1128_feature_grouping/log.md#1130-中层-attention-拆分与长程组合学习) · [Round 1 日志](../../explore/1130_long_range_reasoning/log.md) · [E01 Protocol](../../experiments/02_long_range_reasoning/E01_frozen_edge_spectrum/protocol.md)

## 2. Physical Priors

研究者的工作假设是，少见的长程推理可以由常见的低秩局部操作按少见顺序组合。同一操作即使换题和换措辞，也应具有可复用成分。ProofWriter 的依赖图提供受控参照，OpenThoughts 的切分与边由可复查规则给出，证据范围为抽样后的轨迹。

## 3. Falsifiable Hypotheses

**H1 局部低秩。** 同类步骤跨题族形成的协方差谱更集中，有效秩低于等样本数、同长度随机对照和词汇相似但操作不同的对照。若等样本数或词汇配平后差异消失，短句、重复词或样本秩上限足以解释原差异。

**H2 组合新颖度。** 发现集内多个题族共有的状态簇与边簇能覆盖留出题族。给定路径上的边原语已经见过，2–3 hop 有序路径仍有超出边频率、距离分组与路径长度约束的置换基线的新颖性。若高新颖率伴随低原语覆盖，或置换也同样新颖，则不能把差距归于有序组合。

**H3 状态和关系可读性。** 操作标签和依赖边在题族留出后仍可读出。关系用同文档、同距离无依赖边检验，另外报告近距匹配的灵敏度。竞争解释是按题型格式、短距离或相似措辞分组。

**H4 独立定义待确认。** 本轮先完成用户指定的逐步失败定位（可核验候选结论与 teacher-forced NLL 分开评估）。可标记模型在哪一步选错，H4 不据此判定。

**H5 去共同主子空间。** 与去随机同维正交子空间比较，去前主成分后应更好保留留出依赖边判别力。若差异与随机去同维相当，删去共同方向的特异收益仍待证。

Attention 桥接的预测（AI 提案）是，剩余谱分量对真实远端前提相对距离匹配非边的偏向更强，大奇异值分量对局部句法词的偏向更强。竞争解释是，两类差异由位置、词形、答案格式或注意力集中度产生。

## 4. Mathematical Model

令 \(h_{t,l}\) 为位置 \(t\) 在第 \(l\) 层的原生隐状态，\(P_r\) 为发现集中心化隐状态的前 \(r\) 个 PC 投影。令 \(z_t=E(h_{t,l})\)、\(e_t=h_{t,l}-b_D-\sum_j z_{tj}d_j\)。解码项按 \(P_r d_j\) 与 \((I-P_r)d_j\) 分解，并保留 \(e_t\) 和解码项间交叉能量。状态表征 \(u_i\) 使用剔除句首连接词后的均值及结论位置各一版。有向边读数为 \([u_i;u_j;u_j-u_i]\)。

Attention 质量是指定查询位置对给定 key span 的 softmax 概率之和。谱分量使用原始层输入做离线重算。Q、K 切分后的两个纯分量、混合项、原生概率分母各有不同含义。OV 作用在 value 与输出写入，测写入贡献；读取位置的概率由 QK 决定。

## 5. Computational Realization

ProofWriter 以 gold 图渲染和定位步骤，按原始题源及模板分组。OpenThoughts 单独分析，按题源与近重复分组，保留文本、切分、边依据与两个分词器的索引。PCA、聚类、阈值和线性探针只在发现集拟合。分别报告逐步 teacher-forced NLL 和答案出现前的可核验预测，失败靶点以结论答错定位。对 Attention 使用同文档、同 token 距离的非边与等长功能词或标点对照，保留原生读数，按任务族重采样估计区间。

## 6. Minimal Falsification Tests

在家族留出上配对比较真实前提与匹配非边，再检查 Top 5%、10%、20% 切片是否稳定改变该差，以及该差能否与局部句法质量对照区分。跨家族配对区间稳定为预期方向可支持该模型和面板里的桥接，稳定为相反方向会削弱该提案。区间跨零、匹配覆盖不足或可核验失败样本不足时保留存疑。H1–H3 与 H5 用自身对照分别判定，H2 同时要求可复用及超出相同频率和长度下的置换范围。

判定先看原生读数、发现集锁定的设置、跨题族留出和匹配覆盖。谱切片前登记首读层为 0.6B L13 与 2B L11/L15，秩为 Top 10%。其余已指定层和秩作灵敏度。比较以任务族为重采样单位，双侧 95% 区间。以下均为 AI 提案：当 2–3 hop 的已见原语路径覆盖不足、同距离完全匹配样本不足或可核验模型错误过少时，可报告读数与具体例子，仍保留对应假设的判决。

## 7. Current Evidence

冻结回放在两套固定面板上完成。ProofWriter 的 205 个留出步骤中有 69 个至少被一个模型选错，29 个共同选错。OpenThoughts 可核验的 46 个原文前缀算式在两模型均答对，失败步骤桥接的支持数为零。ProofWriter 远端精确匹配下，剩余谱相对 Top10 的真边优势差点估计在两模型均为负，两个区间均跨零。局部功能词方向随模型反转。状态／边簇的高复用伴随多步新颖预测的削弱。0.6B L13 的全 token PC1 被首位置支配，删去该位置重拟合所得的轴有明显变化。科研判决表为 AI 解读，研究者的裁定待记录。[Round 1 报告](../../explore/1130_long_range_reasoning/round1_long_range_report.md) · [实验 Summary](../../experiments/02_long_range_reasoning/E01_frozen_edge_spectrum/summary.md)

## 8. Claim Boundary And Next Decision

本轮把位置、任务模板和读出条件限定为两个冻结面板。后续是否采用 Attention 拆分与其对学习效率的影响保持开放。下一项决策（AI 提案）是在已定位的共同失败题上，构造会翻转金标的远端前提替换和同距离、同长度非边替换，比较同一查询位置的答案对数赔率差。只有有依赖性的替换确实产生更强反应时，才有依据继续拆解其来源 head 与写入方向。[Round 1 日志](../../explore/1130_long_range_reasoning/log.md)

用户在 Round 2 确认用可翻转金标的单处改动检验远端前提使用，以同题无关改动校准答案变化，再用独立题族的头级补丁与同维等能量谱对照定位。原错位的救回需要独立证明。自然长链独立检验跨题材电路与 H2。[E02 Protocol](../../experiments/02_long_range_reasoning/E02_causal_circuit/protocol.md) · [Round 2 运行日志](../../explore/1130_long_range_reasoning/log.md#2026-12-01--round-2-远端前提因果定位)

E02 在 ProofWriter 的 23 个有效共同错位与正参照上识别出两套模型的核心前提传递头。0.6B 的 OV Top 30% 通过同维随机恢复和同距角色分离门禁。原题增益改善 log-odds，救回比率对照未改善。自然面板仅一处可核验长程错误，未完成跨数据因果复核，H2 超额新颖仍存疑。下一轮优先深入跨层和 MLP 的失效定位（AI 建议），等待研究者裁定。[E02 Summary](../../experiments/02_long_range_reasoning/E02_causal_circuit/summary.md)

E03 检验已定位头在改词与答案完全不重合时能否传递间接后果，并用下游模块补丁区分前提写入不足与后续计算失效。[E03 Protocol](../../experiments/02_long_range_reasoning/E03_nonlexical_mlp_trace/protocol.md) · [日期日志](../../explore/1130_long_range_reasoning/log.md)

E03 已测得无词面重合错题上的头级传递与单层干预效果。2B 对部分间接桥接仍有高恢复，两个模型的单层定向干预均为 0/30。自然题的高精度翻转分母为空。AI 建议沿冻结跨层诊断继续检验，架构取舍由研究者裁定。[E03 Summary](../../experiments/02_long_range_reasoning/E03_nonlexical_mlp_trace/summary.md) · [实验日志](../../explore/1130_long_range_reasoning/log.md)

E04 以新前向比较同一 token 在首、次位置的固定 PC1 能量，进一步比较绝对编号、可见前文与身份。[Protocol](../../experiments/02_long_range_reasoning/E04_first_token/protocol.md) · [运行日志](../../explore/1130_long_range_reasoning/log.md)

E04 实测 0.6B 的首位级表征可由普通词在次位形成，早期前驱可见性与 L2 MLP 的少数通道共同控制 L13 的原 PC1 大激活。[E04 Summary](../../experiments/02_long_range_reasoning/E04_first_token/summary.md) · [执行日志](../../explore/1130_long_range_reasoning/log.md)
