# 共享 Attention 中的公共分差与长尾更新重叠

[V5 分组步长与优化器对照](../../explore/1221_v5_opt_side/log.md)

[08.07　只限本行和两词的差别](subanchors/08_07_record_scope_anchor.md) · [E15 独立复核](../../experiments/08_common_tail_attention_overlap/E15_record_scope/protocol.md)

[08.06　问题与记录中的同词角色](subanchors/08_06_joint_roles_anchor.md) · [E14 联合检索](../../experiments/08_common_tail_attention_overlap/E14_joint_roles/protocol.md)

[08.05　首轮怎样组织记录和提问](subanchors/08_05_first_read_anchor.md) · [E13 位置读取干预](../../experiments/08_common_tail_attention_overlap/E13_first_read/protocol.md)

[08.04　未练格与条件复用](subanchors/08_04_condition_reuse_anchor.md) · [E12 训练干预与角色对照](../../experiments/08_common_tail_attention_overlap/E12_condition_reuse/protocol.md)

[08.03　条件能否跨物品复用并引导下一轮选择](subanchors/08_03_condition_loop_anchor.md) · [E11 单条件与组合](../../experiments/08_common_tail_attention_overlap/E11_condition_loop/protocol.md) · [12 月 16 日记录](../../explore/1216_condition_loop/log.md)

**总目标是保住已有能力，让模型用更少的训练词元学会并持续答对低频组合。** 我们要据此判断 Attention 中哪些计算值得共享，哪些更新值得分开。

**当前审阅 [08.02　模型能否利用 Common 选中长尾组合所需的证据？](subanchors/08_02_common_guided_selection_anchor.md)** V5 假设能选对组。现在要检验，模型从上文提取的粗信息能否帮助它自己选对组。

[08.01](subanchors/08_01_common_tail_function_anchor.md)保留城镇任务中跨情境复用的判据。下文保留各版实验原有的分组与分母。

## 1. Problem Definition

在公共预测已经学稳的模型里，公共信息会压低多少长尾证据的注意力权重？保留已有预测又会限制多少长尾更新？用理论 v1 的 \(A\) 和 \(\kappa\) 估计这两种影响，为 Attention 内部的 QKV 拆分提供依据。两路拆分后仍读取完整语境。[理论 v1](/root/.codex/attachments/52854b6b-6ffc-4eb2-b368-1f0b8344b6d2/共享与分离长尾学习效率_v1.md) · [双路 Attention 问题](../04_independent_qk/anchor_cn.md)

[E01 日期日志](../../explore/1210_common_tail_attention_overlap/log.md) · [E01 Protocol](../../experiments/08_common_tail_attention_overlap/E01_uncentered_v1_measurement/protocol.md)

E02 在 v1 双位置任务中显式构造公共敏感参数，固定公共预测，比较相同公共分差下有无更新重叠的学习曲线。该合成对照检验统一等效进展假设。其科学范围独立于 E01 的语言模型测量。[E02 日期日志](../../explore/1211_common_tail_synthetic_overlap/log.md) · [E02 Protocol](../../experiments/08_common_tail_attention_overlap/E02_synthetic_overlap/protocol.md)

E03 复用 E02 合成任务，检验参数分离能释放多少信噪比、稳定学习率和样本效率。竞争解释是重叠只改变梯度尺度，信噪比变化来自专家条件聚合。用同一有效状态的匹配梯度、总体梯度、配对有限批量和稳定学习率扫描区分。[E03 Protocol](../../experiments/08_common_tail_attention_overlap/E03_snr_lr_scan/protocol.md) · [日期日志](../../explore/1211_common_tail_synthetic_overlap/log.md)

E04 转向 32 位置的受控自然语言检索。从同一公共检查点比较自然语言与正交表示，以及公共分数、重叠和理想分离的证据。[E04 Protocol](../../experiments/08_common_tail_attention_overlap/E04_natural_retrieval/protocol.md) · [日期日志](../../explore/1211_natural_retrieval/log.md)

[12 月 14 日分块重叠实验](../../explore/1214_evidence_gradient/log.md)检验 E01 的高热度问答与不要求特定事实的预测是否给出相似的公共敏感方向。

## 2. Physical Priors

在共享注意力头内，证据和干扰位置参与同一个 Softmax。v1 将公共知识保留近似为局部约束，要求小幅更新 QKV 后，选定的公共预测在一阶近似下保持不变。

## 3. Falsifiable Hypotheses

v1 预测公共分数会压低一部分长尾证据的读取权重，保留公共预测会减少长尾损失的一阶下降量。竞争解释是位置偏好造成分差，或者长尾梯度虽有重叠，原始更新仍能保住公共预测。

## 4. Mathematical Model

### 公共分差 \(A\)

\(A\) 衡量公共内容给干扰位置带来的相对分数优势。对一个注意力头，\(q\) 是查询向量，\(k_j\) 是位置 \(j\) 的 Key。下标 \(R\) 表示去掉各自公共分量后的向量。令 \(\beta\) 为模型实际的注意力缩放系数，则

\[
s_{C,j}=\beta\big(q^\top k_j-q_R^\top k_{R,j}\big),\qquad
A=s_{C,j^-}-s_{C,j^+}.
\]

\(s_{C,j}\) 包括所有涉及公共分量的 QK 项。\(j^+\) 是正确证据位置，\(j^-\) 是干扰位置。\(A>0\) 表示公共分数偏向干扰位置。\(A\) 采用 Softmax 前的缩放分数口径。

### 更新重叠 \(\kappa\)

\(\kappa\) 衡量长尾梯度有多少能量落在公共预测敏感的方向上。令 \(\theta=(W_Q,W_K,W_V)\) 是同一层的共享 QKV 参数，\(f_C\) 是待保留的公共预测，\(P_C\) 是对 \(J_C=\partial f_C/\partial\theta\) 行空间的正交投影。令 \(R_i\) 为长尾簇 \(i\) 的平均预测损失，\(g_i=\nabla_\theta R_i\)，\(p_i\) 为该簇在目标语料全部长尾样本中的频率。

\[
\kappa=\frac{\sum_i p_i\|P_Cg_i\|_2^2}{\sum_i p_i\|g_i\|_2^2}.
\]

严格保留公共预测时，步长为 \(\eta\) 的投影 SGD 更新是 \(-\eta(I-P_C)g_i\)，其中 \(I\) 是恒等算子。将更新代入一阶损失变化并按簇频率汇总，长尾下降量保留原来的 \(1-\kappa\)。

## 5. Computational Realization

**样本。** 公共集选高频且已能稳定预测的目标。长尾集选真实文本中的低频实体、关系与事实，按语义频率分簇。两组匹配领域和长度。频率取自训练语料或明确标注的参考语料。拟合和验证按文档与事实分开。

公共 Q/K 与公共目标梯度均按样本保留原始向量，用未中心化 SVD 拟合方向。长尾梯度按 v1 在簇内先取平均。

- **测 \(A\)。** 用独立公共样本的 Q、K 拟合各自的低秩公共方向。沿用模型的归一化、RoPE 和 Q/K 头对应关系。固定查询，配对交换证据与干扰的位置。报告 \(A\) 的分位数与 \(P(A>0)\)。在相同候选、因果掩码与 V 下移除 \(s_C\)，重算证据的总注意力权重和答案负对数似然（NLL）。用同秩随机方向作为对照。
- **测 \(\kappa\)。** 首轮以公共样本目标词元的对数概率作为 \(f_C\)，用其梯度做低秩 SVD，估计 \(P_C\)。在独立长尾样本上先对簇内 NLL 梯度取平均，再按 \(p_i\) 汇总投影能量和总能量。报告不同秩下的 \(\kappa\) 及同秩随机对照。以同一步长比较原始与投影 SGD 单步，在独立留出集读两组 NLL 的变化。再把原始更新缩到同等位移范数，检查保护效果是否来自更新方向。

| 模型 | 测量用途 |
|---|---|
| Qwen3-0.6B-Base | 校准 QKV 取值、证据配对与低秩投影。已有冻结前向可复用。 |
| Qwen3-8B-Base | 在最终预训练检查点主测。以 Block24 为主，Block28 作层间复核，层号从零起。 |
| 项目 A0 | 取同一轨迹的 0.5B、19B、37B 有效训练词元检查点。在同层和同一份样本上测两项随训练阶段的变化。 |

[1209 测量方案](chatgpt-conversation://6b1a6e31-4a94-83e8-b50e-165268562687) · [Qwen3-8B-Base 本地配置](/data/share/Qwen3-8B-Base/config.json) · [A0 训练记录](/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline/README_cn.md)

## 6. Minimal Falsification Tests

去掉公共分数后，若证据权重提高且答案 NLL 降低，效果强于同秩随机对照，则支持读取竞争。同一步长下，若投影减小公共 NLL 的升幅，同时减小长尾 NLL 的降幅，则支持保留公共预测会限制长尾更新。再用等范数对照确认公共 NLL 的改善来自方向选择。方向相反会削弱对应机制。文档配对区间覆盖零时，证据不足。

## 7. Current Evidence

E01 完成六个层位的测量。8B 的 L24 与 L28 去公共分数后，长尾答案首词元 NLL 变化分别为 +0.165 和 −0.081 nat。六个层位的原始长尾更新均降低公共与长尾两组的平均留出 NLL。架构对照的取舍待研究者讨论。[E01 汇总](../../experiments/08_common_tail_attention_overlap/E01_uncentered_v1_measurement/summary.md)

E02 在固定 \(A=-0.016\) 时，D10 将 \(\kappa\) 从 0 提到 0.65，总体梯度首达步数从 5,221 增至 14,915。显式冻结的公共误差为零。两种有限批量保留了重叠减速。该证据对应 v1 的双位置构造。[E02 合成报告](../../experiments/08_common_tail_attention_overlap/E02_synthetic_overlap/summary.md)

E03 复用固定公共预测的合成任务。在同一有效状态下，纯重叠开关的 SNR 比为 1.00。M1 在总体 SGD 中仍有较低的达标步数。有限批量下，效率比取决于双方是否使用各自最优的学习率与优化器。[E03 报告](../../experiments/08_common_tail_attention_overlap/E03_snr_lr_scan/summary.md)

E04 的自然语言组在预设预算内未通过公共门槛。正交对照中，秩 8 公共分数删除降低干扰题风险并提高辅助题风险。相同 AdamW 名义步长下，S、M-G、M-L 的三种子达标计数一致。自然语言分离效率尚无同质量对照。[E04 报告](../../experiments/08_common_tail_attention_overlap/E04_natural_retrieval/summary.md)

[E01 分块复核](../../explore/1214_evidence_gradient/log.md)显示，8B L28 在原高热度问答与同页复制参照下的联合重叠为 52.23% 和 17.65%。仅从目标侧去掉体裁后，分别为 17.80% 和 21.61%。前者反映热度分层下的问答梯度重合。两种参照都不能直接代表自然语料的全部公共更新。

## 8. Claim Boundary And Next Decision

本轮只裁定指定检查点上的读取和局部更新。根据留出干预结果，决定是否进入同起点的 QKV 分离训练对照。训练收益以同一公共质量门槛下，达到同一长尾质量所需的训练词元衡量。

AI 建议在估计公共训练的抵消效应前先固定预测需求和簇频率的分母。后续报告应保留分关系数据。高热度和低热度分别表示主体页面热度，不能据此单独决定哪些参数应当分离。

### 12 月 14 日　旧口径、V5 与持续达标

[日期日志](../../explore/1214_v5_bridge/log.md) · [E05 复测约定](../../experiments/08_common_tail_attention_overlap/E05_v5_bridge/protocol.md)。沿用 E01 样本，分开考察梯度重叠、后续保留和真实能力门槛。

[E06 后续公共更新回放](../../experiments/08_common_tail_attention_overlap/E06_public_replay/protocol.md)

[E06 真实问答混训条件](../../experiments/08_common_tail_attention_overlap/E06_public_replay/mixed-protocol.md)

[E08 有限批量算例复算](../../experiments/08_common_tail_attention_overlap/E08_v5_equations/protocol.md)

[E07 自然中文记录](../../experiments/08_common_tail_attention_overlap/E07_natural_bridge/protocol.md)

[E06 步长上限敏感性](../../experiments/08_common_tail_attention_overlap/E06_public_replay/mixed-extension.md)

[E09 原生中文双记录](../../experiments/08_common_tail_attention_overlap/E09_native_cards/protocol.md)

[E05 位置分差](../../experiments/08_common_tail_attention_overlap/E05_v5_bridge/local-protocol.md) · [E07 固定字段](../../experiments/08_common_tail_attention_overlap/E07_natural_bridge/fixed-sensitivity.md)

[E06 同步长与公共梯度置零](../../experiments/08_common_tail_attention_overlap/E06_public_replay/same-rate.md)

[E07 匹配长尾更新量](../../experiments/08_common_tail_attention_overlap/E07_natural_bridge/same-rate.md)

[E07 共享先小后大的对照](../../experiments/08_common_tail_attention_overlap/E07_natural_bridge/ramp.md)

[仅改变公共重叠的配对复算](../../experiments/08_common_tail_attention_overlap/E08_v5_equations/overlap-only.md)

#### 12 月 14 日结果与未决问题

[本轮日志](../../explore/1214_v5_bridge/log.md) · [组会演示和证据](../../../../../daily_research_reports/1214/meeting_report/v5/README.md) · [E05 补充约定](../../experiments/08_common_tail_attention_overlap/E05_v5_bridge/context-protocol.md) · [E08 后期替换](../../experiments/08_common_tail_attention_overlap/E08_v5_equations/replay-protocol.md) · [E09 延长](../../experiments/08_common_tail_attention_overlap/E09_native_cards/longer.md)

- [E05](../../experiments/08_common_tail_attention_overlap/E05_v5_bridge/summary.md) 复算了 65% 的统计对象。逐题重叠受公共参照显著影响，无法据此指定唯一公共坐标。
- [E06](../../experiments/08_common_tail_attention_overlap/E06_public_replay/summary.md) 在单层真实问答里分开考察了写入保留、其他簇迁移、首词元、整答以及少数公共题的退步。
- [E08](../../experiments/08_common_tail_attention_overlap/E08_v5_equations/summary.md) 说明只消除公共重叠与整套分组步长有不同的贡献。V5 严格门槛下，内容波动影响持续精度。
- [E07](../../experiments/08_common_tail_attention_overlap/E07_natural_bridge/summary.md) 的固定字段检索支持控制早期共享步长。[E09](../../experiments/08_common_tail_attention_overlap/E09_native_cards/summary.md) 复现了局部位移衰减。原生徽章题训练未跨过严格门槛。

**待决策**　给定同样的输入信息、训练位置数和可接受的公共损伤，共享调权能否在新事实上追平只分 V 或分离 QKV 的持续整答质量？当前证据不足以断言预训练应拆哪块，也没有整网加速估计。
