# 共享参数 Loop 的训练收益与教师特征频率

沿同一条逐轮加深的训练轨迹，增加一轮的全量预测收益在三个阶段逐次缩小。教师 SAE 标注的所有频率档都获得了原始 NLL 改善。扣除同一目标词元的平均改善后，最低频档在三个阶段的收益都低于最高频档。 [研究问题](/data/250010109/Research_System/research/small-model-moe/main/problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [执行记录](/data/250010109/Research_System/research/small-model-moe/main/explore/1205_looped_layer_capacity/log.md#2026-12-07-汇报与论文图复绘)

## 图 1　固定轮数与增加一轮的配对训练

上排串联主训练轨迹。下排分别从 17k、30k 和 41k 的共同检查点展开，把固定轮数和增加一轮画在同一面板。沿每个下方面板的竖虚线读取分叉后 10,000 步的比较。

![共同分叉上的全量留出 NLL](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_paper_figures_20261207/fig1_loop_loss.png)

| 配对 | 共同起点到配对终点 | 终点全量 NLL，固定 → 加轮 | 分叉后 10k 步的全量收益 |
| --- | --- | ---: | ---: |
| R=1 与 R=2 | 17k → 30k | 4.3538 → 4.0383 | +0.2732 |
| R=2 与 R=3 | 30k → 41k | 3.9766 → 3.9398 | +0.0330 |
| R=3 与 R=4 | 41k → 51k | 3.8631 → 3.8487 | +0.0144 |

全量 NLL 以 nats/token 计，覆盖同一批 1,024 条留出序列的 4,194,304 个目标。每个配对从相同的模型、优化器和数据游标续训，采用匹配的学习率序列。每步 262,144 个有效训练目标，10k 步共 2.62144B 个目标。轮数越多，每个目标的计算量越大。 [矢量 PDF](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_paper_figures_20261207/fig1_loop_loss.pdf) · [300 DPI PNG](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_paper_figures_20261207/fig1_loop_loss.png) · [绘图数据](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_paper_figures_20261207/fig1_loss_points.csv) · [配对验收](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/pairwise_acceptance.json)

**Figure 1. Held-out loss under fixed and increased loop counts.** The loop count R is the number of applications of the same Transformer block. (a) The main training trajectory and its three fixed-loop branches. Open diamonds mark evaluations immediately after adding a loop, before any additional updates. (b–d) Matched continuations from the shared checkpoints at 17k, 30k, and 41k updates. Filled diamonds mark the shared checkpoint evaluated at its original loop count. In the lower panels, the added-loop curves start at the first post-fork evaluation. Vertical dotted guides mark 10k updates after the fork. Vertical scales vary across panels.

## 图 2　按教师 SAE 激活频率分档的加轮收益

从左到右为教师特征激活频率由低到高。上排是固定轮数的 NLL 减去增加一轮的 NLL，高于零表示加轮改善了预测。下排先从每个位置的改善扣除同一下一词元 ID 在留出集上的平均改善，再按特征汇总。低于零表示这些上下文得到的改善小于同一词元的平均改善。

![16 个教师 SAE 特征频率档的原始与同词元中心化收益](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_paper_figures_20261207/fig2_feature_frequency.png)

| 配对终点 | 最低档原始收益 | 最高档原始收益 | 同词元中心化收益，最低档减最高档［95% CI］ |
| --- | ---: | ---: | ---: |
| 30k，R=1 与 R=2 | +0.3204 | +0.2946 | −0.2004 ［−0.2110, −0.1897］ |
| 41k，R=2 与 R=3 | +0.0223 | +0.0384 | −0.0080 ［−0.0100, −0.0061］ |
| 51k，R=3 与 R=4 | +0.0100 | +0.0149 | −0.0055 ［−0.0068, −0.0043］ |

冻结教师为 Qwen3-0.6B-Base。以其第 27 层（从零起算）MLP 输入的 30,000 维 Top-32 SAE 标注上下文，用独立的 256 条训练校准序列固定激活频率分档。留出评估包含 1,024 条序列的 3,844,368 个字节边界对齐位置和 29,184 个有足够留出支持的特征。先取单个特征激活位置的均值，再在档内对特征等权平均。图内 95% 区间按留出序列聚类，在每一排的 48 个估计上做 Bonferroni 校正。表中区间对应各阶段的最低档减最高档差值。 [矢量 PDF](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_paper_figures_20261207/fig2_feature_frequency.pdf) · [300 DPI PNG](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_paper_figures_20261207/fig2_feature_frequency.png) · [绘图数据](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_paper_figures_20261207/fig2_frequency_bins.csv) · [完整分档口径](/data/250010109/Research_System/research/small-model-moe/main/explore/1205_looped_layer_capacity/teacher_feature_16_bands_cn.md)

**Figure 2. Effects of an additional loop by teacher-feature activation frequency.** Columns show matched comparisons at 30k, 41k, and 51k updates. The top row reports the held-out NLL reduction (fixed loop count minus one additional loop). For the bottom row, we subtract the mean reduction for the same next-token ID, estimated over all aligned held-out positions. Both rows average over a feature's activation sites before averaging features equally within each bin. Bins are ordered by increasing activation frequency estimated on an independent training calibration set. Error bars are sequence-clustered 95% simultaneous confidence intervals over the 48 estimates in each row. Vertical scales vary across panels.

## 论文结果段

### 中文

在共享参数的 Transformer 中，我们在三个训练节点分别从同一检查点续训，一支保持执行轮数，另一支将同一块多执行一轮。各自再训练 10,000 步后，增加第 2、3、4 轮分别将全量留出 NLL 降低 0.2732、0.0330 和 0.0144 nats/token。以相同的续训词元预算衡量，新增一轮的预测收益沿这条训练轨迹逐次缩小。

对冻结教师 SAE 的全部 16 个激活频率档，三个配对终点上的原始 NLL 均有改善。第一次分叉中，最低频档的原始收益比最高频档高 0.0258 nats/token。扣除同一目标词元的平均收益后，最低档减最高档的差在三次分叉中分别为 −0.2004、−0.0080 和 −0.0055 nats/token，各自的 95% 区间均低于零。增加循环改善了低频特征上下文的预测，但同一目标词元在这些上下文中的相对收益持续低于最高频档。

### English

We branched training at three checkpoints of a weight-shared Transformer and continued each pair with either the original loop count or one additional application of the same block. After 10,000 matched updates, adding the second, third, and fourth loops reduced held-out next-token NLL by 0.2732, 0.0330, and 0.0144 nats per token, respectively. The marginal gain from adding a loop declined along this training trajectory at a matched continuation token budget.

At the three paired endpoints, adding a loop reduced raw NLL in all 16 activation-frequency bins defined by the frozen teacher SAE. At the first fork, the raw gain in the lowest-frequency bin exceeded that in the highest-frequency bin by 0.0258 nats per token. After centering each position's gain by the mean for the same target token, the lowest-minus-highest bin differences were −0.2004, −0.0080, and −0.0055 nats per token. All three 95% confidence intervals lay below zero. Thus, an extra loop improved predictions in rare-feature contexts, with smaller gains relative to the same-target baseline than in the highest-frequency bin.

[数值回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_paper_figures_20261207/figure_statistics.json) · [绘图入口](/data/250010109/Research_System/Projects/small-model-moe/code/1205_looped_layer_exp1/plot_loop_paper_results.py) · [原始 16 档结果](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/teacher_feature_16_bands_20261207/frequency_band_summary.json)
