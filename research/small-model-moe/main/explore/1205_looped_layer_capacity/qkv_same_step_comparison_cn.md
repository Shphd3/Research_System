# Q、V、K 在同一步数的 Loop 对照

30k 的 R=1/R=2 配对中，Q/K 谱头重排最大，原有第一轮对低频 feature 的相对依赖也大幅改变。41k 和 51k 的两臂参数越来越相近，两臂共有的第二轮和第三轮仍测到预测依赖的变化。**加轮后的参数重排幅度在减小，谱的相似程度不足以代替逐轮预测干预。**

[研究问题](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [执行记录](log.md#2026-12-07-同步数同轮号的-qkv-复核) · [原冻结干预](qkv_parameter_spectrum_results_cn.md)

## 比较口径

| 同一步数的终点 | 两支训练臂 | 配对的轮号 |
|---|---|---|
| 30k | 固定 R=1 与加轮 R=2 | 第 1 轮 |
| 41k | 固定 R=2 与加轮 R=3 | 第 1、2 轮 |
| 51k | 固定 R=3 与加轮 R=4 | 第 1、2、3 轮 |

每幅干预图的一个点都比较同一步数、同一轮号、同一个矩阵的同等级谱段。先测某个谱段减弱 25% 的 NLL 惩罚，减去每位置同幅的随机扰动，再扣除同一下一词元 ID 的平均惩罚。用加轮臂减固定臂。正值表示在两支训练结束后，加轮臂的这一组更依赖该谱段，负值表示相对依赖下降。谱段是各终点矩阵自己按奇异值排序的 1–342、343–683、684–1,024 名。

评估使用同一批 64 条打包留出序列的 131,072 个目标位置。高、中、低频来自冻结 Qwen3 L27 SAE 在训练校准集上的激活频率，探针面板中有足够支持的 feature 分别为 5,819、16,877、3,802，组内对 feature 等权。已从训练臂获得的原生 NLL 配对和这里的扰动敏感度各自有对应读数。干预图的误差线为 162 个频率读数的 95% 同时区间，按打包序列计算。 [教师分组支持度](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/feature_group_support.csv) · [原样与干预 NLL](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/same_step_feature_effects.csv)

## Q 的变化

图 1 横轴是教师 feature 的高、中、低频，颜色标出两臂共有的轮号。30k 的第一轮 Q 强谱段对低频和中频的校正依赖下降 **0.03274** 和 **0.01631** nats/token。高频组为 −0.00265，区间跨零。41k 则主要在第二轮变化，低频组依赖增加 **0.01489**。51k 最晚一个共有轮次的低频强段增加 **0.00311**。三个阶段的作用既有正负变化，也有轮次转移。

![图 1　Q 的同步数同轮号预测依赖](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/q_same_step.png)

30k 的第一轮 Q 强段有一项口径区别会改变读图。低频组的原始 NLL 惩罚从固定臂 **0.31090** 升至加轮臂 **0.52744**。减去同目标的通常惩罚和等幅随机扰动后，低频额外依赖下降了 0.03274。第一轮 Q 对预测的总体影响增大，同时这个增长没有集中在教师标出的低频上下文。 [图 1 PDF](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/q_same_step.pdf)

## V 的变化

图 2 在 41k 的第二轮看到 V 强段的中频与低频依赖分别增加 **0.00595** 和 **0.01229**。这一轮在固定 R=2 与 R=3 中都存在。该谱段的低频减高频读数从 **−0.01615** 上升到 **−0.00285**，说明原先偏向高频的程度变小。51k 的第三轮 V 强段对低频的依赖仍增加 **0.00282**。弱段里只有 30k 第一轮的中频差有可辨的小效应，低频的弱段差都没有通过同时区间判据。

![图 2　V 的同步数同轮号预测依赖](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/v_same_step.png)

[图 2 PDF](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/v_same_step.pdf)

## K 的变化

图 3 和 Q 的主要结果相近。30k 第一轮的 K 强段低频依赖减少 **0.03200**，41k 第二轮增加 **0.01581**，51k 第三轮仍增加 **0.00291**。Q/K 在两个阶段的同向读数符合两者共同改变注意力匹配分数的结构。原冻结干预中，减弱 Q 或 K 强段对应打分算子的 Frobenius 余弦为 0.986–0.994，也支持在本架构中两种干预对打分具有近似作用。

![图 3　K 的同步数同轮号预测依赖](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/k_same_step.png)

[图 3 PDF](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/k_same_step.pdf) · [原 Q/K 打分算子比较](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/score_and_write_operators.csv)

## 跨分叉只比较共有的第一轮

图 4 从每个分叉提取第一轮的同一步数差，再用低频减高频。正值表示加轮后第一轮的相对依赖向低频移动。折线连接这条训练轨迹三个阶段**分别计算的配对差**。同一批留出序列让相邻配对差的变化也可以逐序列计算区间。

![图 4　第一轮低频相对高频的跨分叉变化](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/first_pass_across_forks.png)

Q 强段三个点为 **−0.03010、+0.00850、+0.00281**，K 为 **−0.02916、+0.00874、+0.00319**。30k 到 41k 的改变量分别为 **+0.03859**、**+0.03790**，同时区间分别为 **[0.01706, 0.06013]** 与 **[0.01592, 0.05988]**。41k 到 51k 的变化区间跨零。V 中段从 41k 的 **+0.00340** 收回到 51k 的 **−0.00099**，两阶段差 **−0.00439**，同时区间 **[−0.00807, −0.00071]**。所以三个分叉更像先大幅改变分工、后续局部调整，低频相对依赖随加轮单调提高的预期没有出现。

[图 4 PDF](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/first_pass_across_forks.pdf) · [27 个趋势点](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/first_pass_across_forks.csv) · [18 个相邻阶段差](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/first_pass_cross_fork_differences.csv)

## 参数谱头的重叠

图 5 比较同一步数下两臂的权重，分别取 SVD 的前 32 个输入和输出奇异方向。重叠是子空间主角余弦平方的平均，1 表示两个空间一致。输入方向在投影前的隐藏空间，输出方向在投影后的 Q、V 或 K 空间。一个冻结模型的各轮共享同一个矩阵，因此这张图的比较对象是不同训练臂。

![图 5　Q、V、K 参数谱头重叠](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/weight_head_overlap.png)

| 分叉终点 | Q 输入／输出 | V 输入／输出 | K 输入／输出 |
|---|---:|---:|---:|
| 30k | 0.092 / 0.214 | 0.133 / 0.151 | 0.332 / 0.398 |
| 41k | 0.790 / 0.824 | 0.678 / 0.691 | 0.866 / 0.893 |
| 51k | 0.922 / 0.931 | 0.875 / 0.879 | 0.930 / 0.936 |

**第一次加轮主要重排了谱头，后两次沿用更多相同的主方向。** 最前 32 维的变化比宽的强谱段明显。30k 的 Q 输入前 32 维重叠为 0.092，扩成强段全 342 维后为 0.599。41k 的 V 前 32 维输入重叠仍只有 0.678，342 维已有 0.932。51k 的三矩阵在 342 维的输入、输出重叠都超过 0.969。打分算子 $W_Q^{\mathsf T}W_K$ 在两臂之间的 Frobenius 余弦从 0.500 升至 0.936、0.987，写回算子 $W_OW_V$ 从 0.651 升至 0.959、0.988。几何趋近和同轮功能差同时可见。

[图 5 PDF](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/weight_head_overlap.pdf) · [不同头部秩的重叠](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/weight_head_overlap.csv) · [两臂打分和写回算子](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/composed_operator_alignment.csv)

## 参数有效秩

图 6 上排为两臂的有效秩，下排为同一步加轮臂减固定臂。先用平方奇异值归一化为能量份额 $p_i$，再算 $\exp(-\sum_i p_i\log p_i)$。值越低，权重能量越集中在少数方向。

![图 6　Q、V、K 参数谱的有效秩](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/weight_effective_rank.png)

| 终点 | Q 固定 → 加轮 | V 固定 → 加轮 | K 固定 → 加轮 |
|---|---:|---:|---:|
| 30k | 488.9 → 430.6 | 618.1 → 594.2 | 436.3 → 395.4 |
| 41k | 432.4 → 424.0 | 602.6 → 613.8 | 392.7 → 393.8 |
| 51k | 430.2 → 421.5 | 618.3 → 619.8 | 401.7 → 397.3 |

第一次分叉的三个矩阵都变集中。以后只有 **Q 连续小幅下降**，V 反而微升，K 的变化很小且方向有别。51k 的 V 有效秩只差 1.50，但第三轮强段的低频依赖仍增加 0.00282。对这条训练轨迹，应把「参数变得更集中」「主方向变了」「某一轮怎样利用参数」作为三个可分别测量的问题。 [图 6 PDF](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/weight_effective_rank.pdf) · [有效秩与强方向能量](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/weight_effective_rank.csv)

六个终点的原始权重核验了 SHA-256，并以 FP64 复算。原有冻结干预的逐词位损失用于配对和跨分叉区间。图中谱的相似性属于两支最终权重，预测依赖还经过该轮输入和后续残差计算。所有比较属于这条训练轨迹与既有教师标签面板。 [完整复算回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/geometry_receipts.json) · [制图与校验源码](/data/250010109/Research_System/Projects/small-model-moe/code/1205_looped_layer_exp1/plot_qkv_matched_steps.py)
