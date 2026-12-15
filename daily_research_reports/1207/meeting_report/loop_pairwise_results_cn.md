# 共享参数循环的边际收益、长尾上下文与注意力谱

三组相邻轮数对照已完成。分叉后同样训练 10,000 步，第二、第三、第四轮的全量预测收益依次为 **0.2732、0.0330、0.0144 nats/token**。第二轮大幅改善低频目标词元。把目标词元对齐后，三处分叉的教师低频 feature 命中上下文均未获得优先改善。第四轮保留小幅全量收益，低频目标在后段多次换向。

| 配对 | 共同检查点 → 配对终点 | 后续配对评估点 | 固定臂 → 加轮臂全量 NLL |
| --- | --- | ---: | ---: |
| R=1 与 R=2 | 17,000 → 30,000 | 13 | 4.3538 → 4.0383 |
| R=2 与 R=3 | 30,000 → 41,000 | 11 | 3.9766 → 3.9398 |
| R=3 与 R=4 | 41,000 → 51,000 | 10 | 3.8631 → 3.8487 |

固定 R=2 按匹配调度从 30k 重新训练。固定 R=3 和 R=4 在 Spot 抢占后接上各自的完整状态，最终都到达 51k。最后完成的固定三轮作业 `pt-bkir7b4g` 于 12 月 7 日 06:25（北京时间）结束。三项补训均核对了实际四张 RTX 5090、分叉游标、终点评估及最终检查点。 [训练验收](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/pairwise_acceptance.json) · [集群终态](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/final_platform_status.jsonl) · [执行日志](/data/250010109/Research_System/research/small-model-moe/main/explore/1205_looped_layer_capacity/log.md#2026-12-07-三组相邻循环比较补训)

## 1. 结果图

### 图 1　完整训练轨迹与三次分叉

上半图接起主跑的四个阶段，下半图放大三个共同检查点之后的两条训练轨迹。每次刚增加一轮，零新增训练时的 held-out loss 都会上跳。继续训练后，第二轮建立了明显的优势，第三、第四轮的配对曲线逐渐靠近。

![全段 loss 和分叉](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/01_full_loop_loss.png)

[矢量图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/01_full_loop_loss.pdf)

### 图 2　增加一轮在同训练量下带来多少收益

正值表示加轮臂的预测损失更低。第三轮的收益小于第二轮，在末五个配对点的全量优势仍为 0.0266–0.0368。第四轮末五点的全量优势中位数为 0.0139，差值斜率为 +0.0032 nats/token/十亿训练目标。低频目标在同一窗口的差距为 −0.0253 到 +0.0620，终点为 −0.0050，对应留出序列聚类区间约 [−0.0104, +0.0007]。

| 配对终点 | 全量收益 | 低频目标词元收益 | 教师低频 feature 命中位置收益 |
| --- | ---: | ---: | ---: |
| R=1 → R=2 | +0.3155 | +0.7828 | +0.4295 |
| R=2 → R=3 | +0.0368 | +0.0878 | +0.0379 |
| R=3 → R=4 | +0.0144 | −0.0050 | +0.0111 |

50k→51k 时，固定 R=3 与 R=4 的全量 loss 分别下降 0.0739 和 0.0718。950/1,024 条留出序列在两臂都改善，逐序列改善相关系数为 0.994。第四轮在 50k 的优势为 0.0165，到 51k 收窄为 0.0144。这一段的明显下降主要体现在两臂共同的续训轨迹上。

![三处分叉的配对 loss 差](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/02_paired_loss_gaps.png)

[矢量图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/02_paired_loss_gaps.pdf) · [低频词元和低频上下文绝对曲线](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/07_rare_context_trajectories.pdf) · [同预算比较](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/paired_equal_budget_nll.csv) · [末段斜率](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/paired_late_slopes.csv) · [最后一千步逐序列复核](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/r3_r4_final_1000_update_comparison.json)

### 图 3　高低频 feature 的平均预测改善

上排在每个 feature 激活的位置取平均 NLL，然后对组内的 feature 等权平均。第二轮的低频组原始收益较大。控制目标词元后，低频组相对高频组的收益差向负方向变化。独立抽取下一词元 ID 分布完全一致的低频命中与未命中位置，三组的命中优势差依次为 −0.0143、−0.0034、−0.0036 nats/token。三次的 95% 留出区间均低于零。

| 配对 | 低频 feature NLL，固定 → 加轮 | 高频 feature NLL，固定 → 加轮 | 控制目标 ID 后的低频－高频收益 |
| --- | ---: | ---: | ---: |
| R=1 → R=2 | 4.0917 → 3.7662 | 4.6320 → 4.3566 | −0.1717 |
| R=2 → R=3 | 3.6555 → 3.6323 | 4.3050 → 4.2673 | −0.0070 |
| R=3 → R=4 | 3.5138 → 3.5034 | 4.1937 → 4.1791 | −0.0050 |

![教师 feature 分组和同词元条件](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/03_teacher_feature_loss.png)

[矢量图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/03_teacher_feature_loss.pdf) · [分组结果与区间](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/teacher_feature_pairwise_summary.json)

### 图 4　模型擅长的上下文和新增一轮帮到的上下文

每个点代表一个 feature。向左表示新增轮数模型在这种上下文上比预测同一目标词元的通常水平更好。向上表示加一轮带来的改善超过该目标词元的平均改善。两类 feature 的相对难度排序在三个加轮模型间高度一致，相关系数在 0.97 以上。新增收益的排序关联弱得多。低频 feature 在第三、第四轮的半样本收益排名相关分别只有 0.17、0.18，单个 feature 的微小增益需要结合支持量判断。

以第四轮为例，低频 feature #15125 的 NLL 已在 0.33 左右，有 152 个激活位置。#27598 有 210 个位置，第四轮把它的 NLL 从 5.88 降到 5.81，控制目标词元后仍比该模型的通常水平高 1.66。高频 feature #19483 有 3,098 个位置，三次加轮在控制词元后都获得正收益，第四轮的原始 NLL 从 2.79 降到 2.56。逐 feature 表保留每个 ID 在三处分叉的绝对 NLL、相对难度、配对收益和分半结果。

低频 feature #10147 是从结果中选出的具体例子。它激活的 471 个位置中，415 个目标都是换行。50k→51k 时，命中这些上下文的换行 NLL 在固定 R=3 中从 0.62 升到 5.20，在 R=4 中从 0.61 升到 5.49。同一目标 ID 的另外 32,340 个未命中位置反而改善。这是在整体 loss 同时下降时，两条训练臂都出现的一处具体能力退化。

![逐 feature 相对难度和加轮收益](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/09_feature_profiles.png)

[矢量图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/09_feature_profiles.pdf) · [同一 feature 横跨三阶段的完整表](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/feature_across_forks.csv) · [分半与排名统计](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/feature_profiles_summary.json) · [实际前缀和目标示例](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/feature_examples_r3_vs_r4.json) · [换行案例复核](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/r3_r4_final_1000_update_comparison.json)

### 图 5　同一个循环块逐轮产生的 Q、K、V

左列跟踪第一主方向的方差份额，中列画完整谱，右列量前 32 个主方向的重合。51k 的 R=4 检查点，最后一轮 K 的第一方向占 31.65%，Q 占 10.36%，V 占 2.29%，有效秩分别为 57.9、149.2、352.0。第一轮和第四轮的 Q 重合只有 0.050，第三轮和第四轮的 Q 重合为 0.797，和同期 K 的 0.802 接近。第三轮和第四轮的 V 重合为 0.715。越靠后的两轮往往用到相近的主方向，K 的方差更集中，V 则分布在更多方向上。

50k→51k 的明显 loss 下降同时伴随较稳定的谱结构。第四轮 Q、K、V 的前 32 方向在两检查点间分别重合 0.918、0.921、0.867；K 的首方向份额从 32.62% 变为 31.65%。现有千步采样可以定位这段变化，组内 YOCO 所讨论的更细时间尺度仍需相应密度的观测。

![逐轮 Q K V 的轨迹、频谱和重合](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/04_qkv_geometry.png)

[矢量图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/04_qkv_geometry.pdf) · [每轮谱统计](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/main_qkv_spectral_trajectory.csv) · [Q 对各轮 K 的输出方向重合](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/query_key_activation_overlap.csv)

### 图 6　增加一轮也会改变原有轮次

同色实线和虚线比较两臂中同一轮的累积方差。第二处分叉里，第二轮 K 的首方向份额由 16.11% 升到 20.11%，有效秩由 115.5 降到 102.6。第二轮 V 的有效秩由 318.9 升到 324.7。第三处分叉里，第三轮 V 的有效秩几乎相同，约 361.8 和 361.7，前 32 方向重合为 0.803。谱形可以保留，具体使用的方向仍会转动。

![两训练臂在同一轮的 Q K V 谱](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/05_paired_activation_spectra.png)

[矢量图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/05_paired_activation_spectra.pdf) · [每阶段每轮的配对几何](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/pairwise_geometry_summary.json) · [同轮训练轨迹](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/activation_paired_trajectory.csv)

### 图 7　增加循环对参数谱和共同方向的影响

上排展示最后一组的注意力权重谱，下排逐组比较各自终点的有效秩和输入、输出方向。沿着训练轨迹，**同样分叉后训练 10,000 步**时，第一、第二、第三组两臂的 `W_Q` 前 32 输入方向重合依次为 **0.106、0.797、0.922**，有效秩改变为 −67.0、−9.1、−8.7。第二轮伴随最明显的参数重排。到了第四轮，主要方向绝大部分已经和固定三轮相同。第一组终点还显示，`W_Q` 与 `W_K` 的共同输入方向由 0.254 降到 0.049，输出方向重合由 0.549 升到 0.624。查询和键可以从更不同的输入方向提取信息，同时投影到更多共有方向。

![共享块的参数谱和共同方向](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/06_parameter_spectra.png)

[矢量图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/06_parameter_spectra.pdf) · [有效秩与输入、输出方向数据](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/parameter_anisotropy_pairs.csv) · [参数重合随训练的过程](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/08_parameter_trajectory.pdf)

## 2. 这些结论如何从数据得出

**配对训练。** 模型有 119,709,696 个参数，一个 Transformer 块、一个注意力头、隐藏宽度 1,024、上下文 4,096。R 是同一个块执行的次数。各处分叉共享模型、AdamW、数据游标及后续学习率序列，每次更新 262,144 个有效目标。第一组的历史 R=2 主跑用两卡，固定臂用四卡。第二组主跑开头 80 步用两卡，之后与固定臂同为四卡。各自的全局批量与目标顺序一致。第三组全程按四卡配对。斜率使用最后五个共同评估点的两两斜率中位数，差值的斜率直接在两臂 NLL 之差上计算。全量评估覆盖 1,024 条固定留出序列、4,194,304 个目标，词频低组为 80,176 个。 [实验协议](/data/250010109/Research_System/research/small-model-moe/main/explore/1205_looped_layer_capacity/protocol_cn.md) · [训练脚本](/data/250010109/Research_System/Projects/small-model-moe/code/1205_looped_layer_exp1/experiment1.py) · [配对验收](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/pairwise_acceptance.json)

**教师 feature。** 冻结 Qwen3-0.6B-Base 第 27 层（从零起算）MLP 输入的 30,000 维 SAE，提取正值 Top-32。用独立的前 256 条训练序列，以激活次数排序选最高和最低各 20% 的合格 feature，共各 5,837 个。按相同字节前缀对齐得到 3,844,368 个留出位置，组内给每个 feature 等权。留出支持条件为至少 32 个激活位置和 8 条打包序列，最终支持低频 5,836、高频 5,837 个特征。至少一个高频 feature 命中几乎没有分组能力，实测其并集覆盖全部可对齐位置。每个模型先求同一目标 ID 的平均 NLL，再从各位置 NLL 扣掉该均值，按 feature 求平均。两臂相减得到控制词元的新增收益。另做各 803,594 个位置的精确同词元匹配。区间按打包序列聚类，分半检验在两半各自估计词元均值。 [标注回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/teacher_frequency_annotation_receipt.json) · [逐 feature 计算](/data/250010109/Research_System/Projects/small-model-moe/code/1205_looped_layer_exp1/score_pairwise_features.py)

**激活谱与参数谱。** 在同一批前 32 条留出序列的 131,072 个位置，分别计算每轮 Q、K、V 的中心化协方差。参数使用平方奇异值。把方差或能量归一化为份额后用谱熵的指数算有效秩。前 32 维重合用方向两两平方内积之和除以 32，在 1,024 维下独立随机子空间的期望为 0.03125。共享分叉权重时原有轮次和参数谱都一致，然后比较各臂独立续训的变化。LiShang 原实验每千步和刚加轮时记录 K、V、最终状态及共享块矩阵的谱与输入方向。本次加测 Q 和参数输出方向，并按分叉配对比较。历史 Q 在可重放检查点离线补齐，K、V 保留千步轨迹。 [谱分析入口](/data/250010109/Research_System/Projects/small-model-moe/code/1205_looped_layer_exp1/pairwise_geometry.py) · [LiShang 原实验报告](/data/250010109/Research_System/Projects/small_model/users/LiShang/experiment-1-single-token-looped-layer.md#the-latent-space-svd-of-the-kv-cache)

## 3. 认识更新

1. **衡量 Loop 的上限，要看额外一轮的差值曲线。** R=4 的单臂 loss 在最后 1,000 步大降，固定 R=3 在相同数据上也下降近同样幅度。第四轮在这条轨迹上保留小幅整体收益，长尾目标收益在零附近波动。两臂用相同四卡，日志的中位吞吐约为每秒 22.8 万和 17.9 万目标，同训练量下四轮用时约多 27%。容量取舍应看多出的预测收益能否覆盖额外计算，尤其是同目标词元下的低频上下文。 [配对斜率](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/paired_late_slopes.csv) · [吞吐与最后一千步](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/r3_r4_final_1000_update_comparison.json)
2. **少见的目标词元和少见的上下文是两种长尾。** 第二轮让少见目标显著变容易。就教师 feature 而言，目标词元对齐后，低频命中处的额外改善略少。换行案例进一步说明，常见目标词元也可以有脆弱的低频用法。整体 loss 和 feature 频率分组需要和逐 feature 的条件预测一起看。 [低频、高频逐特征对照](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/feature_across_forks.csv)
3. **同一套权重能产生不同的 K、V，参数重排也有边际递减。** 我们和 LiShang 的版本在每轮用更新后的状态重算 Q、K、V；存入当轮缓存的是 K 和 V，Q 是当轮查询。YOCO 的多层读者读取同一组全局 K/V。我们的末两轮主方向接近，第一轮和后轮仍有较大差异。之前在冻结 R=4 模型中，用第三轮替换第四轮 K 的全量 NLL 代价为 0.00285，替换 V 为 0.01375。这与当前的谱和重合观察一起，说明评估缓存复用时应把 K 和 V 各自的读取后果量出来。 [LiShang 代码](/data/250010109/Research_System/Projects/small_model/users/LiShang/looped_layer/experiment1.py:119) · [YOCO §2.2](https://arxiv.org/html/2405.05254v2#S2.SS2) · [冻结 K/V 替换对照](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/kv_loop_review_20261206/02_frozen_cache_reuse.pdf)
