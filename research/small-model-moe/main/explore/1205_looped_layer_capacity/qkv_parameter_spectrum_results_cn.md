# Q/K/V 参数谱对高、中、低频 feature 预测的逐轮影响

**同一个谱段的作用会随它被用在哪一轮而改变。** 在 51k 的四轮模型中，减弱同一个 V 权重的中谱段，第一轮对低频 feature 的额外损害比高频大 0.00857 nats/token，第四轮则小 0.00397。三个新增轮上，Q/K 均主要依赖强谱段，V 中段对低频组有可见的原始作用。同词元与等幅对照后，新增轮 V 的中、弱谱段均未显示低频额外优势。

[跑前假设与判据](qkv_parameter_spectrum_protocol_cn.md) · [研究 Anchor](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [执行记录](log.md#2026-12-07-逐轮-qkv-参数谱干预)

## 图 1　哪些轮次和谱段更支撑低频上下文

每格是低频组减高频组的额外 NLL 惩罚。额外惩罚先减同幅随机对照，再扣除相同下一词元 ID 的平均惩罚。红色表示减弱该方向对低频 feature 预测伤害更大，蓝色表示高频组更敏感。黑点表示跨 135 个对照的 95% 同时区间排除零。

![三处分叉中低频相对高频的额外损害](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/qkv_parameter_frequency_contrast.png)

**V 中段的低频相对作用主要在第一轮出现，并随重读改变。** 在 41k 的 R=3 第一轮，低频相对额外惩罚为 +0.00874，区间 [0.00253, 0.01494]。51k 的固定 R=3 第一轮为 +0.00956，[0.00496, 0.01415]。同一步 R=4 第一轮为 +0.00857，[0.00422, 0.01291]，第四轮为 −0.00397，[−0.00534, −0.00260]。在这个检查点，V 的参数、奇异值和奇异向量完全一致，换的是被读取的状态与后面的计算路径。两项都可能造成轮次差异。

三个加轮臂的最后一轮，V 中段的同样读数依次是 −0.00280、−0.00267、−0.00397，三个同时区间皆低于零。45 个弱谱段对照的同时区间均覆盖零。低频 feature 可以依赖 V 中段，证据更集中于**第一轮的用法**。在本次 25% 剂量下，新增轮的弱谱段尚无可分辨的低频特异收益。

[图 1 矢量文件](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/qkv_parameter_frequency_contrast.pdf) · [135 个低频减高频对照与区间](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/low_vs_high.csv)

## 图 2　三处分叉中的绝对预测代价

每幅上排为减弱某一轮的单个谱段后原始 NLL 上升量，分别列高、中、低频 feature。下排为扣除等幅随机控制并按同一下一词元校正后的读数。相同颜色标尺贯穿三个阶段。

![30k 的固定一轮和加第二轮](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/stage_1_qkv_parameter_bands.png)

[41k 固定二轮对第三轮](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/stage_2_qkv_parameter_bands.pdf) · [51k 固定三轮对第四轮](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/stage_3_qkv_parameter_bands.pdf)

下表列三个**新增轮本身**的原始损害，每格按高／中／低顺序，单位 nats/token。三对固定臂及加轮臂的原有轮次、其余谱段和区间见原始表。

| 谱段 | 30k 第二轮 | 41k 第三轮 | 51k 第四轮 |
|---|---:|---:|---:|
| Q 强段 | 0.0394 / 0.0537 / 0.0662 | 0.0081 / 0.0117 / 0.0140 | 0.0042 / 0.0079 / 0.0127 |
| K 强段 | 0.0401 / 0.0546 / 0.0670 | 0.0082 / 0.0119 / 0.0140 | 0.0045 / 0.0081 / 0.0126 |
| V 强段 | 0.0266 / 0.0215 / 0.0125 | 0.0098 / 0.0067 / 0.0023 | 0.0062 / 0.0045 / 0.0021 |
| V 中段 | 0.0040 / 0.0080 / 0.0144 | 0.0034 / 0.0046 / 0.0069 | 0.0034 / 0.0039 / 0.0050 |

**Q 和 K 的强谱段在匹配上的作用很接近。** 六个检查点上，减弱 Q 强段对应的打分算子变化 $W_{Q,b}^{\top}W_K$、减弱 K 强段对应的变化 $W_Q^{\top}W_{K,b}$，两者的 Frobenius 余弦在 0.9863–0.9943。对应的预测惩罚也接近。三个新增轮里，Q/K 强段的低频组原始损害更大。在控制目标词元和扰动幅度后，低频减高频的 Q 惩罚差为 −0.02469、−0.00445、−0.00301，K 为 −0.02469、−0.00472、−0.00272。这说明强段支撑全部频率组的匹配，同词元额外惩罚在新增轮偏高频。

**既有轮次也会随训练分叉重新分工。** 30k 从固定 R=1 对到加轮模型的第一轮，强 Q/K 的低频相对惩罚分别减少 0.03010 和 0.02916。41k 的已存在第二轮，两臂的相同差值分别增加 0.01492 和 0.01605。这里是同一步、同一轮编号的差，估计包含加轮续训后前后状态和权重的共同变化。方向在两个阶段不同，单一「低频逐渐挪向某一谱段」概括不了两处变化。

[全部 405 个逐组结果](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/qkv_parameter_band_nll.csv) · [两臂同轮的 216 个配对差](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/matched_pass_added_vs_fixed.csv) · [QK 打分与 OV 写回算子](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/score_and_write_operators.csv)

## 怎样解释弱谱段

弱段的重构贡献天然小。按六个检查点计，弱段占 Q 或 K 参数平方奇异值总和的 0.42%–0.77%，占 V 的 1.28%–1.79%。V 弱段通过 $W_O$ 后仅占 $W_OW_V$ 的 0.087%–0.155% 的 Frobenius 能量。弱段在 405 条读数里的最大绝对原始 NLL 惩罚为 0.00232。每段都与各自的同幅随机扰动比较。这项探针回答模型在原生尺度上依赖哪些谱段。一个微小方向对未来训练的增益或更大剂量的反应需要相应读数。

## 样本与验证

使用 64 条打包留出序列中的 131,072 个对齐目标位置，前向保留完整文档内因果上下文。教师为冻结的 Qwen3-0.6B-Base L27 MLP 输入、30,000 维 Top-32 SAE。按原训练校准频率分最低 20%、中间 60%、最高 20%。在同一评估面板中获得足够支持的高、中、低频 feature 分别为 5,819、16,877、3,802，低频覆盖 30,876 个去重位置。组内对 feature 等权，组间允许位置重叠。同一个下一词元的平均惩罚从整个评估面板估计。原生逐位置 NLL 与已有回放的平均绝对差在六个检查点均小于 $2.4\times10^{-7}$。

每次只减弱某轮调用里的一个权重谱段的 25%，并用带符号坐标置换生成一个逐位置等范数随机扰动。六个原模型均冻结。135 个方向干预各有一个控制，同词元低频减高频的同时区间按打包序列估计。三个谱段各覆盖约三分之一的奇异方向。所有 NLL 结果限定在这套面板、已完成的续训轨迹和当前干预剂量。

[教师分组支持度](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/feature_group_support.csv) · [权重奇异值簿](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/weight_spectrum_bands.csv) · [运行回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/full_run.log) · [冻结前向代码](/data/250010109/Research_System/Projects/small-model-moe/code/1205_looped_layer_exp1/probe_qkv_parameter_spectrum.py) · [评分代码](/data/250010109/Research_System/Projects/small-model-moe/code/1205_looped_layer_exp1/score_qkv_parameter_spectrum.py)
