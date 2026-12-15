# 循环模型表征与长尾学习机制实验日志

[总 Anchor](../../problem_anchors/10_loop_mechanisms/anchor_cn.md) · [运行目录](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms)

## 预登记 2026-12-10T17:47:14+00:00

使用 V3 最新报告（原仓提交 b4afee2a1c06f825197bf43f1b03447432534a6f）、12 月 8 日会议转写、E01/E02 和 09 的实测记录。冻结基线为同构复建 K1 与完成训练的 R4。冻结权重保持原样。新增训练为合成机制检验。

### H01

[Anchor](../../problem_anchors/10_loop_mechanisms/H01_coarsening/anchor_cn.md) · [Protocol](../../experiments/10_loop_mechanisms/E01_coarsening/protocol.md)

若固定当前词与近邻，早到中轮的状态会变得更能读出远端主题。晚轮若执行细化，词面可读性在相同读出中回升。竞争解释是主题、词面和预测能力一起累积。

固定近邻的主题读出比置乱标签好且跨轮增加即支持积累。先粗后细还要求局部读出在同一口径下有末轮回升。温度峰与实际熵分开裁定。

### H02

[Anchor](../../problem_anchors/10_loop_mechanisms/H02_kv_factorial/anchor_cn.md) · [Protocol](../../experiments/10_loop_mechanisms/E02_kv_factorial/protocol.md)

若位置匹配与取回内容承担不同功能，固定 Q 只换 K 或只换 V 会对损失产生不同影响。另一解释是任意跨轮置换的离分布损伤。

原生前向通过数值复核后，分别报告 K/V 主效应和交互。K1 原词读取的证据要求关闭和错配均削弱预测。缓存节省和重训质量需另测。

### H03

[Anchor](../../problem_anchors/10_loop_mechanisms/H03_past_kv_alignment/anchor_cn.md) · [Protocol](../../experiments/10_loop_mechanisms/E03_past_kv_alignment/protocol.md)

若天然坐标对齐，早轮 Q 借用后轮且只限过去位置的 KV，在同样位置数下能改善证据排序和答案。竞争解释是跨轮坐标失配，或得益于标签和位置泄漏。

预测以答案对数优势和顺序稳健为准。交换损伤时，检查深 K 本身的可读性、同范数是否恢复及合成有监督对齐。

### H04

[Anchor](../../problem_anchors/10_loop_mechanisms/H04_slot_softmax/anchor_cn.md) · [Protocol](../../experiments/10_loop_mechanisms/E04_slot_softmax/protocol.md)

若相关槽的证据强度随查询变化，槽内归一化会抹去可用于外层比较的分数水平。另一解释是固定槽权或门控能从额外线索推回正确分配。

等式要求误差在浮点容差内。其余结果检验补回 logZ 或额外槽线索能否恢复，结论限于可访问信息。

### H05

[Anchor](../../problem_anchors/10_loop_mechanisms/H05_context_router/anchor_cn.md) · [Protocol](../../experiments/10_loop_mechanisms/E05_context_router/protocol.md)

只有在历史读出提供残差里缺乏的、与样本对应的信息时，单独给路由器才可能有稳定增益。替代解释是额外参数、固定位置或随机激活。

真历史须优于零和错配，且增益应集中于残差缺历史的条件。冻结相关性不裁定真实语言训练增益。

### H06

[Anchor](../../problem_anchors/10_loop_mechanisms/H06_common_score/anchor_cn.md) · [Protocol](../../experiments/10_loop_mechanisms/E06_common_score/protocol.md)

公共分量可能提高干扰项的相对分数，也可能提高正确项的分数。竞争解释是投影只因减小分数或任意改动而损坏预测。

检查正负 A 和去投影后的响应。只有答案后果和随机匹配对照共同指向干扰，才在相应域支持公共压制。

### H07

[Anchor](../../problem_anchors/10_loop_mechanisms/H07_update_overlap/anchor_cn.md) · [Protocol](../../experiments/10_loop_mechanisms/E07_update_overlap/protocol.md)

方向相交可以共享收益，也可能让后续公共更新冲销尾梯度。影响取决于梯度方向、相对频率和共享轴有效步长。

效率倍数须附阈值、删失口径和成立条件。真实 Loop 的相同质量倍数仍需实际训练。

### H08

[Anchor](../../problem_anchors/10_loop_mechanisms/H08_latent_mtp/anchor_cn.md) · [Protocol](../../experiments/10_loop_mechanisms/E08_latent_mtp/protocol.md)

状态携带前一词无法区分的未来信息时，连续反馈应比只反馈离散词好。真词条件可能降低条件损失，同时扩大自由滚动差距。

同一自由滚动条件的正确率和 CE 为主。单列真词条件的结果及只增加计算的比较。

### H09

[Anchor](../../problem_anchors/10_loop_mechanisms/H09_early_exit/anchor_cn.md) · [Protocol](../../experiments/10_loop_mechanisms/E09_early_exit/protocol.md)

状态相近有时只意味着相邻轮更新小。校准后的置信度或分布变化可能在等覆盖率下更可靠。

等覆盖率报告相对最终的正确率和 CE 及配对区间。阈值看不到测试真值。

### H10

[Anchor](../../problem_anchors/10_loop_mechanisms/H10_gradient_through/anchor_cn.md) · [Protocol](../../experiments/10_loop_mechanisms/E10_gradient_through/protocol.md)

早监督遗漏晚组需要的信息时，截断梯度会损伤最终任务。早监督完备时，差距可能缩小。

早监督不足时的选择性损伤支持该解释。当前裁定只适用于对应信用分配构造。

### H11

[Anchor](../../problem_anchors/10_loop_mechanisms/H11_norm_gate/anchor_cn.md) · [Protocol](../../experiments/10_loop_mechanisms/E11_norm_gate/protocol.md)

后归一化消除标量幅度差。相关通道由语境改变时还需要选择。池化幅度本身带有信息时，归一化可能删掉信号。

原门与均值匹配门的差给出额外证据。分别报告后归一化有益及丢失幅度信号的条件。


## 运行进度与补对照

17:47–17:57 UTC。R4、原始 tokenizer、DCLM 和 M2D2/PopQA 面板均通过严格资产检查。K1 初试在本地 Torch 2.3 载入阶段触发旧 ONNX protobuf 类型错误。以 Python protobuf 实现恢复，使用已通过训练旁路一致性检查的参考专家计算。K1 第 2,000 步与 R4 正式端点的原生无干预选点 logits 完全相等。两个冻结自然文本重放和七类合成检验已输出。

- H01 增加按词位归一化的熵。跨槽支撑大小增加时，先把槽概率加在同一位置上再计算。这能区分学到的查询缩放与实际位置聚集。
- H03/H06 使用两个顺序均存在的事实。K1 的紧凑词表使很多命名实体答案映成 UNK，原文两候选检验保留 124 个提示。补做同一证据和问题的段落 A/B 选择，答案标签为模型认识的普通词元。标签随段落顺序翻转。
- H04 数学等价另比较同精度的显式 BF16 原核与 FP32 参考式。原分槽结果使用原核的乘法顺序和数值类型。这样可以排除小幅偏差来自不同乘法和中间量舍入。
- H07 在实际 R4 的共享 Q/K/V 做梯度 Gram、正交投影和等位移单步诊断。公共/尾支持与持出页按已登记划分区隔，比较方向的同时核对平均与逐题。
- H08 两个固定已知词的短窗最低频下一目标太少。追加更大的独立 DCLM 面板，以训练语料频率预定义较低两个桶，比较固定当前及下一词条件下的二步预测，明确报告阳性和阴性数。输出判别 AUC 和交叉熵，避免表面准确率被多数类抬高。
- H09 除独立阈值外，增加同一无标签测试批预算下严格等覆盖率。选取规则只排序相似度、置信度等预测时可见的量，所选词位数一致。
- H10 追加边界梯度的直接核查，并测两个隐状态数值是否可联合恢复第二位。原第一维和第二维各自线性可读性不足以说明第二位已丢失。

[严格资产记录](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/registered_assets.json) · [K1 第 2,000 步资产](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/k1_step2000_assets.check.json) · [首轮合成配置](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/synthetic/config.json)

### H12

2026-12-10T17:59:44+00:00。在首次投影交换前登记。V3 比较分段 Q/O 对 S8 的准确率，并将第 6 轮之后的读取设为单独角色。追加冻结交换，检验幅度解释和 Q/O 互补。

[Anchor](../../problem_anchors/10_loop_mechanisms/H12_read_qo/anchor_cn.md) · [Protocol](../../experiments/10_loop_mechanisms/E12_read_qo/protocol.md)

### H03 的任务灵敏度复核

PopQA 真答案与段落字母的原生二选一在 K1 接近随机。冻结替换若在此口径呈零效应，有可能是模型本身不会执行问答。追加一份重复模板的匹配检索面板。每条用认识的人名和常见单词标记事实，配对交换两条事实的顺序。保留同样的身份、候选和答案格式，控制短间距与插入无关句的长间距。只在后缀处重放 SDPA，在前缀保留原生注意力输出。这样缩小先前整段显式重放导致的浮点偏差。面板只用于区分跨轮借读和任务能力的解释。

H12 补充登记。V3 第 8 页的 0.651 / 0.223 是 S8 终点准确率。我们进一步交叉早晚规则是否相同和晚段动作覆盖，用合成转移验证是否存在覆盖充分时的反例。冻结投影交换的含义保持在已训练自然语言模型内。

H08 第二次复核已登记。在大面板中独立线性探针缺少相对词对基线的可靠增益。增加已训练的 K1 两步输出头。把它对低频词桶的原生概率与同一词对基线配对，比较原始分数、词对内置乱和基线。未来真词仅用于事后分组与标签。

H02 补登记纯 Value 供体对照。上一版错配的是另一序列池化完的原词读出。为了让 Q 和 K 位置匹配都保留，另在 K1 第 9 轮的原词注意力之前，仅把 V(0) 张量换为独立供体的同位置值。本轮保留池化后错配与直接换 V 两种读数。

H05 自然语言补测。相邻 09 项目的 A1 真历史第 1,000 步检查点已经写入。使用固定后缀的 64 对独立 DCLM 前缀，在第 6–9 轮的锚词只改变路由输入里的历史分量，保持送入专家的残差，并比较换用另一前缀、置零，以及直接换一组等数量、互不重叠的专家。该补测裁定所训练的支路是否改变路由和预测。A0/A1/A2 达到同预算仍是训练增益的比较。

## 执行完成

本机 H100 MIG 3g.40GB 上冻结重放了 R4 51,000 步及 K1 A0 2,000、3,000 步。K1 A1 第 1,000 步用于路由补测。合成优化在 CPU 完成。运行代码和全部训练侧快照的散列由各回执或 manifest 记录。K1 最终检查点来自已完成的单 H100 复建任务 pt-doy1sc11。实际训练量为 checkpoint 中的 98,112,000 有效下一词目标为准。

| 问题 | 决定性结果 | 原始证据 |
| --- | --- | --- |
| H01 | 末轮主题读出提高，前一词读出未回升。 | [K1 主题](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_k1_review/H01_topic.json) · [R4 主题](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_r4_review/H01_topic.json) |
| H02 | R4 上一轮 K 整体小，换 V 尾桶增损。K1 只错配原词 V 也增损 0.572 nat。 | [K1 纯 V](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/value_donor/H02_value_donor.json) |
| H03 | R4 长间距模板由直接借深 K 的 −0.076 到经映射 +0.065 nat；K1 在三个问答读出中缺合格基线。 | [R4 补测](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/evidence_r4_copy/metrics.json) · [合成旋转](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/synthetic_review/H03.json) |
| H04 | logsumexp 分解复现全局，等槽权增损，原偏置补回大部分。 | [数值](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_k1_review/natural_receipt.json) |
| H05 | 残差缺历史时合成路由明显获益。真实 A1 第 9 轮置零路由历史，锚词 +0.0179 nat。 | [A1 干预](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/a1_route/d3_router_intervention.csv) |
| H06 | 真实尾事实的干预区间跨零，重复模板显示公共方向也能帮助定位。 | [R4 真事实](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/evidence_r4/metrics.json) |
| H07 | R4 原尾更新使公共和尾留出题一起改善。合成同初始尾预测时，反复公共更新可拖慢尾达标。 | [实际 R4](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/gradients/H07_frozen_r4.json) · [确定性更新](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/synthetic_review/H07.json) |
| H08 | 同词对下，原两步头提高低频预测的判别与 CE；合成真词反馈优势有自由滚动边界。 | [真实两步头](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/future_probe_final/H08_fixed_pair.json) |
| H09 | K1 严格等覆盖率早停仍错过 92 个原可纠正词，R4 同向。 | [K1](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_k1_review/H09_early_exit.json) · [R4](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_r4_review/H09_early_exit.json) |
| H10 | 局部仅监督一位，截断使晚目标由 99.67% 降至 50.25%；完整监督时两者近 100%。 | [自动微分及六种子](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/synthetic_review/H10.json) |
| H11 | K1 原门优于均值门。后归一化控制强度，也能清掉真实幅度信号。 | [归一化与门](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/synthetic_review/H11.json) |
| H12 | K1 等范数早 O 仍损伤晚轮。共享或拆分转移的效果取决于早晚规则和样本覆盖。 | [K1 冻结交换](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/frozen_k1_review/H02_H04_H11.json) · [48 条合成轨迹](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/transitions/H12_transition.json) |

最终检查补录。等覆盖率数组曾因使用非连续 NumPy 视图而没有写回。修正使用 flat 索引后重跑，并断言每个条件的实际退出数。先前登记的主题置乱由单次扩至 8 次。二维更新的起点若已共同达标，首达时间记为 0，图 2 的等初始预测条件不受该口径变化影响。K1 参考专家 BF16 重复原生前向的最大 logits 差为 0.0625。探针路径相对原生下一词 CE 的平均绝对差为 0.00096 nat。原槽核同精度对照逐值相等。A1 路由补测使用 FP32，未干预的专家输入最大相对变化为 3.6e-7。

[综合研究报告](../../problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md) · [全流程资产目录](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/k1_assets.catalog.json) · [逐组执行配置和输出](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms)

## 2026-12-12 · H05 口径复核

- 问题：原有冻结干预能否直接回答长尾词预测问题？本次只核对已有记录与样本分母，没有重新运行模型。
- 线索：[H05](../../problem_anchors/10_loop_mechanisms/H05_context_router/anchor_cn.md#跨实验复核)引用的[真实训练](../../experiments/09_history_readout_routing/E01_ffn_router_context/summary.md)和冻结干预使用了不同的词位集合。
- 运行：核对已登记的 `history_routing_gemma16k_dclm_reconstruction_1211`，[独立目录](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/prepared_data.catalog.json)的严格访问检查通过。`val.npy` 和 `tok_bucket.npy` 的 SHA-256 与该目录一致。按[配对代码](../../../../../Projects/small-model-moe/code/1211_history_readout_routing/diagnose_panels.py)取[种子 0](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/diagnostics/panels.json)和[种子 1](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/diagnostics_seed1/panels.json)的 `pair_design`，二者相同。原样本行为 `row_ids[::2]`，目标位置为 `anchor_position + 1`。
- 结果：对 `tok_bucket[val[row_ids[::2], 511]]` 计数，从高频到低频依次为 17、6、7、1、1。最低频目标只有第 16 对（从 0 编号，验证行 62）。[种子 0 逐对记录](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/diagnostics/A1/d3_router_by_pair.csv)和[种子 1 逐对记录](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/diagnostics_seed1/A1/d3_router_by_pair.csv)可核查相同样本。整份留出集按 `tok_bucket[val[:, 1:]]` 统计有 10,369 个最低频目标。
- 认识更新：两个种子重复使用同一批干预样本。32 对均值只能回答这个混合面板上的局部敏感性，无法估计最稀有桶的平均干预效应。此项为事后分母核查。
