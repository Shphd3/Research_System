# 逐层 MoE 的首见学习与条件门控

[独立离线报告](index.html) · [原始实验记录](../../../research/small-model-moe/main/explore/1217_unet_moe/real_end_to_end.md) · [问题 12.15](../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_15_qk_interference_anchor.md)

## 首个独立文本块 E21

[混训降损图](learning.svg) · [高清预览](learning.png) · [同一词的两次监督](credit.svg) · [例图高清预览](credit.png) · [首批重放](e212i_weather.json)

a 表示加快输入，t 表示加强首见，i 表示两项合用。数字 2–5 表示四个起点，起点 2 即 2842。矩阵列和试验标签如下。

|列|后缀|学习率|输入表位移|首见额外项|
|---|---|---:|---:|---:|
|1|s|0.00004|1|0|
|2|b|0.00004|2.5|0|
|3|n|0.00008|1|0|
|4|a|0.00008|2.5|0|
|5|t|0.00008|1|0.5|
|6|i|0.00008|2.5|0.5|

[均值曲线](mean_curve.csv) · [各起点损失](per_model.csv) · [持续达标](milestones.csv) · [配对区间](paired.csv) · [确认时绝对差异](gaps.csv) · [四项追平](match.csv) · [混训与复习的首见损失构成](choice.csv)

配对区间按候选列减对照列，降损是正值，损失差是负值更好。空白代表未达到或无法定义。曲线是单独在每个模型上减去自己的起点，再在四个模型上取平均。均值曲线不代替逐起点确认。

## 实现和核验

[模型](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e1_model.py) · [训练](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e1_train.py) · [原始配置](../../../Projects/small-model-moe/code/1217_unet_moe/v5/recipes/) · [达标计算](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e19_joint.py) · [配对复算与绘图](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e21_panel.py) · [同质量匹配](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e21_match.py) · [复习与选词](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e1_retention.py) · [门干预](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e27_replay.py)

原始文件在 `/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/`。各标签目录包含配置、曲线、数据指纹、训练事件文件和模型状态。绘图从原始逐文档损失重算，显示版加大图例与标题间距，保留全部测点。全网三层 Top-2，外部模型、不同分词器与更大规模的结论待验证。

## 第二块新文本 E27

[学习曲线](query.svg) · [高清图](query.png)。矩阵顺序 a、b、n、c、f、q。a 和 b 是普通训练，输入位移分别为 ×2.5 和 ×4。n、c、q 均用 ×2.5 和首见监督 .25，依次为无门、只学偏置和内容门。f 用 ×4 和首见监督 .25。

[均值曲线](e27_mean_curve.csv) · [分起点损失](e27_per_model.csv) · [确认步数](e27_milestones.csv) · [配对区间](e27_paired.csv) · [加门后的四项追平](e27_q_match.csv) · [首见监督的四项追平](e27_f_match.csv) · [首见分解](e27_choice.csv) · [关门与错配](e27_interventions.csv)

## 第三块新文本 E28

[学习曲线](factorial.svg) · [高清图](factorial.png)。矩阵顺序 b、f、g、c、q。输入均为 ×4。依次为普通目标、首见 .25、只加内容门、首见加常数、首见加内容门。干预表为干预损失减正常损失。输入和答案的有序对曾出现过记作 linked，只有答案重复记作 separate。

[均值曲线](e28_mean_curve.csv) · [分起点损失](e28_per_model.csv) · [确认步数](e28_milestones.csv) · [配对区间](e28_paired.csv) · [加门后的四项追平](e28_q_match.csv) · [首见监督的四项追平](e28_f_match.csv) · [有首见监督时的干预](e28_q_interventions.csv) · [没有首见监督时的干预](e28_g_interventions.csv) · [E27 与 E28 重复搭配分层](context.csv) · [条件覆盖量](opportunity.json)

## E28s 输入步长交叉对照

前四组是 ×1 的 b、f、g、q，后四组是 ×4 的 b、f、g、q。只放大输入表的实际 AdamW 位移。每次对比有四个相同起点，各读同一批文段。[分层效果图](context.svg) · [高清图](context.png) · [逐起点作图值](context_points.csv)。

[均值曲线](e28s_mean_curve.csv) · [分起点损失](e28s_per_model.csv) · [确认步数](e28s_milestones.csv) · [配对区间](e28s_paired.csv) · [第 4 组质量对齐](e28s_match4.csv) · [第 5 组质量对齐](e28s_match5.csv) · [第 6 组质量对齐](e28s_match6.csv) · [第 7 组质量对齐](e28s_match7.csv) · [第 8 组质量对齐](e28s_match8.csv)

## 同层搭档与历史条件的开发检验

固定 2841，r、i、d 分别读主专家输出、FFN 输入、主专家编号。e26a 表示 ×4 加首见监督，e29q 再加 Q 门。e30s 仅在当前词元此前出现过时允许 Q 门改变倍率，e30l 则使用前一个位置的条件。[E29 重放实现](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e29_replay.py)。

[E29 配对损失](e29_paired.csv) · [达标](e29_milestones.csv) · [逐步曲线](e29_learning.csv) · [重放干预](e29_interventions.csv) · [换人计数](e29_routes.csv) · [参数与推理预算](e29_cost.csv) · [训练预算](e29_train_cost.csv) · [E30 配对](e30_paired.csv) · [E30 曲线](e30_learning.csv) · [E30 确认](e30_milestones.csv)

## 搭档门的跨起点检查 E29v

复用 E28 已知文本。第 1 组为 E28f，第 2 组为 E29v 的主专家输出门。只作方向检查。

[均值曲线](e29v_mean_curve.csv) · [分起点损失](e29v_per_model.csv) · [确认步数](e29v_milestones.csv) · [配对区间](e29v_paired.csv) · [实值追平](e29v_match.csv) · [两个文段中唯一目标的实际损失](context_examples.json) · [E30 推理](e30_cost.csv) · [E30 训练](e30_train_cost.csv)

## E31 限制新增门只调权

2841 开发起点。e26a 为同监督对照，e29r 允许改变搭档，e31r、i、d 只调权，分别输入主专家输出、本层输入、专家编号。

[文段配对损失](e31_paired.csv) · [学习轨迹](e31_learning.csv) · [确认步数](e31_milestones.csv)

## E30v 新文本复验

[学习曲线](history.svg) · [高清图](history.png)。主表按 b、f、q、l、s 排列。b 为普通训练，后四者均加首见组内目标。f 无门，q 全位置调节，l 用前一位置的条件，s 按当前输入词元此前是否出现放行。

[均值曲线](e30v_mean_curve.csv) · [分起点损失](e30v_per_model.csv) · [确认步数](e30v_milestones.csv) · [配对区间](e30v_paired.csv) · [四项实际追平](e30v_match.csv) · [各起点完整学习曲线和耗时](e30v_learning.csv)

## E30v 语境适应与出现条件的区别

[损失贡献图](split.svg) · [高清图](split.png)。六组表按 b、f、q、l、c、s 排列。c 只允许每头偏置起作用。图中蓝色为 c 减 f，绿色为 s 减 c，读取 e30v_context.csv 的 point、lower、upper 列乘 1,000。区间为共享文段配对重抽。新旧搭配由是否重复出现相同相邻词元对定义。

[新旧搭配与分臂差值](e30v_context.csv) · [覆盖位置](e30v_availability.csv) · [逐文段数据校验值](e30v_context_inputs.json) · [六组配对](e30v_bias.csv) · [六组各起点](e30v_bias_models.csv) · [内容门与各对照的实际追平](e30v_bias_match.csv) · [六组确认步](e30v_bias_milestones.csv) · [六组逐步损失与时间](e30v_bias_learning.csv)

## E32　用第一位的输出选搭档

[研究结论](index.html#e32) · [换人例子](e32_pair.svg) · [高清图](e32_pair.png) · [输入、分数与权重](e32_example.json) · [分层权重统计](e32_slot_stats.csv)。图左仅展示三位非主专家，纵坐标为 115 减 140 倍打分。右侧取两位被选者的 softmax。换人位置的权重比例按所有发生换人的第二槽权重和除以全部第二槽权重和。槽位来自执行目录 `analysis/e32fixed/slots.npz`，按全部层和位置计。

[稀疏执行](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e32_sparse.py) · [实际训练配置](../../../Projects/small-model-moe/code/1217_unet_moe/v5/recipes/e32sr.json) · [稀疏基线](../../../Projects/small-model-moe/code/1217_unet_moe/v5/recipes/e32sb.json) · [固定权重检查](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e32_replay.py) · [缓存解码核验](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e32_deploy.py)。开发起点 2841。训练差按候选减基线，干预差按恢复原生选择或权重减正常前向。复习增量以 1,088 步减 1,024 步。

[参考实现配对差](e32_paired.csv) · [只改门的信号和选择](e32_contrast.csv) · [参考组达标](e32_ref_milestones.csv) · [两组真实稀疏训练曲线](e32_curve.csv) · [持续达标](e32_milestones.csv) · [稀疏训练与复习配对](e32_sparse.csv) · [冻结两槽干预](e32_fixed.csv) · [分层换人](e32_routes.csv) · [原始重放损失](e32_levels.csv) · [参数与整段前向](e32_budget.csv) · [训练 FLOPs 与实耗](e32_compute.csv) · [缓存正确性](e32_cache.csv) · [同步时延](e32_timing.csv) · [反序复核](e32_rev.csv) · [逐次耗时](e32_raw.csv) · [反序逐次耗时](e32_raw_rev.csv)

## E33–E36　拆开一个词元的表征对选专家有用吗？

[离线报告](index.html#e33) · [首见差值图](ffn_split.svg) · [高清图](ffn_split.png) · [低频重复的搭配对照](e33_36_bigrams.csv) · [同时追平原生门四项实值](e33_36_match.csv) · [三项分解配对区间](e36_decomposition.csv)

四轮都以 e32sb 为强基线。误差条来自各轮 compare.csv 中 tail_first 与 last_three_mix 的 lower_95 和 upper_95，点为 delta_nats，菱形取 mix_endpoint，均乘 1,000。单位为每个目标的千分之一 nat。controls 表为对照减本轮主方案。bigram 表保留真实答案未见、相邻词元对在前缀中出现过和答案出现过但词对未出现三种情况。match 表按第 512、768、1024 步分别比较，空值为未满足，零与 0.005 的容差分列。末步和复习的三项分解使用 e36ret 的逐篇数据，复用 e19_joint 配对重抽 2,048 次。

[训练入口](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e1_train.py) · [稀疏前向](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e32_sparse.py) · [缓存检查](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e36_deploy.py) · [真实配置 E36p](../../../Projects/small-model-moe/code/1217_unet_moe/v5/recipes/e36p.json) · [预测与日志](../../../research/small-model-moe/main/explore/1217_unet_moe/real_end_to_end.md#e33)

[E33 学习轨迹](e33_curve.csv) · [E33 与原生门配对](e33_compare.csv) · [E33 持续确认](e33_steps.csv) · [E33 对照减主方案](e33_controls.csv) · [E34 学习轨迹](e34_curve.csv) · [E34 与原生门配对](e34_compare.csv) · [E34 持续确认](e34_steps.csv) · [E34 对照减主方案](e34_controls.csv) · [E35 学习轨迹](e35_curve.csv) · [E35 与原生门配对](e35_compare.csv) · [E35 持续确认](e35_steps.csv) · [E35 对照减主方案](e35_controls.csv) · [E36 学习轨迹](e36_curve.csv) · [E36 与原生门配对](e36_compare.csv) · [E36 持续确认](e36_steps.csv) · [E36 对照减主方案](e36_controls.csv) · [前三轮计算和时长](e35_compute.csv) · [前三轮参数和整段前向](e35_budget.csv) · [E36 计算和时长](e36_compute.csv) · [E36 参数和整段前向](e36_budget.csv) · [实际推理时延](e36_latency.csv) · [逐次时延](e36_samples.csv) · [同输入的专家集合改变](e36_routing.csv) · [完整与缓存正确性](e36_match.csv) · [频率组分解](e36_levels.csv) · [出现状态与具体选词](e36_choice.csv)

## E37–E40　逐层 MoE 的历史读取和专家选择

[报告](index.html#e37) · [源图](recall.svg) · [高清图](recall.png) · [绘图数据](recall.csv) · [原始稀疏分发](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e32_sparse.py) · [两半分发](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e39_parts.py) · [历史读取](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e40_recall.py)

[E37 完整配对](e37_paired.csv) · [E37 四项实值匹配](e37_match.csv) · [E38 完整配对](e38_paired.csv) · [E38 四项实值匹配](e38_match.csv) · [E39 完整配对](e39_paired.csv) · [E39 四项实值匹配](e39_match.csv) · [E40 完整配对](e40_paired.csv) · [E40 四项实值匹配](e40_match.csv)

[E39 专家动作](e39_choices.csv) · [E39 解码](e39_deployment.csv) · [E39 耗时](e39_timing.csv) · [E40 专家动作](e40_choices.csv) · [E40 解码](e40_deployment.csv) · [E40 耗时](e40_timing.csv)

[训练段粗匹配](e40_train_clue.csv) · [有重叠偏差的对照](e40_train_same_doc.csv) · [无重叠复算](e40_train_even.csv) · [左侧语境](e42_train_match.csv) · [首见分解与关门](e40_components.csv)

[E37 学习轨迹](e37_curve.csv) · [E37 与原生门配对](e37_compare.csv) · [E37 持续确认](e37_steps.csv) · [E37 对照减主方案](e37_controls.csv) · [E38 学习轨迹](e38_curve.csv) · [E38 与原生门配对](e38_compare.csv) · [E38 持续确认](e38_steps.csv) · [E38 对照减主方案](e38_controls.csv) · [E39 学习轨迹](e39_curve.csv) · [E39 与原生门配对](e39_compare.csv) · [E39 持续确认](e39_steps.csv) · [E39 对照减主方案](e39_controls.csv) · [E40 学习轨迹](e40_curve.csv) · [E40 与原生门配对](e40_compare.csv) · [E40 持续确认](e40_steps.csv) · [E40 对照减主方案](e40_controls.csv) · [E37 计算实测](e37_compute.csv) · [E38 计算实测](e38_compute.csv) · [E39 计算实测](e39_compute.csv) · [E40 计算实测](e40_compute.csv)

## E40v 复验与 E41 第二位专家的混合系数

[E41 完整配对](e41_paired.csv) · [实值匹配](e41_match.csv) · [成员变化与负系数](e41_choices.csv) · [缓存](e41_deployment.csv) · [与其他任务并发时的计时](e41_timing.csv)

[E41 学习轨迹](e41_curve.csv) · [E41 与原生门配对](e41_compare.csv) · [E41 持续确认](e41_steps.csv) · [E41 对照减主方案](e41_controls.csv) · [E41 计算实测](e41_compute.csv) · [复验配对](e40v_paired.csv) · [起点明细](e40v_per_model.csv) · [复验学习曲线](e40v_learning.csv) · [复验达标](e40v_steps.csv) · [实值匹配](e40v_match.csv) · [达标差距](e40v_gaps.csv)

## E42 与 E43　语境条件和历史强度

[真实语境条件完整配对](e42_paired.csv) · [实值对齐](e42_match.csv) · [独立文段逐模型复算](e43_starts.csv) · [部署对照实现](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e43_eval.py)

[E42 学习轨迹](e42_curve.csv) · [E42 与原生门配对](e42_compare.csv) · [E42 持续确认](e42_steps.csv) · [E42 对照减主方案](e42_controls.csv) · [E42 计算实测](e42_compute.csv) · [六种推理策略配对](e43_paired.csv) · [六种推理策略逐起点](e43_per_model.csv)

## E42v　历史门是否需要左邻关系

四列为原生 f、查询强度门 s、原始逐头门 h、增加左邻关系的逐头门。

[E42v 复验配对](e42v_paired.csv) · [E42v 起点明细](e42v_per_model.csv) · [E42v 复验学习曲线](e42v_learning.csv) · [E42v 复验达标](e42v_steps.csv) · [E42v 实值匹配](e42v_match.csv) · [E42v 达标差距](e42v_gaps.csv)

## E44–E46　独立确认与同预算续训

[独立复验图](strength.svg) · [高清图](strength.png) · [E44 逐起点复算](e44_starts.csv) · [E45 学习曲线](speed.svg) · [高清图](speed.png) · [逐点数据](e45_mean.csv) · [逐起点复算](e45_starts.csv) · [E45 选人](e45_choices.csv) · [解码计时](e45_timing.csv) · [缓存核对](e45_deployment.csv) · [E43 全关比较](e43_half_vs_off.csv) · [E46 逐起点复算](e46_starts.csv) · [E44 代码](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e44_eval.py) · [E46 代码](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e46_eval.py)

[E45 复验配对](e45_paired.csv) · [E45 起点明细](e45_per_model.csv) · [E45 复验学习曲线](e45_learning.csv) · [E45 复验达标](e45_steps.csv) · [E45 实值匹配](e45_match.csv) · [E45 达标差距](e45_gaps.csv) · [E45 计算量](e45_compute.csv) · [E44 复验配对](e44_paired.csv) · [E44 各起点](e44_per_model.csv) · [E46 复验配对](e46_paired.csv) · [E46 各起点](e46_per_model.csv)

## E47　相同检索下的动态门与常数门

[动态门与常数门逐起点差异](e47_starts.csv) · [架构图](route.svg) · [高清图](route.png) · [复验代码](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e47_eval.py) · [逐头计算](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e40_recall.py)

[E47 配对区间](e47_paired.csv) · [E47 各模型损失](e47_per_model.csv)

## E48–E49　新训练流与训练、推理贡献

[整体结论](index.html#e48) · [新训练流曲线](progress.svg) · [高清图](progress.png) · [逐点数据](e48_mean.csv) · [E48 复算](e48_starts.csv) · [实际门分配](e48_choices.csv) · [缓存验证](e48_deployment.csv) · [部署计时](e48_timing.csv) · [E49 复算](e49_starts.csv) · [头平均强度](e49_strength.csv) · [事后分解](e49_interaction.csv) · [同质量比较](timesteps.csv) · [全部续训定位与检查点摘要](verified_runs.csv) · [E48 训练配置](../../../Projects/small-model-moe/code/1217_unet_moe/v5/recipes/e48v2h.json) · [E49 实现](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e49_eval.py)

[E48 复验配对](e48_paired.csv) · [E48 起点明细](e48_per_model.csv) · [E48 复验学习曲线](e48_learning.csv) · [E48 复验达标](e48_steps.csv) · [E48 实值匹配](e48_match.csv) · [E48 达标差距](e48_gaps.csv) · [E48 计算量](e48_compute.csv) · [E49 配对区间](e49_paired.csv) · [E49 逐起点](e49_per_model.csv)
