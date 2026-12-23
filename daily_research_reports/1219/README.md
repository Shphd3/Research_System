# 12 月 19 日研究资料

- [Bank of Values 精读，换一个名字，答案为什么会变？](bank_of_values/index.html) · [单头加权和高清图](bank_of_values/reading.png) · [可编辑 SVG](bank_of_values/reading.svg)　同一自然语言例子的教学推导，数值为手算假设。
- [历史位置该留在哪几轮？黄睿钧的压缩实验与曹恒杰的小型 V6](loop/index.html) · [六张图与全部数表](loop/README.md) · [完整离线包](loop/loop-kv.zip)　原权重重放、17 次训练、固定权重干预及限制。研究判断待审阅。

- [逐层 MoE 的首见学习与条件门控](moe_router/index.html) · [四起点学习曲线](moe_router/learning.svg) · [首见训练示例](moe_router/credit.svg) · [逐起点确认步数](moe_router/milestones.csv) · [配对区间](moe_router/paired.csv) · [追平对照](moe_router/match.csv) · [复习分解](moe_router/choice.csv)　真实 DCLM 上的继续训练。
- [逐层 MoE 实验数表与代码](moe_router/README.md) · [E27 查询门](moe_router/query.svg) · [E28 学习曲线](moe_router/factorial.svg) · [E28 配对区间](moe_router/e28_paired.csv) · [重复搭配分层](moe_router/context.csv)　分开检验首见目标、嵌入更新及门的贡献。
- [五份 V 能减到两份吗？可切换结构和实测结果](loop_micro/index.html) · [恒杰 d640 同款图](loop_micro/original.png) / [SVG](loop_micro/original.svg) · [宽 64 并排图](loop_micro/compare.png) / [SVG](loop_micro/compare.svg) · [训练图](loop_micro/results/validation.png) / [SVG](loop_micro/results/validation.svg)
  - 单图含 [完整融合](loop_micro/v6.png) / [SVG](loop_micro/v6.svg)、[两端融合](loop_micro/ends.png) / [SVG](loop_micro/ends.svg)、[只取最新](loop_micro/latest.png) / [SVG](loop_micro/latest.svg)。实测表含[验证曲线](loop_micro/results/eval.csv)、[配对差](loop_micro/results/paired.csv)、[宽 160 冻结检查](loop_micro/results/d160_frozen.csv)。
- [历史压成四个位置，回看浅层能补回来吗？](loop_readback/index.html) · [并排架构](loop_readback/comparison.png) / [SVG](loop_readback/comparison.svg) · [恒杰 V6](loop_readback/reference.png) / [SVG](loop_readback/reference.svg) · [对应回读](loop_readback/mentor.png) / [SVG](loop_readback/mentor.svg) · [四组如何对应](loop_readback/matched.png) / [SVG](loop_readback/matched.svg) · [距压缩边界的损失](loop_readback/effect.png) / [SVG](loop_readback/effect.svg)
  - 宽 160，三颗种子九次短训。[监控曲线](loop_readback/tables/curve.csv) · [留出结果](loop_readback/tables/panel.csv) · [配对差](loop_readback/tables/contrast.csv) · [事后分段](loop_readback/tables/distance.csv)
- [什么时候要调节注意力，什么时候要换专家](moe_router/index.html) · [E30v 新文本学习曲线](moe_router/history.svg) · [E28 逐起点差异](moe_router/context.svg) · [全部对照与数表](moe_router/README.md) · [离线包](moe_router/moe_router.zip)　E28–E31 真实逐层 MoE 续训及首见、重复与换搭档的分工。
- [E32 稀疏路由与部署核验](moe_router/index.html#e32) · [一次真实换人](moe_router/e32_pair.svg) · [高清图](moe_router/e32_pair.png) · [完整数据与源代码入口](moe_router/README.md) · [离线包](moe_router/moe_router.zip)
- [拆开词元表征能否改善逐层 MoE 路由](moe_router/index.html#e33) · [首见差值图](moe_router/ffn_split.svg) · [高清图](moe_router/ffn_split.png) · [实测证据](moe_router/README.md) · [完整离线包](moe_router/moe_router.zip)　E33–E36，18 组真实续训与部署核验。
- [逐层 MoE 的条件读取与长尾学习](moe_router/index.html#e48) · [架构图](moe_router/route.svg) · [高清架构图](moe_router/route.png) · [确认集分项](moe_router/strength.svg) · [E45 学习曲线](moe_router/speed.svg) · [E48 学习曲线](moe_router/progress.svg) · [E48 高清曲线](moe_router/progress.png) · [单起点开发对照](moe_router/recall.svg) · [数据和证据索引](moe_router/README.md) · [59 次续训核验](moe_router/verified_runs.csv) · [完整离线包](moe_router/moe_router.zip)　E37–E49。相同检索下比较常数门与动态门，分别审查训练和部署。

- [E48 如何借用历史 V](e48_read/index.html) · [高清图](e48_read/e48.png) · [可编辑 SVG](e48_read/e48.svg)

- [FFN 专家选择、写入与遗忘，E50–52](ffn_router/index.html) · [原始曲线 CSV](ffn_router/curves.csv) · [训练与核验](../../research/small-model-moe/main/explore/1217_unet_moe/real_end_to_end.md#e52-results)　单开发起点、16 组真实语料短续训。
  - 低频首见 [高清图](ffn_router/first.png) · [SVG](ffn_router/first.svg)
  - 常用 [高清图](ffn_router/common.png) · [SVG](ffn_router/common.svg)
  - 低频重复 [高清图](ffn_router/repeat.png) · [SVG](ffn_router/repeat.svg)
  - 整体 [高清图](ffn_router/all.png) · [SVG](ffn_router/all.svg)

- [历史匹配、首见学习和专家分发](moe_matching/index.html) · [证据索引](moe_matching/README.md) · [5.08 亿参数模型独立语段复验](moe_matching/e62/strength.svg) · [四起点曲线](moe_matching/e53/learning.svg) · [同质量核对](moe_matching/e53/quality.svg) · [常规训练复验](moe_matching/e59/learning.svg) · [历史读取结构](moe_matching/structure.svg)
- [功能簇随参数位置改变吗？](moe_matching/dynamics/triples.png) · [SVG](moe_matching/dynamics/triples.svg) · [原始表和分母](moe_matching/README.md#分层学习动力学)　T3 在对应模型未见目标子集上的复算，来源未完全隔离。
- [深层 V 越来越像，哪些信息能只存一次？](value_common/index.html) · [六轮对照图](value_common/geometry.png) / [SVG](value_common/geometry.svg) · [逐篇表](value_common/by_document.csv) · [分轮表](value_common/rounds.csv)　已有重放结果的逐篇复核、中心化推导与同字节比较草案。

- [MoE 与 Loop 存储清理和恢复记录](storage_cleanup_1219.md)

- [后期 QK 分侧交换对首见和两类复现的实际影响](moe_matching/dynamics/qk_route.png) · [SVG](moe_matching/dynamics/qk_route.svg) · [证据与分母](moe_matching/README.md#分层学习动力学)

- [局部共享能预测等预算的 V 压缩收益吗？](value_test/index.html) · [逐轮对照 PNG](value_test/depth.png) / [SVG](value_test/depth.svg) · [逐头与整轮](value_test/tables/heads.csv) · [几何变化](value_test/tables/h1.csv) · [分任务](value_test/tables/tasks.csv) · [跨篇预测](value_test/tables/corr.csv) · [分半稳定性](value_test/tables/stability.csv) · [第 4 轮分窗](value_test/tables/boundary.csv) · [原权重与实验记录](../../research/small-model-moe/main/explore/1219_loop/value_test.md)。固定三份原版六轮 Loop，512 篇文章。可按头查询绝对损失、重建和读出。

- [固定读取以后，门能分对写入吗](moe_matching/dynamics/query_writes.png) · [SVG](moe_matching/dynamics/query_writes.svg) · [数据](moe_matching/README.md#分层学习动力学)

- [E81 的前向计算和训练分配](moe_matching/dynamics/write_rule.png) · [SVG](moe_matching/dynamics/write_rule.svg) · [与写入实测的联系](moe_matching/README.md#分层学习动力学)

- [E80 全表加速](moe_matching/dynamics/e80all.png) · [SVG](moe_matching/dynamics/e80all.svg) · [E80 仅低频行加速](moe_matching/dynamics/e80rare.png) · [SVG](moe_matching/dynamics/e80rare.svg) · [同有效词元的比较](moe_matching/README.md#分层学习动力学)

- [FFN、V 和 QK 跨文档互助分解](moe_matching/dynamics/transfer.png) · [SVG](moe_matching/dynamics/transfer.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [同一低频监督下的四种架构](moe_matching/dynamics/credit.png) · [SVG](moe_matching/dynamics/credit.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [普通交叉熵下的四种架构](moe_matching/dynamics/baseline.png) · [SVG](moe_matching/dynamics/baseline.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [更换学习来源后，第五层 QK 的偏好仍能跨初始化复现](moe_matching/dynamics/cross_sources.png) · [SVG](moe_matching/dynamics/cross_sources.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [已见答案在新语境中为何失分](moe_matching/dynamics/no_match.png) · [SVG](moe_matching/dynamics/no_match.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [同一类低频预测，哪些计算应一起学？离线交互报告](moe_matching/dynamics/index.html) · [证据索引](moe_matching/README.md#分层学习动力学)

- [拆分更新方向还是加大步长](moe_matching/dynamics/step_direction.png) · [SVG](moe_matching/dynamics/step_direction.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [十轮计算，只写五次 KV，哪五次值得留？](kv_policy/index.html) · [翻转复核](kv_policy/flip.png) / [SVG](kv_policy/flip.svg) · [跨轮写入](kv_policy/writes.png) / [SVG](kv_policy/writes.svg) · [独立样本主表](kv_policy/tables/boundary.csv) · [逐头](kv_policy/tables/heads.csv) · [分任务](kv_policy/tables/tasks.csv) · [几何](kv_policy/tables/h1.csv) · [分半](kv_policy/tables/stability.csv) · [关联](kv_policy/tables/corr.csv) · [组会、模型与复算入口](../../research/small-model-moe/main/explore/1219_loop/policy_check.md)。新文章只按事前约定裁定第 4 轮任务差，跨轮选写入表尚未执行。

- [更新对齐后，查询门改善了什么](moe_matching/dynamics/update_control.png) · [SVG](moe_matching/dynamics/update_control.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [文章内首见和训练文档曝光](moe_matching/dynamics/document_exposure.png) · [SVG](moe_matching/dynamics/document_exposure.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [先共享和从头拆的训练曲线](moe_matching/dynamics/stage_fork.png) · [SVG](moe_matching/dynamics/stage_fork.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [分组是否改变冲突发生的时机](moe_matching/dynamics/matched_windows.png) · [SVG](moe_matching/dynamics/matched_windows.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [两条真实训练轨迹的差值与分头决策](moe_matching/dynamics/stage_delta.png) · [SVG](moe_matching/dynamics/stage_delta.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [同一条绑定换问法的学习与保持](moe_matching/dynamics/binding.png) · [SVG](moe_matching/dynamics/binding.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [循环 Transformer 的写入、读取与专家分工](loop_atlas/index.html) · [英文引言与相关工作](loop_atlas/manuscript.md) · [90 项文献对照](loop_atlas/literature.csv) · [V6 两道门](loop_atlas/figures/fusion.svg) · [复核与图源](loop_atlas/README.md) · [离线包](loop_atlas/loop_atlas.zip)　12 月 11–19 日组会想法、实现边界、已有反例与 14 项控制变量。

- [DHA 与恒杰 V6 的 KV 写入和读取](dha_v6/index.html) · [主图](dha_v6/readout.png) / [SVG](dha_v6/readout.svg) · [三次写入的手算示意](dha_v6/mixtures.png) / [SVG](dha_v6/mixtures.svg)　可调上一轮的混合比例，区分保留原始值和保留已混值。

- [互换模型参数后，哪部分仍支持低曝光事实预测](moe_matching/dynamics/where_signal.png) · [SVG](moe_matching/dynamics/where_signal.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [短时补偿掩盖了旧写入的损失](moe_matching/dynamics/retention.png) · [SVG](moe_matching/dynamics/retention.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [相似的遗忘曲线与不同的恢复手段](moe_matching/dynamics/retention_training.png) · [SVG](moe_matching/dynamics/retention_training.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [一次写入先放大再减弱](moe_matching/dynamics/one_write.png) · [SVG](moe_matching/dynamics/one_write.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [长尾知识学会以后，什么值得分开保护？](long_tail_review/index.html) · [完整离线包](long_tail_review/long_tail_review.zip) · [55 篇文献索引](long_tail_review/literature.csv) · [数据与复核说明](long_tail_review/README.md)　以合成查表、自然语言路由和配对事实写入检验注意力拆分的边界。含 15 张矢量图。
