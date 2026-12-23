# 12 月 20 日研究交付

- [从同一词位看 V6 重配与三位量化 · 离线交互讲解](kv/guide.html) · [图和证据](kv/README.md)

- [公共知识能否指导长尾分发与更新 · 阶段结论](moe_matching/stage_summary.md) · [实验索引与中断位置](moe_matching/stage_evidence.md#pause)

- [长尾更新保留与专家分离](moe_matching/README.md)

- [第 32 步写入在各层的恢复量](moe_matching/dynamics/layer_protect.png) · [SVG](moe_matching/dynamics/layer_protect.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [保住绑定和选对答案的差异](moe_matching/dynamics/binding_loss.png) · [SVG](moe_matching/dynamics/binding_loss.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [真实搭配的跨篇学习与模块干预](moe_matching/dynamics/natural_transfer.png) · [SVG](moe_matching/dynamics/natural_transfer.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [偏好相同的特征是否适合共同更新](moe_matching/dynamics/sae_update.png) · [SVG](moe_matching/dynamics/sae_update.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [恒杰 V6 的 KV 写入、保留与压缩，阶段冻结](kv/index.html) · [原图和证据](kv/README.md)

- [固定末词的跨篇迁移与计算路径](moe_matching/dynamics/attention_read_write.png) · [SVG](moe_matching/dynamics/attention_read_write.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [低频搭配的旧组变化与首次曝光](moe_matching/dynamics/fresh_exposure.png) · [SVG](moe_matching/dynamics/fresh_exposure.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [E136 真实学习反馈与跨篇迁移](moe_matching/dynamics/update_feedback.png) · [SVG](moe_matching/dynamics/update_feedback.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- [同位持久与跨篇分发的差异](moe_matching/dynamics/feedback_transfer.png) · [SVG](moe_matching/dynamics/feedback_transfer.svg) · [分层动力学](moe_matching/README.md#分层学习动力学)

- 恒杰 V6 在 L4 与 L6 更新了什么　[交互讲解](v6_writes/index.html) · [架构](v6_writes/flow.png) · [SVG](v6_writes/flow.svg) · [L4](v6_writes/gate4.png) · [SVG](v6_writes/gate4.svg) · [L6](v6_writes/gate6.png) · [SVG](v6_writes/gate6.svg) · [留出损失](v6_writes/loss.png) · [SVG](v6_writes/loss.svg)

- [A1 四轮循环的有效维度和 Value 压缩 · 交互结果](a1_depth/index.html) · [逐轮数值](a1_depth/rounds.csv) · [实验记录](../../research/small-model-moe/main/explore/1220_a1_depth/log.md)
  - [训练阶段与轮次](a1_depth/depth.png) · [SVG](a1_depth/depth.svg)
  - [首末轮配对区间](a1_depth/contrast.png) · [SVG](a1_depth/contrast.svg)
  - [局部共享三项比较](a1_depth/shared.png) · [SVG](a1_depth/shared.svg)

- [MoE 训练的质量与时间 · 三档联合门槛](moe_efficiency/index.html) · [四项曲线](moe_efficiency/curves.svg) · [连续确认](moe_efficiency/gate.svg) · [原始证据](../../research/small-model-moe/main/explore/1217_unet_moe/relation_updates.md#e154)

- [E13 哪些历史位置可以共享 K 或 V · 离线交互](kv_grain/index.html) · 128→96 [图](kv_grain/cost64.png) [SVG](kv_grain/cost64.svg) · 128→64 [图](kv_grain/cost128.png) [SVG](kv_grain/cost128.svg) · [完整证据](../../research/small-model-moe/main/experiments/10_loop_mechanisms/E13_kv_grain/detailed.md)

- [已知地点怎样帮助学习新人物，当前读出的贡献能否分配写入](prior_and_updates/index.html) · [学习与复习](prior_and_updates/learning.svg) · [PNG](prior_and_updates/learning.png) · [真实语料更新对照](prior_and_updates/credit.svg) · [PNG](prior_and_updates/credit.png) · [证据与复算](../../research/small-model-moe/main/explore/1217_unet_moe/relation_updates.md#fig161)

- 恒杰 Loop Transformer V6（d640）架构示意图。上方逐轮对齐注意力参数、专家和 KV 写入，下方展开 L6 写入及 L7 的两次残差更新。三角图标表示因果可见范围。 [高清图](v6_architecture/v6.png) · [可编辑矢量图](v6_architecture/v6.svg) · [模型源码](../../Projects/small_model/users/HengjieCao/code/loop/train_d3_v6_ceiling.py#L255)

- [尚老师的 U-Net 与 V6 训练对照 · 离线逐层查看](v6_unet/index.html) · [十层提案](v6_unet/unet.png) [SVG](v6_unet/unet.svg) · [Fusion 与 Latest](v6_unet/controls.png) [SVG](v6_unet/controls.svg) · [仓库两种 U-Net](v6_unet/sources.png) [SVG](v6_unet/sources.svg) · [六级原实现](../../Projects/small_model/users/LiShang/looped_layer/experiment1.py#L1178) · [V7](../../Projects/small_model/users/HengjieCao/code/loop/v7_arch.py#L104) · [训练对照代码](../../Projects/small-model-moe/code/1219_v6_long/runner.py#L29)

- [12 月 11–20 日 KV 位置压缩与跨层共享精简包](KV_1211-1220_精简版.zip) · 10 组报告、E13 摘要与关键数表、6 份会议转写。解压后打开 index.html。SHA256 `1617dad41dd60d0deecbd85427b5834e450dff7a72e614c1052b0cd1e1f2fedb`。

- [V6-d384 与 Latest 的跨层重配与词位共享](v6_policy/index.html) · [架构](v6_policy/architecture.svg) · [分工](v6_policy/updates.svg) · [位置曲线](v6_policy/sharing.svg) · [三项复查记录](../../research/small-model-moe/main/explore/1220_policy/log.md)

- [新增 checkpoint 清理、Loop 保留目录与恢复记录](storage_delta.md)

- [V6 末段循环的读出与跳轮对照](loop_readout/index.html) · [路径预览](loop_readout/paths.png) · [可编辑源图](loop_readout/paths.svg) · 设计讲解，尚无实验结果。

- [E14 关系题 P0 结果](../../research/small-model-moe/main/experiments/10_loop_mechanisms/E14_relation_loop/summary.md) · [一步题互换奖品后的选择](loop_relation/pairs.png) · [SVG 源图](loop_relation/pairs.svg) · [Anchor](../../research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H14_relation_loop/anchor_cn.md) · [Protocol](../../research/small-model-moe/main/experiments/10_loop_mechanisms/E14_relation_loop/protocol.md)
