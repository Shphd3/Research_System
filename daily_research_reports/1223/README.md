# 12 月 23 日研究交付

## Loop Transformer　跨层 K 重合与读取

[离线汇报](kv_overlap/index.html) · [PDF](kv_overlap/K_overlap.pdf) · [组会口述稿](kv_overlap/组会口述稿.md) · [数据与图表](kv_overlap/数据说明.md) · [复做日志](../../research/small-model-moe/main/explore/1223_k_overlap/log.md) · [打包下载](1223_K_overlap.zip)

[对接逐段解读，仅供个人备会](kv_overlap/会前对接逐段解读.md) 未收入汇报包。

## 同一阶段，重写 KV 的价值在哪里发生变化？

[组会简稿](write_mechanism/组会简稿.md) · [离线图文与八张图](write_mechanism/index.html) · [PNG 和 SVG](write_mechanism/) · [协议、数据和复算](../../research/small-model-moe/main/explore/1223_write_mechanism/log.md)

主讲 [分阶段换读](write_mechanism/stage.png)、[跨阶段投影](write_mechanism/projection.png)、[读出和写回](write_mechanism/read.png)、[等长误差交换](write_mechanism/swap.png)。附图 [回退距离](write_mechanism/distance.png)、[新值与重配](write_mechanism/parts.png)、[低频](write_mechanism/frequency.png)、[训练对照](write_mechanism/tracks.png)。

## K 的跨层重合和 Query 读取

[三个问题的离线图解](overlap_questions/index.html) · [跨层同组](overlap_questions/01_cross_writes.png) · [同层高中物理题](overlap_questions/02_physics.png) · [Q9 读取](overlap_questions/03_query.png) · [按次分组数据](overlap_questions/physics_draws.csv) · [重算](overlap_questions/physics.py) · [绘图](overlap_questions/draw.py)

可编辑图源 [图一](overlap_questions/01_cross_writes.svg) · [图二](overlap_questions/02_physics.svg) · [图三](overlap_questions/03_query.svg)

## 两轮 K 的重合能否解释 Query 读取

[组会展示版](meeting_report/loop_overlap.html) · [可编辑简稿与数据索引](meeting_report/loop_overlap.md) · [Q2 干预图](meeting_report/query2.png) · [矢量图](meeting_report/query2.svg) · [绘图源码](meeting_report/query2.py)

## 同一阶段复用 KV，模型还能分清一道题考什么吗？

[预计稿与长训实测曲线](meeting_report/kv_semantics/index.html) · [可编辑组会预计稿](meeting_report/kv_semantics/组会预计稿.md) · [一分钟口述](meeting_report/kv_semantics/一分钟口述.md)

七组 V7 d384 对照　[验证损失](meeting_report/kv_semantics/v7_loss.png) · [训练损失](meeting_report/kv_semantics/v7_train.png) · [验证矢量图](meeting_report/kv_semantics/v7_loss.svg) · [训练矢量图](meeting_report/kv_semantics/v7_train.svg) · [验证数据](meeting_report/kv_semantics/validation.csv) · [训练百步均值](meeting_report/kv_semantics/training.csv) · [作业状态与来源](meeting_report/kv_semantics/status.csv) · [日志提取](meeting_report/kv_semantics/extract.py) · [绘图](meeting_report/kv_semantics/plot.py) · [网页生成](meeting_report/kv_semantics/report.py)

## 同一阶段复用 KV，模型还能分清一道题考什么吗？ · 实测

[双版本离线汇报](meeting_report/semantic_write/index.html) · [切换 256 个题族的真实干预](meeting_report/semantic_write/index.html#sample) · [六个架构与 26 个检查点](meeting_report/semantic_write/index.html#methods) · [一分钟口述、现场例题与追问](meeting_report/semantic_write/口述与追问.md)

- A 版围绕语义与写入。[投屏 PDF](meeting_report/semantic_write/A_语义与写入.pdf) · [可编辑报告与图表索引](meeting_report/semantic_write/A_语义与写入.md) · [融合值分解](meeting_report/semantic_write/A10_mix.png) · [同题换问法](meeting_report/semantic_write/A4_prompt.png)
- B 版按睿钧会前建议复建。[投屏 PDF](meeting_report/semantic_write/B_重合与读取.pdf) · [可编辑报告与图表索引](meeting_report/semantic_write/B_重合与读取.md) · [同层换题和同包换层](meeting_report/semantic_write/B1_bags.png) · [复用代价](meeting_report/semantic_write/B6_signal.png)

[H21](../../research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H21_semantic_write/anchor_cn.md) · [E21 测前协议](../../research/small-model-moe/main/experiments/10_loop_mechanisms/E21_semantic_write/protocol.md) · [实验摘要](../../research/small-model-moe/main/experiments/10_loop_mechanisms/E21_semantic_write/summary.md) · [原始数据与代码](../../research/small-model-moe/main/experiments/10_loop_mechanisms/E21_semantic_write/detailed.md) · [日志及复核](../../research/small-model-moe/main/explore/1223_semantic_write/log.md) · [图表与报告校验清单](../../research/small-model-moe/main/explore/1223_semantic_write/delivery.sha256)

## E22　不同阶段如何读取和重组已有信息

[三图汇报与可选权重的逐层表](meeting_report/common_update/index.html) · [补充研究 Markdown](meeting_report/common_update/深度研究.md) · [原 E22 组会简稿](meeting_report/common_update/组会简稿.md) · [原三项离线版](meeting_report/common_update/original.html) · [复算与审计](../../research/small-model-moe/main/experiments/10_loop_mechanisms/E22_common_update/detailed.md)
- 01_distance　[SVG](meeting_report/common_update/01_distance.svg) · [PNG](meeting_report/common_update/01_distance.png)
- 02_key　[SVG](meeting_report/common_update/02_key.svg) · [PNG](meeting_report/common_update/02_key.png)
- 03_semantics　[SVG](meeting_report/common_update/03_semantics.svg) · [PNG](meeting_report/common_update/03_semantics.png)
- 04_detail　[SVG](meeting_report/common_update/04_detail.svg) · [PNG](meeting_report/common_update/04_detail.png)
- 05_directions　[SVG](meeting_report/common_update/05_directions.svg) · [PNG](meeting_report/common_update/05_directions.png)
- 06_gain　[SVG](meeting_report/common_update/06_gain.svg) · [PNG](meeting_report/common_update/06_gain.png)

## 新写入的 KV 与学科、分支和主题判断

[组会初稿与 30 秒口述](meeting_report/kv_level_brief/index.html) · [可编辑稿](meeting_report/kv_level_brief/组会初稿.md) · [学科拆分与复算表](meeting_report/kv_level_brief/joint_kv.csv) · [分阶段图](meeting_report/kv_level_brief/labels.png) · [SVG](meeting_report/kv_level_brief/labels.svg) · [绘图和核验](meeting_report/kv_level_brief/build.py)

## 组会 · Loop 加深后，模型怎样复用浅层信息？

[离线三图投屏与口述稿](meeting_report/loop_granularity/index.html) · [编辑稿](meeting_report/loop_granularity/组会报告.md) · [学科、分支、主题的复算](meeting_report/loop_granularity/labels.csv) · [配对检查](meeting_report/loop_granularity/checks.csv) · [绘图与检查](meeting_report/loop_granularity/figures.py)
- KV 更新与历史 V 重配　[SVG](meeting_report/loop_granularity/01_update.svg) · [PNG](meeting_report/loop_granularity/01_update.png)
- 当前词与前词　[SVG](meeting_report/loop_granularity/02_tokens.svg) · [PNG](meeting_report/loop_granularity/02_tokens.png)
- 三级标签与学科拆分　[SVG](meeting_report/loop_granularity/03_labels.svg) · [PNG](meeting_report/loop_granularity/03_labels.png)

## E23 · 同一组 K 方向，后续 Loop 用来做什么？

[离线报告与逐头切换](meeting_report/spectrum/index.html) · [测前协议](../../research/small-model-moe/main/experiments/10_loop_mechanisms/E23_spectrum/protocol.md) · [组会稿](../../research/small-model-moe/main/experiments/10_loop_mechanisms/E23_spectrum/summary.md) · [日志与复算](../../research/small-model-moe/main/explore/1223_spectrum/log.md)

- [完整谱](meeting_report/spectrum/01_alignment.png) · [SVG](meeting_report/spectrum/01_alignment.svg)
- [逐词系数](meeting_report/spectrum/02_coefficients.png) · [SVG](meeting_report/spectrum/02_coefficients.svg)
- [预测作用](meeting_report/spectrum/03_tests.png) · [SVG](meeting_report/spectrum/03_tests.svg)
- [上文重现](meeting_report/spectrum/04_repeat.png) · [SVG](meeting_report/spectrum/04_repeat.svg)

## 同一份融合 Value 在哪一层读？原生读取与换读对照

[组会投屏与讲稿](meeting_report/native_value/index.html) · [编辑稿](meeting_report/native_value/组会报告.md) · [实验日志](../../research/small-model-moe/main/explore/1223_native_value/log.md)
- 读写位置　[SVG](meeting_report/native_value/01_readers.svg) · [PNG](meeting_report/native_value/01_readers.png)
- 两种干预的损失变化　[SVG](meeting_report/native_value/02_effects.svg) · [PNG](meeting_report/native_value/02_effects.png)

## 恒杰 V9 与自训 V7 的 KV 读写对照

[切换 L0–L9 的离线架构图](meeting_report/v89_kv/index.html) · [各版写入位置](meeting_report/v89_kv/kv_schedule.png) · [SVG](meeting_report/v89_kv/kv_schedule.svg) · [V9 的 L7](meeting_report/v89_kv/v9_reader.png) · [SVG](meeting_report/v89_kv/v9_reader.svg) · [逐层配置与文件校验](meeting_report/v89_kv/sources.json) · [构图](meeting_report/v89_kv/build.py) · [渲染](meeting_report/v89_kv/render.cjs)

## V7-Base 与恒杰 V8.1 的末次 KV 写入和逐轮读取

[原图分区与可切换的逐层讲解](meeting_report/v7_v8/index.html) · [读写与窗口](meeting_report/v7_v8/schedule.png) · [SVG](meeting_report/v7_v8/schedule.svg) · [L6 到 L7 的两条路径](meeting_report/v7_v8/l7.png) · [SVG](meeting_report/v7_v8/l7.svg) · [配置核对](meeting_report/v7_v8/sources.json) · [构图与来源检查](meeting_report/v7_v8/build.py)

## 从 Embedding 到专家池，V8.1 与 Qwen3 模块对照

[离线逐模块讲解与四个交互算例](meeting_report/v8_modules/index.html) · [GQA](meeting_report/v8_modules/gqa.png) · [SVG](meeting_report/v8_modules/gqa.svg) · [路由与专家池](meeting_report/v8_modules/experts.png) · [SVG](meeting_report/v8_modules/experts.svg) · [构图与配置检查](meeting_report/v8_modules/build.py)

## GQA 的分组和 SWA 的窗口

[交互图](meeting_report/gqa_swa/index.html) · [PNG](meeting_report/gqa_swa/gqa_swa.png) · [SVG](meeting_report/gqa_swa/gqa_swa.svg) · [构图](meeting_report/gqa_swa/draw.py)
