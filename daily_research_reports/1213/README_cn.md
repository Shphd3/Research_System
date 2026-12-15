# 事实读取与按句聚合

**[E03 交互图解](E03/report.html) · [五页 PDF](E03/report.pdf) · [完整实验包](E03/evidence.zip)**

按句平均后，三层的平均损失都下降了。原有答案的丢失率却从 1.43% 到 15.29% 不等。[真实柜子例题](E03/locker23.png) · [三层对齐图](E03/aligned.png) · [题对得失](E03/flow23.png) · [位置差异](E03/positions.png) · [分组图](E03/groups.png)

[主结果与区间](E03/results.csv) · [逐题核查](E03/transitions.csv) · [正式结论](../../research/small-model-moe/main/experiments/07_frozen_context_kv/E03_sentence_value_pooling/summary.md) · [执行与复算](../../Projects/small-model-moe/code/1213_sentence_value_pooling/README.md)

## 共享注意力中的长尾梯度重叠

[会前汇报与 V5 测量方案](meeting_report/2026-12-13_E01的重叠率能否直接用于V5.md) · [六个层位的复核表](meeting_report/E01-overlap.csv) · [V5 恢复曲线](meeting_report/overlap-retention.svg) · [PNG](meeting_report/overlap-retention.png) · [完整交付包](meeting_report/2026-12-13_V5重叠率核对与测量方案.zip)

复核[问题 08 的 E01 记录](../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E01_uncentered_v1_measurement/detailed.md)。8B 第 28 层的联合 QKV 留出重叠率为 52.23%。恢复曲线按 V5 的合成设定计算。本次未启动分块测量和公共训练回放。

## 前两次实测和注意力头设计练习

**[八页合读报告](2026-12-13_从表征相似性到事实读取.pdf)** · **[实验设计练习](2026-12-13_怎样检验两个注意力头能否互相替代.md)** · **[实验资料 ZIP](QKV-evidence.zip)**

用同一段相机和柜子的故事读两次实验。第一轮找到与问题有关的表征，第二轮直接改动一次读取。新练习讨论关闭一个头后另一个头能否保住答案，尚未实施。

| 目的 | 入口 |
|---|---|
| 找第一轮的文本、实验起点和组会材料 | [第一轮每日记录](../1212/README_cn.md) · [原始组会 ZIP](../1212/1212_表征分析_组会与实验交接.zip) · [十二页报告](../1212/2026-12-12_句内相似性与具体事实读取.pdf) |
| 查看实测图 | [层间 CKA](cka.png) · [相关事实与无关事实](semantic.png) · [四种问法](behavior.png) · [改变读取比例](choice.png) · [分别替换 K 和 V](kv.png) · [分层与逐头结果](layers.png) |
| 核对数字 | [逐层分差及翻转次数](QKV-effects.csv) · [对照差和区间](QKV-contrasts.csv) · [各头的权重和位置排名](QKV-evidence.csv) |
| 核对按句聚合的研究问题与设计 | [Anchor](../../research/small-model-moe/main/problem_anchors/07_frozen_context_kv/anchor_cn.md) · [E03 跑前方案](../../research/small-model-moe/main/experiments/07_frozen_context_kv/E03_sentence_value_pooling/protocol.md) |
| 回查原始判断 | [问题 07](../../research/small-model-moe/main/problem_anchors/07_frozen_context_kv/anchor_cn.md) · [实验索引与前两次结果](../../research/small-model-moe/main/experiments/07_frozen_context_kv/README.md) · [执行日志](../../research/small-model-moe/main/explore/1213_qkv_interchange/log.md) |
| 复算与续接 | [执行代码](../../Projects/small-model-moe/code/1213_qkv_interchange/README.md) · [本次会话的续接页](../../.research/memory/conversations/1212-表征分析-冻结语言模型的逐层表征与句内-kv-合并/continuation.md) |

## 同一个校名的两次预测

[原文与证据交换](attention-demand/school-evidence.svg) · [同一预测的两项梯度](attention-demand/school-gradients.svg) · [按读取线索和使用方式分组](attention-demand/school-nesting.svg)

图一的原文来自[语料清单](/data/250010109/MoE_Router/experiments/1212_representation_geometry/inputs/manifest.json)所列 DCLM 留出分片第 12 行。完整文章为《Final bell to toll for some Huntsville schools》。Qwen3 分词从零计，旧面板只留前 256 个词元，位置 535 来自完整原文。图二用假设概率演算。图三借用 Chu 等《Nested Sparsity for Scalable Pretraining and Continual Learning》第 5 节的分层假设。改写题与分组均未做模型测试。

三张图的 PNG 预览分别为[原文](attention-demand/school-evidence.png)、[梯度](attention-demand/school-gradients.png)和[分组](attention-demand/school-nesting.png)。

## 同一道作者题的两种顺序

[《1984》的作者是谁？](attention-demand/author-order.svg) · [PNG 预览](attention-demand/author-order.png) · [E01 统计口径](../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E01_uncentered_v1_measurement/summary.md)

Qwen3-8B-Base 第 28 层应用同一次低热度作者题的 QKV 更新。两次都问《1984》的作者。把《1984》的原文放在《Lucky》之后，首词元 George 的概率上升 4.0 个百分点。交换顺序后下降 1.0 个百分点。这是高热度留出集上的一个例子。低热度指维基百科页面访问量低。该图不能估计顺序效应在全体题目中的发生率。

按[题目原文](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/panel/panel.jsonl)的顺序和[公共题筛选记录](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/qwen8/common_selection.json)筛出 common_eval。核对分组后，取[逐题数组](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/qwen8/L28/step_per_query.npz)从零计的第 6、7 行。更新前取 `common_baseline`，更新后加上 `1e-04_0_raw_common`。对负的损失取自然指数，得到图中概率。这里只复算旧记录。

## 两部同名作品的作者

[图解《Darkness》](attention-demand/darkness.svg) · [PNG 预览](attention-demand/darkness.png) · [E01 的选题口径](../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E01_uncentered_v1_measurement/protocol.md)

[候选题原文](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/panel/panel.jsonl)第 159、207 行问的是同一句话。前者给出 1816 年的诗，后者给出 1985 年的短篇小说集。月访问量来自 PopQA 的主体热度字段，不能据此推算模型见过几次。两题原本各配一条别的作品，诗歌也未进入 [Qwen3-8B 最终公共留出集](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/qwen8/common_selection.json)。图中把两条放在一起并按年份提问，是新的对照设想。图上标注的是应答作者，未测试模型。

## 协作仓库更新

[small_model 两日成员进展与推送时间](2026-12-13_small_model_成员进展与推送时间.md) · [时间表 CSV](2026-12-13_small_model_成员进展与推送时间.csv)

### 尚老师的六层 U-Net 和按词停层

- [不同深度怎样解码](lishang-unet/unet-paths.svg) · [PNG 预览](lishang-unet/unet-paths.png)。沿第 2 层与第 6 层的返回路径，看同一个位置可融合哪些信息。
- [提前停层后，后文还能读什么](lishang-unet/stop-known.svg) · [PNG 预览](lishang-unet/stop-known.png)。用 [E03 柜子原题](E03/examples.json)演示第一句中 `orange` 的可见范围。第 2 层猜中和其他词位保留到第 6 层都是教学假设。

两图根据协作仓库 `ee4cca0` 的[逐层融合](../../Projects/small_model/users/LiShang/looped_layer/experiment1.py#L732)和[停层代码](../../Projects/small_model/users/LiShang/looped_layer/experiment1.py#L1023)重绘。[六层训练结果](../../Projects/small_model/users/LiShang/looped_layer/RESULTS_six_levels_final.md)与[新实验说明](../../Projects/small_model/users/LiShang/looped_layer/monitor_stop.html#L29)分开记录。

## 文件与校验

E03 的实验包单独保存。它包括题目、全部原始分片、计算代码、复核结果和阅读材料。权重保留在原模型目录。下文的 167 项只指前两轮旧包。

此前的临时下载目录已不可用。上方实验包由项目记录和[执行盘原始输出](/data/250010109/MoE_Router/experiments/1213_qkv_interchange/)重建。包中有两次实验的文档、图、代码、第二轮原题、原始输出和复核数据。模型权重及第一轮完整向量仍保留在原存储位置。

重建包共 167 个条目，37,498,431 字节，和上次记录相符。已通过 ZIP 完整性检查，并逐一比对归档文件和现存来源。旧包缺少整包哈希，无法确认压缩文件本身逐字节相同。新包和当天交付文件的校验值见 [SHA256SUMS](SHA256SUMS)。在本目录执行 `sha256sum -c SHA256SUMS` 可复核。

按[项目规则](../../AGENTS.md#persistent-deliverables)直接使用共享盘上的文件。ZIP、PDF、PNG 和 CSV 按仓库设置被 Git 忽略，单独克隆代码不会带上这些文件。
