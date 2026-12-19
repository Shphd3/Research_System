# 研究材料 · 1217

## 长尾学习与预测功能拆分

- [同一份记忆怎样回答两个问题](causal_experts/case.html)。交互切换问题、路由比例与记忆，比较 8 个世界的 [逐世界答案](causal_experts/case_worlds.csv) 和 [样本概率](causal_experts/case_predictions.json)。[预览](causal_experts/case_view.png)。
- [问题](../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_13_causal_experts_anchor.md) · [实验登记与结果](../../research/small-model-moe/main/explore/1216_causal_experts/log.md) · [模型与测量](../../Projects/small-model-moe/code/1216_causal_experts/README.md)


## 可离线复算的英文模型

下面四个包各含一枚真实训练权重、分词器、CPU 推理、示例输出和校验和，不含语料与优化器。均使用 52,650,496 个训练目标。不同阶段、不同种子，不能用四个包的单句输出作训练优劣对照。

- [高维条件读出](causal_experts/feature_readout.zip) · [用法](causal_experts/feature_readout/README.md) · [移植增益的实测值](causal_experts/feature_readout/feature_example.json)。R15 中完整保存的 2771 号模型。改换读出增益或原来四个门，分别看概率。此包没有分组 FFN。
- [四种条件变换](causal_experts/four_operators.zip) · [用法](causal_experts/four_operators/README.md)。R13b，提供强制变换和固定总权重的比较。
- [四组文档记忆](causal_experts/document_memory.zip) · [用法](causal_experts/document_memory/README.md)。R12，四组同维调节。
- [只加回读](causal_experts/next_word.zip) · [用法](causal_experts/next_word/README.md)。R8，输出词表与前缀回读分量。

## 路由坐标的真实效果

- [四个特征能修复多少路由错误](causal_experts/sae_repair.html) · [预览图](causal_experts/sae_view.png) · [图表和例句](causal_experts/sae_repair.json)
- [恢复率](causal_experts/sae_scores.csv) · [同位置配对差](causal_experts/sae_pairs.csv) · [精度影响](causal_experts/sae_errors.csv) · [同精度复算](causal_experts/sae_sensitivity.csv)

## 少问怎样继承同一规则

[切换两个开发世界的 768 对题](causal_experts/nested.html) · [整页预览](causal_experts/nested_view.png) · [输入、路由、对数优势与预测](causal_experts/nested_cases.json)。S41、S42 与 A9 训练后干预。每组有一个常见和三个少见问法。选择同胞路由后查看两件工具对调时答案怎样变化。

- [合成问答中的路由干预，离线实算](causal_experts/playground.html) · W101 Nested，S42.4 的 547,895 个参数。可修改职业、工具、问法，替换或关断读出。无需联网。

## 真实英语的读出互换

[互换八个槽的读取比例](causal_experts/english.html) · [六对案例](causal_experts/english_cases.json) · [分组与置信区间](causal_experts/english_summary.csv) · [预览](causal_experts/english_view.png)。开发分析 A16。两枚冻结小模型，每段最多 256 个预测位置。可选择互换幅度和是否控制打分强度，保留相反结果。

- [解释路由和改善路由之间还有多远](causal_experts/read_evidence.html) 可以在 12 个原始英文位置切换动作，查看 SAE 给各槽打分的贡献、两枚模型的整体收益与修复区间。[实测数据](causal_experts/read_evidence.json)和[预览图](causal_experts/read_evidence.png)。

## 两路记忆的计算与合并

[离线交互图](parallel_readout/index.html) · [矢量 PDF](parallel_readout/readout.pdf) · [SVG](parallel_readout/readout.svg) · [300 DPI PNG](parallel_readout/readout.png)。图 A 为 S68 与 F23 的 add 设计。图 C 仅报告旧版 S62 的 A25 干预。

## 协作开发

- [当前安装包](collaborative-coding.zip) · [旧版 v4](astra-neon-sol-v4.zip) · [分工和使用说明](../../../codex_skills/collaborative-coding/SKILL.md) · [交接与验收协议](../../../codex_skills/collaborative-coding/references/handoff.md)
- [Neon 原任务](../../.research/runtime/collaborative-coding/AN-29F764E560/handoff.md) · [Sol 接手和返工](../../.research/runtime/collaborative-coding/AN-0AAF0AAC10/handoff.md) · [同一对话的第二个任务](../../.research/runtime/collaborative-coding/AN-C54AB27004/handoff.md)
- 用 `$collaborative-coding` 按研究主题复用执行对话。Neon 优先，Sol 接管，Astra 审查和验收。第二个任务模拟 App 离线并真实调用 Sol。安装包仅含规则、程序、测试和许可，不含会话或凭据。
- 当前包的 SHA-256 为 `c377c64951cbcdffe78bbb5eb9cb6f3c115dce5f4b2dc836927e290759243f1c`。旧版 v4 的 SHA-256 为 `a92c1b29e4f82389b2ac55ab98792ec8b3bce225a9f00a53eb5317c9460a3b6a`。

## 长尾学习的理论与机制

[材料索引](dingyi-reading/index.md)已核对首批 8 份会议稿，另列第 1 至 11 次讨论的候选底稿、理论原文和实验依据。

[同一张表的四种读法](dingyi-reading/c1.html)切换 V5 C1 的匿名提示和七个实测阶段，比较共享 QK 与可学门控。另附[实测预览](dingyi-reading/c1.png)和[矢量图](dingyi-reading/c1.svg)。

[一道题怎样生成和计分](dingyi-reading/setting.html)可切换 16 种原色与两种训练历史。另附[例题预览](dingyi-reading/setting.png)和[矢量图](dingyi-reading/setting.svg)。

[旧规则、例外和门控](dingyi-reading/routing.html)可切换原题和六个合成世界。另附[预览](dingyi-reading/routing.png)、[矢量图](dingyi-reading/routing.svg)和[配对计数](dingyi-reading/routing.csv)。

## Attention 与专家分工的架构对照

[离线图册](attention_atlas/index.html)可并排查看 273 个配置的解码路径和开发集指标。[13 张英文图合集](attention_atlas/paper_figures.pdf)从 [N2 主图](attention_atlas/13_context.svg)开始。[完整图包](attention_atlas/attention_atlas.zip)含可编辑 SVG、矢量 PDF、300 DPI PNG、逐配置图、数值与生成脚本。[口径与复现](attention_atlas/README.md)说明对照范围。真实英语 N1、N2 与合成任务分别计分。

## 容量盘点

- [先看处理状态和恢复入口](storage_review/STATUS.md) · [三批已归档及去重明细](storage_review/archived_13456.csv) · [尚需保留的待核项](storage_review/still_keep.csv)。已处理的 13,456 项不要重复删除。目标路径净减 371.966 GB。保留所有链接和标记。
- [原始归档输入包](storage_review/inventory.zip) · [原始说明](storage_review/README.md) · [原分组](storage_review/groups.csv)。[首批](storage_review/B_priority.csv) · [第二批中途档](storage_review/01_new_midpoints.csv) · [重复文档](storage_review/02_documents.csv) · [工程权重](storage_review/03_test_weights.csv) · [第三批增量](storage_review/new_checks.csv)均为历史记录。[更早四轮回执](storage_review/earlier_completed.csv)另计。

## 逐层 MoE 的损失与长尾学习

- [打开离线图表，切换三个训练种子](moe_loss_review/index.html)。包含真实语言模型与合成换色任务的损失，以及 U51 的 [旧规则双对率](moe_loss_review/u51_pairs.csv)。
- 真实语料曲线　[预览](moe_loss_review/language_view.png) · [PDF](moe_loss_review/language.pdf) · [SVG](moe_loss_review/language.svg) · [PNG](moe_loss_review/language.png) · [逐步交叉熵](moe_loss_review/train_ce.csv) · [开发集](moe_loss_review/dev.csv)
- 合成任务曲线　[预览](moe_loss_review/synthetic_view.png) · [PDF](moe_loss_review/synthetic.pdf) · [SVG](moe_loss_review/synthetic.svg) · [PNG](moe_loss_review/synthetic.png) · [按世界和方向的损失](moe_loss_review/synthetic.csv)

## 末层跨层查询与按头分配位置编码

- [中英架构图和三个种子实测切换](moe_head_flow/index.html) 比较逐层 MoE 与 N10p 的 ph_heads。数据为 DCLM 开发集。
- 中文图　[预览](moe_head_flow/zh_view.png) · [PDF](moe_head_flow/zh.pdf) · [SVG](moe_head_flow/zh.svg) · [300 DPI PNG](moe_head_flow/zh.png)
- 英文图　[预览](moe_head_flow/model_view.png) · [PDF](moe_head_flow/model.pdf) · [SVG](moe_head_flow/model.svg) · [300 DPI PNG](moe_head_flow/model.png)

## 双来源查询与逐层 MoE

[中英文论文图和图注](ph_heads_paper/README.md) · [离线交互](ph_heads_paper/index.html) · [中文 PDF](ph_heads_paper/zh.pdf) · [English PDF](ph_heads_paper/en.pdf)

## A13p 与历史 A0 的数据效率

- [第 1,000 步对照及 SAE 功能簇实例](a13p_efficiency/index.html) · [曲线预览](a13p_efficiency/loss_view.png) · [矢量 PDF](a13p_efficiency/loss.pdf) · [SVG](a13p_efficiency/loss.svg) · [300 DPI PNG](a13p_efficiency/loss.png)
- [逐步训练 NLL](a13p_efficiency/tokens.csv) · [等训练损失的有效词元用量](a13p_efficiency/efficiency.csv) · [小模型 2841 与字典 61 的分组和回归系数](a13p_efficiency/sae_2841_61.csv)

## 科研作图与 Skill 样图

- [打开样图库](figure_gallery/index.html)。离线切换 N9w 总体、逐主题和独立的 N10p 架构示例。三张公开仓库原图按需联网查看。
- N9w 总体比较　[预览](figure_gallery/n9w.png) · [可编辑 SVG](figure_gallery/n9w.svg) · [PDF](figure_gallery/n9w.pdf)
- N9w 逐主题　[预览](figure_gallery/topics.png) · [可编辑 SVG](figure_gallery/topics.svg) · [PDF](figure_gallery/topics.pdf)
- [两行原始配对数据](figure_gallery/n9w.csv) · [绘图代码](figure_gallery/build.py) · [样图库源码](figure_gallery/gallery.py) · [实验记录](../../research/small-model-moe/main/explore/1217_unet_moe/log.md#L835)

## 学过的预测能否帮上新题

[离线组会网页](meeting_report/moe/index.html) · [一分钟讲稿和各组读数](meeting_report/moe/README.md) · [相关论文与贡献边界](meeting_report/moe/related.md)。可切换查看[真实特征和专家](meeting_report/moe/index.html#observed)、[固定新题的四个世界](meeting_report/moe/index.html#synthetic)与[替换中间预测](meeting_report/moe/index.html#frozen)。图表数据、脚本及各自来源在讲稿中。

## 末层注意力、长尾学习和 V5 的理论边界

- [离线图解与两天的实验脉络](attn_reading/index.html) · [中英文论文图与证据包](attn_reading/attention_figures.zip) · [英文图注](attn_reading/captions.md) · [按种子的评估损失](attn_reading/model_means.csv) · [配对差与区间](attn_reading/paired_nll.csv)
- 图 1　A0 与 A13p 的末层读取
  - 中文　[预览](attn_reading/attn_zh_view.png) · [SVG](attn_reading/attn_zh.svg) · [PDF](attn_reading/attn_zh.pdf) · [300 DPI PNG](attn_reading/attn_zh.png)
  - 英文　[预览](attn_reading/attn_en_view.png) · [SVG](attn_reading/attn_en.svg) · [PDF](attn_reading/attn_en.pdf) · [300 DPI PNG](attn_reading/attn_en.png)
- 图 2　头内通道与头间旋转
  - 中文　[预览](attn_reading/heads_zh_view.png) · [SVG](attn_reading/heads_zh.svg) · [PDF](attn_reading/heads_zh.pdf) · [300 DPI PNG](attn_reading/heads_zh.png)
  - 英文　[预览](attn_reading/heads_en_view.png) · [SVG](attn_reading/heads_en.svg) · [PDF](attn_reading/heads_en.pdf) · [300 DPI PNG](attn_reading/heads_en.png)
- 图 3　逐项消融与直接对照
  - 中文　[预览](attn_reading/results_zh_view.png) · [SVG](attn_reading/results_zh.svg) · [PDF](attn_reading/results_zh.pdf) · [300 DPI PNG](attn_reading/results_zh.png)
  - 英文　[预览](attn_reading/results_en_view.png) · [SVG](attn_reading/results_en.svg) · [PDF](attn_reading/results_en.pdf) · [300 DPI PNG](attn_reading/results_en.png)

## A13p 与历史 A0 的跨层读取和训练损失

[离线图解](a13_explain/index.html) · [原始曲线](a13_explain/loss.csv) · [生成脚本](a13_explain/build.py)

- 逐层架构　[svg](a13_explain/layers.svg) · [pdf](a13_explain/layers.pdf) · [png](a13_explain/layers.png)
- 训练损失　[svg](a13_explain/loss.svg) · [pdf](a13_explain/loss.pdf) · [png](a13_explain/loss.png)
- 收益分解　[svg](a13_explain/evidence.svg) · [pdf](a13_explain/evidence.pdf) · [png](a13_explain/evidence.png)

从仓库根目录运行 `python -B daily_research_reports/1217/a13_explain/build.py`。逐图执行 `python -B .agents/skills/visual-research-explanation/scripts/paperdraw.py render daily_research_reports/1217/a13_explain/layers.svg --width 510`，另两张替换文件名。

## N9w 英文科研图　低频词损失更低，迁移收益也更大吗？

先看 [B 图](paperdraw/b/figure.png) 的零线。低曝光条件下，9 个主题的低频首见词损失都更低。换入相关文本后，只有 4 个主题的损失降幅更大，平均差的配对区间跨零。要核对具体主题，请看 [A 图](paperdraw/a/figure.png)。

[两版对比](paperdraw/choices.png) · [B 图 SVG](paperdraw/b/figure.svg) · [A 图 SVG](paperdraw/a/figure.svg) · [配对数据](figure_gallery/n9w.csv) · [绘图脚本](paperdraw/draw.py) · [PaperDraw 用法](../../.agents/skills/visual-research-explanation/references/paperdraw.md)

在仓库根目录运行 `python -B daily_research_reports/1217/paperdraw/draw.py` 可重建两图和对比预览。

## 普通 MoE 与跨层 MoE 的数据流

[英文架构图](moe_read_paths/moe.png) · [可编辑 SVG](moe_read_paths/moe.svg) · [交互对照](moe_read_paths/index.html) · [实测配对差](moe_read_paths/evidence.csv) · [重建脚本](moe_read_paths/draw.py)

N8e 的 `rg_native` 与 `h_stack_fg` 对照。看右图两条长线，再在网页中分别切换 V 的来源、首层窗口、末层位置旋转、查询分半。两边沿用相同的 Top-2 路由规则。[模型配置](../../Projects/small-model-moe/code/1217_unet_moe/recipes/n8e.json) · [前向计算](../../Projects/small-model-moe/code/1217_unet_moe/per_layer.py) · [每头分半](../../Projects/small-model-moe/code/1217_unet_moe/joint_query.py) · [原始比较](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/eval_n8/contrasts.csv)

在仓库根目录运行 `python -B daily_research_reports/1217/moe_read_paths/draw.py` 重建。

## A13p 末层的 RoPE 留在哪些头上

[五层示意](a13_rope/moe_5.png) · [真实八层](a13_rope/moe_8.png) · [切换深度](a13_rope/index.html) · [五层 SVG](a13_rope/moe_5.svg) · [八层 SVG](a13_rope/moe_8.svg) · [绘图脚本](a13_rope/draw.py)

五层图压缩中间重复层。按 [A13p 训练记录](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/a13p/results/train/source.json) 和发布时的 [跨层读取](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/a13p/release/a0_bridge.py) 与 [分头旋转](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/a13p/release/ph_gqa.py) 作图。运行 `python -B daily_research_reports/1217/a13_rope/draw.py` 重建。

## A13p 与历史 A0 在相同验证损失下的数据效率

[切换比较口径](a13p_matched_1b/index.html) · [效率曲线](a13p_matched_1b/efficiency.png) · [固定 A0 的 10 亿目标](a13p_matched_1b/target.png) · [效率 SVG](a13p_matched_1b/efficiency.svg) · [交点 SVG](a13p_matched_1b/target.svg) · [实测与插值数据](a13p_matched_1b/values.csv)

[5 亿与 10 亿配对结果](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/a13p_hist/summary.csv)和[中间点](../../research/small-model-moe/main/explore/1217_unet_moe/representation_transfer.md)采用同一批验证序列。趋势图额外复用[历史 A0 的 30 亿记录](/data/250010109/MoE_Router/experiments/1118_narrow_expert_train/runs/A0/reference/eval_011446.json)，按相同首见掩码重新汇总。最后三处倍数对插值方法敏感。固定 A0 的 10 亿目标时，只需在相邻的两个 A13p 观测点之间估计。
