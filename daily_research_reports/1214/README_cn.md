# 科研图示

## 姓氏什么时候帮助检索

[三组 32 人名册示意图](doctor-retrieval.svg) · [PNG 预览](doctor-retrieval.png)

按[恒杰的 32 位置建模，第 2 节](../../Projects/small_model/users/YiDing/theory/materials/12-09-文档一：理想玩具世界中的Softmax竞争建模、理论证明与加速上限.pdf)和[本项目 E04 生成规则](../../Projects/small-model-moe/code/1211_natural_retrieval/data.py)绘制。三张名册分别展示唯一姓氏、参考姓氏干扰和两个条件联合筛选。位置为讲解安排。实际测量见 [E04 实验记录](../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E04_natural_retrieval/summary.md)。

## 把 V 调到最优，QK 至少要读多准？

[交互图](qk-v-threshold.html) · [SVG](qk-v-threshold.svg) · [PNG 预览](qk-v-threshold.png)

依据《共享与分离注意力的长尾学习效率》V5 第 3.2 至 4.1 节。每种正确位置权重下，给同色和异色两类题共用的标量 V 选择最优增益。两类各占一半。答案跟随证据的概率为 80% 时，单簇超额交叉熵要降到 0.010 nat，证据权重至少约为 79.49%。图为理论计算，不涉及训练。

## 学完新事实，旧题还答得对吗？

[混入通用文本的时机，交互图](long-tail-evidence/remix.html)可切换三种旧任务和九种后续任务。原题完全匹配率来自 [Chen 等，TMLR 2026，表 2](https://arxiv.org/html/2411.07175v3#S4.T2)。有混入的组增加了训练样本。

[旧事实和新事实的训练方式，SVG](long-tail-evidence/later-writes.svg) · [PNG 预览](long-tail-evidence/later-writes.png)。按 [O’Neill 等预印本第 3.3 节](https://arxiv.org/pdf/2607.11020v3#page=6)重绘。文中分别训练 24 条构造事实，再按相同顺序学习十条新事实。两图均为论文数据，未独立复现。

[同名作品的对照设计，SVG](long-tail-evidence/byron-control.svg) · [PNG 预览](long-tail-evidence/byron-control.png)。[旧书](https://library.torontomu.ca/asianheritage/authors/mukherjee/)取自 [E01 的两条同名记录](../1213/attention-demand/darkness.svg)之一。[拜伦诗集第四卷目录](https://www.gutenberg.org/cache/epub/20158/pg20158-images.html)列出同年出版的两首诗。两组都练习回答拜伦，只有一组的新诗与旧书同名。此图是实验提案，尚无模型测量。

## V 的学习率减半，什么时候更容易达标？

[交互图](v-step-single-batch.html) · [SVG](v-step-single-batch.svg) · [PNG 预览](v-step-single-batch.png)

按《共享与分离注意力的长尾学习效率》V5 第 3、4、7 节和附录手算。第 90 簇的真实一致概率为 73.11%。假定已读准位置，批量 8192，只计算本簇的 4 个样本。图中比较同样一次更新在两个起点下的效果。交互版可改变四次中答案跟随证据的次数。0.005 nat 是单簇单步的门槛。这里没有重跑训练。

## 高热度问答与公共预测的梯度重叠

[交互图](evidence-overlap/overlap.html) · [交换作者](evidence-overlap/books.svg) · [原题 PNG](evidence-overlap/books.png) · [四簇比较](evidence-overlap/bars.svg) · [分簇 PNG](evidence-overlap/bars.png)

[问题 08 的分块测量](../../research/small-model-moe/main/explore/1214_evidence_gradient/log.md)使用 E01 中的真实段落和受控改写。图示采用 Qwen3-8B-Base，默认第 28 层、联合 QKV、秩 8。每簇 20 个留出事实，双顺序。可切换到 8B 第 24 层或 0.6B 第 19 层，查看每个参数块和不同拟合秩。[数据与绘图](../../Projects/small-model-moe/code/1214_evidence_gradient/README.md)

## 共享注意力什么时候会拖慢长尾学习

[交付索引](meeting_report/v5/README.md) · [三页短版](meeting_report/v5/short.pdf) · [离线互动](meeting_report/v5/brief.html) · [带备注演示稿](meeting_report/v5/brief.pptx) · [完整 PDF](meeting_report/v5/brief.pdf) · [讲稿](meeting_report/v5/talk.md) · [推导](meeting_report/v5/methods.md) · [表格、题面和重生成](meeting_report/v5/data/README.md) · [文件校验](meeting_report/v5/SHA256SUMS) · [完整包](meeting_report/v5/attention-v5.zip)

按真实测量、代回 V5 与敏感性、中文合成检验的顺序组织。三页使用完整演示中的第 1、13、22 页。[研究问题](../../research/small-model-moe/main/problem_anchors/08_common_tail_attention_overlap/anchor_cn.md) · [本轮日志](../../research/small-model-moe/main/explore/1214_v5_bridge/log.md) · [代码入口](../../Projects/small-model-moe/code/1214_v5_bridge/README.md)

## 尚老师的六层 U-Net 能判断哪些词可以提前停下吗？

[Stop Known 逐词对照](lishang-ppu/stop-known.svg) · [PNG 预览](lishang-ppu/stop-known.png) · [Empty Place 与 Diffusion 逐层读数](lishang-ppu/distance.svg) · [PNG 预览](lishang-ppu/distance.png) · [看板指标](lishang-ppu/metrics.csv) · [同位置损失](lishang-ppu/paired.csv) · [重绘脚本](lishang-ppu/plot.py)

12 月 14 日北京时间 09:01 核对尚老师的 PPU 看板 `looped-layer`。取 `std6-unetmixtok-` 下的 `stop`、`place`、`diffuse` 和 `next`。指标保留各次验证读数及停层组和基线在第 22,001 至 23,000 步内的吞吐。停层组的损失按首卡各位置实际深度汇总，其余三组的损失按全部卡汇总。命中率和距离取首卡。双向填空只在被遮挡处计分。

逐词表按[原始记录方式](../../Projects/small_model/users/LiShang/looped_layer/experiment1.py#L2571)和相同步数核对。第 23,000 步比较停层组，第 29,000 步比较空位组。每次都与基线核对三段各 256 个词元的编号，保留目标也在窗口内的 255 个位置。表中序号从 0 开始。每行是对应位置预测下一词元的损失，单位为 nat。图一将目标概率按 exp(−损失) 还原。图二按[看板的距离分桶](../../Projects/small_model/users/LiShang/looped_layer/experiment1.py#L2662)展示两种任务。图中解读为阶段分析，实验仍在进行。

## 同一批问答，先平均梯度为什么会提高重叠率？

[同一刻度下的三种汇总](overlap-reading/same-questions.svg) · [PNG](overlap-reading/same-questions.png) · [矢量 PDF](overlap-reading/same-questions.pdf) · [逐检查点和参数块](overlap-reading/by-unit.csv) · [复算与制图](overlap-reading/plot.py)

[问题 08 的 E05 记录](../../research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E05_v5_bridge/detailed.md)与[原汇总表](meeting_report/v5/data/mean-vs-each.csv)。从原始梯度内积读回，固定各阶段相同题目、同一秩和关系权重。每个阶段各自拟合参照，增加同一事实的两个文档顺序先平均这一中间读数。图中只展示 A0 已训练 370 亿词元的第 7 层。逐题、按事实、按关系三行的分母分别是对单题、每个事实的两次呈现均值、每种关系的 40 题均值取梯度平方和后加权。属于对已测量数据的拆解，未训练新模型。

## 视觉表征如何帮助语言模型组合新知识？

[切换场景、算式和训练路线](embodied-reading/compare.html) · [整图与按物体读取](embodied-reading/caption.svg)（[PNG](embodied-reading/caption.png)） · [8 题组接触了哪些数据](embodied-reading/exposure.svg)（[PNG](embodied-reading/exposure.png)） · [数字顺序与加法](embodied-reading/order.svg)（[PNG](embodied-reading/order.png)）

根据 12 月 11 日组会问题，按 EmbodiedAI-V2 的 `ad86512f` 版本绘制。[场景描述实验](../../Projects/EmbodiedAI-V2/users/zyxu/codex/artifacts/2026-12-07-synthetic-pattern-language/FINAL_REPORT_ZH.md#L93)中的六个例子按原文重画，比例来自[完整 500 张测试图的汇总](../../Projects/EmbodiedAI-V2/users/zyxu/codex/artifacts/2026-12-07-synthetic-pattern-language/bias_cases/bias_summary.json)。[加法实验](../../Projects/EmbodiedAI-V2/users/zyxu/grounded_language_diffusion/index.html)的题目用途按[划分](../../Projects/EmbodiedAI-V2/users/zyxu/grounded_language_diffusion/code/run_grounded_arithmetic_diffusion.py#L58)、[计数样本](../../Projects/EmbodiedAI-V2/users/zyxu/grounded_language_diffusion/code/exp10_mmdit_untied_full_curves.py#L99)和[训练分支](../../Projects/EmbodiedAI-V2/users/zyxu/grounded_language_diffusion/code/exp12_full_story_data.py#L310)还原。数字坐标与成绩取自[报告数据](../../Projects/EmbodiedAI-V2/users/zyxu/grounded_language_diffusion/storyline_data.js)。自蒸馏训练接触了测验题面，未使用其真实答案。三图均为合成实验共读，未另行训练。

## 注意力拆分的组会收束与 SGD 口径

[主讲三页](meeting_report/sgd/one-minute.pdf) · [主讲与备查八页](meeting_report/sgd/meeting.pdf) · [演讲者备注](meeting_report/sgd/meeting.pptx) · [发言与追问](meeting_report/sgd/notes.md) · [公式和口径](meeting_report/sgd/evidence.md) · [资料包](meeting_report/sgd/sgd-meeting.zip)

[组会图示和独立图文件校验](meeting_report/sgd/SHA256SUMS) · [批梯度重叠](meeting_report/sgd/E06-batch.csv) · [名册达标题数](meeting_report/sgd/E07-budget.csv) · [14 档误差标准](meeting_report/sgd/E08-sensitivity.csv) · [分块参数量](meeting_report/sgd/block-parameters.csv) · [既有输入哈希](meeting_report/sgd/inputs.sha256)

在[同一问题的当日日志](../../research/small-model-moe/main/explore/1214_v5_bridge/log.md)基础上只读复算。A0 的单题位置比例与 Qwen3-0.6B 起点的批更新比例分开说明。E08 换用实际复制参考代理，重新配对已有轨迹。图形数据见[读回](../../Projects/small-model-moe/code/1214_sgd_readout/readback.py)、[检查](../../Projects/small-model-moe/code/1214_sgd_readout/verify.py)、[绘图](../../Projects/small-model-moe/code/1214_sgd_readout/figures.py)。

## 已有单项能力能否帮助低频组合

[交互名册](compositional-routing/index.html) · [同表换条件图](compositional-routing/roster.svg) · [题面](compositional-routing/questions.jsonl) · [逐题审核键](compositional-routing/audit.jsonl)

6 张合成表各出 10 道原题。换问法和换行序后共 180 条。图中展示标准答案，尚未训练模型。[问题 11](../../research/small-model-moe/main/problem_anchors/11_compositional_routing/anchor_cn.md) · [四组对照待审方案](../../research/small-model-moe/main/experiments/11_compositional_routing/E01_roster_routing/protocol.md) · [生成与复核](../../Projects/small-model-moe/code/1214_compositional_routing/README.md)
