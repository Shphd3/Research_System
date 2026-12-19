# Attention 与专家分工

从 index.html 进入中文离线图册，点“切换架构”即可并排比较。paper_figures.pdf 合集按阅读顺序排列。单张英文图在 figures 中，可选可编辑 SVG、嵌入字体的矢量 PDF 或 300 DPI PNG。建议在双栏论文通栏使用。variants 按实验编号分目录，包含逐配置的解码示意图。重复图表示主要路径相同，均衡、学习率、头宽或前端等差别请查看图册和 architectures.json。

## 读图

- 13 对照 fine_aux 与 qk_add。两条路线都从词和位置取 V，都把粗语境通过残差带到路由器。图中 C 是第一层完成块经过所有粗层后的对应状态。
- 01 是 N1 的 std_l，亦为 N2 的 lex_aux。02 到 04 拆解信息来源与路由。10 单独展示 U3 专家前置的实验。06 比较计算深度。各图省略重复的归一化等计算，符号定义见页面。
- 07、12 是已训练的真实语言开发集对照。每个模型以 16,777,216 个目标训练。N1 一个种子，N2 两个种子。使用同一开发集的 1,048,576 个预测位置。蓝点为相对标准模型的改善，灰点为参照。横轴列间尺度不同。
- 11 是实际合成样本。09 的复习量是旧阶段的抽样数。05 是 sample16 修正，08 显示 6 个开发世界的效果与限制。案例不证明专家已形成可独立解释的功能簇。

## 证据与复现

language.csv 收集 N1 与 N2 各模型的均值、分母和逐种子数据。synthetic.csv 使用 0 至 1 之间的正确率，H_auc_held 为高曝光父规则对应的新方案未教组合在 8 个检查点的均值。H_late_tail_held 和 H_late_tail_flip 为训练后未教组合及例外，min_retained 取两次换位更低的旧规则得分。recalculated_percent.csv 单位为百分数，列出直接从预测重算的样本。example.csv 是图 11 的输入和输出。实验细节可查 research/small-model-moe/main/explore/1217_unet_moe/log.md。

独立阅读只需要 HTML。重建需要原工作区数据与字体。将脚本放在同一目录，依次执行 python -B build.py、node render.cjs、node book.cjs、python -B pack.py。构建脚本从原始工作区读取数据，不启动训练。导出基于 Chrome，中文 Noto Sans CJK SC 与英文 DejaVu Sans 使用字体子集。仓库内技能 visual-research-explanation 负责图形与数据核查，亦参考 [Scientific Figures](https://github.com/rhowardstone/Claude-Code-Scientist/blob/main/.claude/skills/scientific-figures/SKILL.md) 的导出建议。

