# 循环 Transformer 的写入、读取与专家分工

[交互报告](index.html) 独立嵌入正文、架构图、公式、数据和检索控件。下载后可离线打开。点击文献题名或代码链接时需要联网。英文稿在第七节，图谱在第八节。手机阅读时横向滑动查看宽图或表。

## 文件

- [英文草稿](manuscript.md)、[LaTeX 正文](sections.tex) 与 [BibTeX](references.bib)。含摘要、引言、六节相关工作以及适用边界。英文稿引用 42 项，沿用中文总表的编号，故编号不连续。LaTeX 文件可纳入论文工程，需由宿主提供标题和参考文献样式。
- [文献对照表](literature.csv) 含全部 90 项工作的题名、链接、机制、最小对照。文献日期指首发时间。技术报告单列，预印本版本可能继续变化。
- [证据清单](evidence.csv) 给出内部记录相对位置或转写文件名及核验时哈希。持续更新的实验记录日后可能变化。为保护协作材料，包中不分发内部原文、权重和原训练日志。
- [训练数表](training.csv) 与 [坐标压缩数表](effects.csv) 是两张主结果图的抽取数据。原始统计的复算入口见报告末节。
- [架构总图](figures/v6.svg)、[V6 融合细图](figures/fusion.svg)、[深度缓存对照](figures/banks.svg)、[压缩轴对照](figures/semantic.svg)。figures 内含 109 对 SVG 与 2 倍 PNG。论文图名是 p 加 arXiv 编号去掉小数点，技术报告为 pMGVR。图是对论文机制的独立重绘。文字解释标出保留路径及省略内容。
- 生成源包括 review.txt、paper.txt、atlas.tsv、sources.json、style.css、controls.js、figures.py、build.py、extract.py。交互报告和查看配图无需重建。

## 在原 Research_System 仓库复核

从仓库根目录运行以下命令。本地证据和研究技能依赖仓库原路径。extract.py 仅用于重新抽取数表，build.py 根据数据、文字和图源重建正文与 SVG。PNG 使用 PaperDraw 另行渲染。check.cjs 检查展开后的全图和交互。

```bash
D=daily_research_reports/1219/loop_atlas
python -B "$D/extract.py"
python -B "$D/build.py"
node .agents/skills/visual-research-explanation/scripts/check-report.cjs "$PWD/$D/index.html"
NODE_PATH=/data/250010109/tools/markdown-pdf/node_modules node "$D/check.cjs"
python -B .agents/skills/visual-research-explanation/scripts/paperdraw.py screen --pixels 960 "$D/figures/fusion.svg"
```

本稿既有实证与待验证提案分列。论文草稿尚无完整方法、长训、效率实测和同模型交叉验证。LaTeX 片段和 BibTeX 已核对引用键，本次未编译排版。
