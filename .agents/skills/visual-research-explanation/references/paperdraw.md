# 用 PaperDraw 画清关键对照

## 日常绘图

1. 先说读者要看清什么。核对原文、代码或实测数据。默认只画一版。架构图让人能沿一个输入找到改变的那一步。结果图要看得清基线、个体差异和不确定性。沿用[实验证据规范](../../experiment-card-writer/references/visual_evidence_contract.md)。
2. 图内统一用简洁、正式的英文，保留真实变量名和单位。按[共享规范](../../../../docs/report_writing.md#publication-ready-svg-figures)选色。先对齐同类量，再用颜色突出关键差别。给标题和主图留出空间。把长句移到图外，中文说明先看哪里、能得出什么结论。
3. 保存带 viewBox 的独立 SVG。用 `screen` 在旁边生成两倍分辨率的 PNG。按对话中的实际显示宽度读图，检查字号、重叠、英文措辞和颜色对比。沿箭头追踪一次计算，或从原数据复算关键值和反例。交付预览、可编辑源图和必要的数据入口。

从 Research_System 根目录执行。屏幕预览只用本地字体和浏览器，不生成 PDF。默认阅读宽度为 1080 像素，可用 `--pixels` 调整。脚本能发现 SVG 文字中的汉字和越界标签。转成路径的文字、内嵌图片和交互状态仍需目视检查。

```bash
PD=.agents/skills/visual-research-explanation/scripts/paperdraw.py
python "$PD" screen a/figure.svg
```

## 需要比较方案时

按需查看上游 `kinds/first-figure/guide.md`、`kinds/experiment/guide.md`、`kinds/table/guide.md` 或 `kinds/appendix/guide.md`。原版论文首图探索可试四种构图，正文实验图可试两种。改变读图路径，例如逐项配对与整体分布，用相同数据核对各版。允许独立并行出稿时，各绘图者只看同一组原始依据与作者要求，分目录出图。

```bash
python "$PD" screen b/figure.svg
python "$PD" compare choices.png a/figure.png b/figure.png --columns 1
```

指出各版最容易看清和最容易误读的地方。作者要求选稿时，等其明确选择后只改选中版本。要求直接定稿时自行选优。按需用上游 `roles/proofreader.md` 对照原文和图注复核科学含义。

## 仅当明确要求 PDF、论文排版或印刷校对

用实际栏宽，单位为 PDF 点，每英寸 72 点。下面的 468 点仅为示例。用单独目录，避免覆盖屏幕预览。

```bash
python "$PD" render print/figure.svg --width 468
python "$PD" check print/figure.pdf --width 468
python "$PD" pages manuscript.pdf proof.png 2 5
```

`render` 接受已审阅的静态 SVG 或自包含印刷 HTML，生成同名 PDF、PNG。宽度、多页、字体或文字碰撞等检查失败时保留旧文件，修正后重跑。Matplotlib 可用上游 `scripts/figkit.py`，已有 PDF 用 `check`。只有要求写入论文时才改 LaTeX，编译后用 `pages` 复核指定页，页码从 1 开始。

## 本地运行环境

`python "$PD" path` 显示[上游固定版本](https://github.com/xzx34/PaperDraw/tree/5de7daa9ecdf3330607050f0fb92587243514d58)源码、字体和许可所在目录。迁移到空环境时先运行 `python "$PD" setup` 下载源码与隔离的 Python 依赖。复用 Research_System 的 Node、puppeteer-core 和 Chrome，可用 `CHROME` 和 `PAPERDRAW_HOME` 指定路径。用 `python "$PD" doctor` 检查环境。常规出图在本机完成。未配置上游模型接口，不调用 `round.py`、`ask.py` 或上传稿件与数据。
