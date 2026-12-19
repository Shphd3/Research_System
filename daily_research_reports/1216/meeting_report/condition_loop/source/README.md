# 图、演示和核对程序

这份目录只用于还原组会材料。读者可以直接打开 [离线页](../index.html)、[单页讲义](../brief.pdf) 或 [投影版](../meeting.pdf)。主页面不访问网络，不加载远程字体。点击“SVG”“CSV”可取对应图或作图值。独立文件的内部数据按钮在支持 DecompressionStream 的浏览器中直接解压，旧浏览器保存为 gzip。

## 1. 数字从哪里来

- [来源清单](../data/lineage.csv) 为每张复制表注明原始分析路径和 SHA256。表名中的 dev 指开发样本。主结果来自独立确认。终点失准四例是按已知异常选出的事后复核。原始模型、数据生成和每个世界的权重另存放在研究项目的执行盘。
- [图形计算](plots.py) 只读目录内的 CSV 和 JSON。它先按同一世界处理，再跨世界汇总。每张图的同名 CSV 对应实际画出的点。`condition` 是横轴位置或该行对照，`world` 是独立世界。曲线记录分时点数值。
- [图形排版](paper.py) 输出矢量文本和几何对象。[渲染检查](render.cjs) 核对文字边界，再由 [打印输出](print_art.py) 生成 7.5 英寸的矢量 PDF 和 300 dpi PNG。图中的黑点或浅色点按图例代表世界、均值或单独序列。
- [合并离线读本](assemble.py) 读取三份 Markdown、实测案例和图。使用 [页面样式](meeting.html) 与 [交互程序](meeting.js)。[投影页](present.cjs) 从 [讲稿条目](../deck.json)、实测表和原始 SVG 生成独立矢量 PDF，样式见 [样式表](present.css)。示例开关只查表，不调用模型。
- [离线核验](report_audit.py) 独立重画并逐项比较图和数值、检查结论与配图、正文链接、图像大小、嵌入数据和来源哈希。[交互核验](check_meeting.cjs) 在禁网桌面和手机视口切换问题、读取轮次、位置处理、学习规则与训练时点。[投影版核验](deck_check.py) 逐页检查字体和矢量对象。[单页排版](handout.cjs) 和 [A3 输出](handout.py) 复用四幅实测图，另查字体和矢量内容。

## 2. 如何复核

以下命令以解压后的 condition_loop 目录为起点。只读复核不需要模型文件。计算使用 Python 3、NumPy、pandas、Python Markdown。样式和打印复核另需 Node、puppeteer-core、Chromium、Noto Sans CJK、Pillow 与 PyMuPDF。CHROME_ROOT 指向有 chrome 和 node_modules 的目录。不同读者的字体、渲染器与数值库版本可能使重新生成的文件散列不同。

```bash
sha256sum --check --quiet SHA256SUMS
python source/report_audit.py .
```

## 3. 从相同数据重新生成

下列操作在解压副本内重新写入图和读本。原始校验值针对首次交付。若只想核对，使用上一节的两项即可。

```bash
python source/plots.py .
node source/render.cjs figures qa-figures
python source/print_art.py figures qa-figures
python source/assemble.py .
node source/check_meeting.cjs index.html qa-reader --final
node source/handout.cjs . qa-sheet
python source/handout.py . qa-sheet
node source/present.cjs . qa-deck
python source/deck_check.py . qa-deck
```

本地项目完整入口为 `Projects/small-model-moe/code/1216_condition_loop/`。实际训练以各次运行保存的代码快照为准。这里没有复制模型和原始训练流。
