# 局部与全前缀查询如何共同检索同一位置

**N10e 的 `ph_heads` 在末层每个头内拼接两半查询。** 第 1 层读最近 16 个位置，第 2 层读完整前缀。第 3 层把两层的表示合成一个查询，与同一候选的键匹配，再按一个注意力分布读取值。三层都保留 256 个位置。

[单文件离线图解](index.html)　·　[配置和前向核对](forward-audit.json)　·　[研究问题](../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_14_unet_moe_anchor.md)　·　[实验记录](../../../research/small-model-moe/main/explore/1217_unet_moe/log.md)

| 用途 | 中文 | English |
|---|---|---|
| 论文双栏矢量图，按 178 mm 设计 | [PDF](zh.pdf) | [PDF](en.pdf) |
| 可编辑矢量图，内嵌字体子集 | [SVG](zh.svg) | [SVG](en.svg) |
| 打印用 300 dpi，2102 × 1432 | [PNG](zh.png) | [PNG](en.png) |
| 组会预览，1600 × 1090 | [PNG](zh_view.png) | [PNG](en_view.png) |

![三层因果 MoE 的两条跨层短路、末层查询和逐词路由](zh.svg)

## 可用图注

**中文。** 双来源查询的三层因果 MoE。**a** 第一层使用包含当前位置的 16 词元因果窗口。第二、三层可读取完整前缀。每层分别加回注意力与专家输出。**b** 末层各头将局部状态 F 和全前缀状态 G 各投影为 32 维，再拼接为 64 维查询。键取自 G，值取自输入嵌入 E。两个头对查询、键应用 RoPE，另两个头保留投影坐标。每头对同一查询的所有可见位置做一次 softmax。**c** 各层独立的路由器在每个位置选出四个 FFN 专家中的两个。图示的专家 1、3 是选中组合的示例。

**English.** Three-layer causal MoE with dual-source queries. **a** Layer 1 attends to a causal window of 16 tokens including the current token. Layers 2 and 3 attend to the full prefix. Attention and MoE outputs have separate residual connections. **b** Each final-layer head concatenates two 32-dimensional projections of local states F and full-prefix states G. Keys come from G and values from input embeddings E. Two heads apply RoPE to queries and keys. Two leave them unrotated. Each head normalizes scores once across visible keys per query. **c** A separate router in each layer selects two of four FFN experts at every position. Experts 1 and 3 illustrate one possible selection.

## 读图边界

- 图中省略批次。E、F、G 都是 256 个位置 × 256 维。前两层的四个头全部使用 RoPE。第三层的四种输入投影共用一组注意力前 RMSNorm 参数，投影矩阵各自独立。每层都有新的路由器及专家参数。输入嵌入与词表投影独立。
- 对位置 20 的查询，第 4 位在首层窗口外，但在后两层可见。第 4 位的键和第 4 位的值来自不同层。查询的两个 32 维分量分别与同一把键的相应分量相乘。两项的和除以 8，得到该位置的单个分数。网页中的三位置、两线索比较是数学算例。[算例数据](illustrative_scores.csv)给出前缀半分数的全部 101 种倍数和对应权重。
- 四个专家前向都被计算，Top-2 只让两项参与加权。每个专家由两次线性变换和中间的 GELU 构成。训练使用权重 0.01 的层平均负载均衡辅助项。模型共 6,558,464 个可训练参数。
- 这是 6.56M 参数训练版本的结构示意。尺度对应直接读取范围，整个序列没有下采样。F 与 G 是模型中的激活来源。仅凭来源不能断言已经分离公共与长尾特征，也不能据此判断相对 A0 的效果。与[上一张对照图](../moe_head_flow/index.html)相比，这张图展开了双残差、逐词路由和两种不同的归一化范围。

## 复核与再生成

训练时使用的[实际配置](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n10e/results/train/2841_base_02_ph_heads/config.json)与[发布配方](../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n10e.json)一致。按运行时[冻结代码](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n10e/release/)核查[逐层计算](../../../Projects/small-model-moe/code/1217_unet_moe/per_layer.py)、[每头拼接顺序](../../../Projects/small-model-moe/code/1217_unet_moe/joint_query.py)、[位置变换](../../../Projects/small-model-moe/code/1217_unet_moe/phase_layout.py)与[归一化和投影](../../../Projects/small-model-moe/code/1217_unet_moe/pyramid.py)。对应源文件的 SHA-256 保存在前向核对文件中。

[独立核对程序](audit.py)只在 CPU 上初始化模型，以合成编号计算双精度前向。按图重新计算三个层的注意力、取值、路由、专家混合、负载项与全词表输出，与原实现的最大绝对差是 7.11 × 10⁻¹⁵。更换第 21 至第 256 位后，前 20 位输出逐项一致。此检查验证结构和运算，不测准确率。

[图源](build.py)　·　[PDF、PNG 输出](render.cjs)　·　[网页源](companion.py)　·　[离线验收程序](verify.cjs)　·　[印刷检查](print-audit.json)　·　[交互检查](verification.json)　·　[宽屏](browser-check-1120.png)　·　[窄屏](browser-check-390.png)

本机以 Python、PyTorch、fontTools、Matplotlib、Pillow 和 Node 22 的 Puppeteer 运行。字体采用 DejaVu Sans 与 Noto Sans CJK SC 的内嵌子集，正文和公式也随页面离线加载。汉字子集用 FreeType 加粗并重命名。PDF 实测宽 178.14 mm，包含可搜索的嵌入式字体，无位图和 Type 3 字体。以设计宽度计最小字号为 7.06 pt。

```bash
cd /data/250010109/Research_System
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
p=daily_research_reports/1217/ph_heads_paper
python "$p/audit.py"
python "$p/build.py"
node "$p/render.cjs"
python "$p/companion.py"
node .agents/skills/visual-research-explanation/scripts/check-report.cjs "$p/index.html" "$p/browser-check"
node "$p/verify.cjs"
```

