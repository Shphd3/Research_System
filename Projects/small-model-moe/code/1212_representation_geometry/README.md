# 冻结模型的几何与语义对照

[问题 07](../../../../research/small-model-moe/main/problem_anchors/07_frozen_context_kv/anchor_cn.md) · [观察前后日志](../../../../research/small-model-moe/main/explore/1212_representation_geometry/log.md) · [四步分析报告](../../../../research/small-model-moe/main/explore/1212_representation_geometry/2026-12-12_句内相似性与具体事实读取.md) · [运行目录](/data/250010109/MoE_Router/experiments/1212_representation_geometry/)

## 已完成运行

模型是 [本地 Qwen3-0.6B-Base](/data/250010109/model_cache/Qwen3-0.6B-Base-official/)，预训练权重版本 `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`。调用 [1210 的原生读取器](../1210_frozen_context_kv/native.py)，只观察 SDPA 的原生输入，未启用替换分支。运行环境为 Python 3.10、PyTorch 2.3.0a0+6ddf5cf85e.nv24.04、Transformers 4.53.3、zstandard 0.25.0、Matplotlib 3.8.4。图中文字使用本机 Noto Sans CJK SC。核验 [输入清单](/data/250010109/MoE_Router/experiments/1212_representation_geometry/inputs/manifest.json) 和 [前向回执](/data/250010109/MoE_Router/experiments/1212_representation_geometry/full/receipt.json) 的 SHA-256。首批前缀和未装读取器的原生结果均与接入后的结果一致。

| 已执行的文件 | 输入和输出 |
|---|---|
| [inputs.py](inputs.py) | 接收一个全新的输入目录。构建 384 条自然记录、示例与 128 个独立抽取的模板故事。样本选择不依赖模型表现。|
| [measure.py](measure.py) | 位置参数依次为输入目录和全新输出目录。`--smoke` 用 8 篇和 32 条固定题。正式结果见 [full](/data/250010109/MoE_Router/experiments/1212_representation_geometry/full/)。`positions_*` 为对齐的 8 个词位，`query_*` 为答前末词，`fixed_story.npz` 为原词问相机的四个完整序列，`stories.npz` 包含候选分数、全词表首选、4 个颜色位置的 QK 分数及两种交换距离。|
| [diagnose.py](diagnose.py) | 从保存的 V 复算原图，对中心化后的行调成等长、剔除高能量位置分别复查。需要 CUDA，不加载模型。|
| [summarize.py](summarize.py) | 记录级或故事级成对重抽。输出 [统计汇总](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/summary.json)、逐层、逐头、逐题 CSV、原文和绘图数组。|
| [paired_read.py](paired_read.py) | 在逐词相同的前文下，换主人并核验提问等长。列出 [逐题交叉计数和示例分数](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/paired_read.json)。|
| [plot.py](plot.py) | 用 [绘图数组](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/plot.npz)、`answers.csv` 和 `paired_read.json` 生成 [独立 SVG](../../../../research/small-model-moe/main/explore/1212_representation_geometry/figures/) 以及 [300 dpi PNG 和 PDF](/data/250010109/MoE_Router/experiments/1212_representation_geometry/figures/)。|
| [examples.py](examples.py) | 从固定故事的原生张量、分数和原图数组核算 L13 的同距例子、权重比和 H 的 CKA，另作两幅概念图。[实例数据](/data/250010109/MoE_Router/experiments/1212_representation_geometry/analysis/worked_example.json) |

## 从现有输出复核

从此目录执行以下命令。只创建新的复核目录，复用既有前向输出，无需重跑模型。`diagnose.py` 用 GPU 计算 Gram 矩阵。依赖 `tokenizers`、`numpy`、`torch` 和 `matplotlib`。读取 tokenizer 使用回执中的本地路径。

```bash
source_run=/data/250010109/MoE_Router/experiments/1212_representation_geometry
audit_dir=$(mktemp -d)
ln -s "$source_run/full" "$audit_dir/full"
ln -s "$source_run/inputs" "$audit_dir/inputs"
python diagnose.py "$audit_dir"
python summarize.py "$audit_dir"
python paired_read.py "$audit_dir"
python plot.py "$audit_dir" "$audit_dir/svg"
python examples.py "$audit_dir" "$audit_dir/svg"
```

## 读数约定

- 零起算的块 Lℓ 读入 Hℓ 并输出 Hℓ₊₁。图中的 H 标在输出它的层。Kpre 取该层键归一化后、RoPE 前的值。K 和 V 来自原生注意力输入，每个 KV 头 128 维。查询头 2j 和 2j+1 使用第 j 个键值头。答前的 K/V 与历史实体位置的 K/V 要分开。
- 线性 CKA 对各层矩阵的每一列减去 3,072 个位置的均值，形成中心化矩阵 X。按 Frobenius 范数归一化 XXᵀ，两个归一化 Gram 矩阵的逐元素内积就是热图一格。四次错配打乱文档并保持文内顺序。分半按记录奇偶。固定原文仅用 42 个字母词位。观察量以 FP32 计算，保存的选点向量优先用 FP16，溢出时回退 FP32。
- 每篇词距和起点区间匹配的三元组先在篇内等权，再对各头、各篇等权。`matched.npz` 每项维度为层、记录、三种分组、原生头。`matched.csv` 中 `sentence` 是同句减同段跨句，`line` 是同段跨句减跨换行。`matched_heads.csv` 保留各头。
- 每个故事有 2 种问法 × 4 个问题 × 4 种交换。首个故事的 32 条为独立展示，不计入主分母。`stories.npz` 的 QK 最后一维是前文的事实位置，logits 最后一维是固定的颜色编号。`query.csv` 的 `contrast` 是相关交换距离减无关交换距离。`both` 保留相关交换的两版均严格胜过同物品另一颜色的题对，重抽时重新计算分母。`answers.csv` 中 `pair` 为两色成对，`open_pair` 为全词表成对。候选比较并列记失，开放题取词表 argmax。`paired_read.json` 中的题对则按同前文换主人组织，不能混为同一统计量。
- 源码、输入、输出和图表的文件校验见 [运行校验清单](/data/250010109/MoE_Router/experiments/1212_representation_geometry/SHA256SUMS)。工作流和本轮授权见 [日志](../../../../research/small-model-moe/main/explore/1212_representation_geometry/log.md)。
