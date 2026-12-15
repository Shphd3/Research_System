# 注意力前 SAE 特征簇的单图和原始数据

汇报先读[单页总图与说明](figures/readout_cn.md)。同一项目目录保存[原版论文图](figures/sae_cluster_paper_figures/)与[三项补测的细节图和数据](figures/sae_cluster_supplement_figures/readout_cn.md)。

每张图有可嵌入论文的矢量 PDF 以及 PNG。除另注明外，两个模型同用 16,384 篇最终留出原文，各自用前 64 个有效词位。条件 PCA 用每篇两个抽样位置。所有图使用发现集冻结的同词位谱分组和同词位补归属。[简要结论](summary_cn.md) · [详细方法](detailed_cn.md) · [样本清单](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/documents.csv)

### 1. 组间统计重叠

八组按发现集命中率从高到低排列。颜色和数字是同一词位的组命中相关系数 φ，零对应两组联合概率等于边际积。两模型共用色标。原始表包含每组边际、联合、Jaccard、文档区间与按来源和词位校正的偏离。

[PDF](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/figures/01_activation_overlap.pdf) · [PNG](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/figures/01_activation_overlap.png) · [Qwen3 组对](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/frequency/groups8/qwen3_pairs.csv) · [Qwen3.5 组对](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/frequency/groups8/qwen35_pairs.csv)

### 2. 组概率与 Zipf

横轴是发现集固定排名。点是留出的边际命中率，条为按文档重采样的 95% 区间。曲线使用发现集拟合。八组与三十二组分别显示。候选关系按实测留出交叉熵比较。

[PDF](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/figures/02_heldout_frequency.pdf) · [PNG](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/figures/02_heldout_frequency.png) · [八组各模型频率、逐文档计数、拟合和替代口径](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/frequency/groups8/) · [三十二组原始统计](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/frequency/groups32/)

### 3. 组条件低秩

每个激活的组分别用发现集的条件均值中心化。横轴为投影宽度，纵轴为留出中各组变化能量的保留比例。圆圈标 90% 阈值。比较各组独立 PCA、匹配乱组各自 PCA 和同宽度的共享全局 PCA。逐组维数与配对重采样在原始表。

[PDF](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/figures/03_conditional_rank.pdf) · [PNG](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/figures/03_conditional_rank.png) · [Qwen3 逐秩表](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/rank/groups8/qwen3_token_ppmi_h_summary.csv) · [Qwen3.5 逐秩表](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/rank/groups8/qwen35_token_ppmi_h_summary.csv) · [逐组统计与逐文档能量](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/rank/groups8/)

### 4. 低秩在 Q/K 投影后是否保留

在 Q/K/V 投影前输入、原生线性投影形成的 Q 和 K 三个空间中，各自使用空间宽度作为分母，纵轴为达到 90% 留出能量所需维数占比。Q 和 K 取每头 RMS 与 RoPE 之前。

[PDF](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/figures/04_projected_rank.pdf) · [PNG](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/figures/04_projected_rank.png) · [八组的 h/Q/K 原始表](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/rank/groups8/) · [三十二组的 h/Q/K 原始表](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/rank/groups32/)

### 5. 隐藏尾部的调用预算与覆盖

所有实际尾部激活事件是分母。在生成选组分数时隐藏目标 SAE 系数。实线是按发现组选组，虚线是同频同能量匹配乱归属，点划线允许知道真实目标但受同调用预算约束。条为配对文档区间。

[PDF](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/figures/05_tail_coverage.pdf) · [PNG](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/figures/05_tail_coverage.png) · [八组的逐文档原始分子、分母与特征名单](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/routing/groups8/) · [三十二组原始统计](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/routing/groups32/)

### 6. 共有分量与分簇 softmax

左图是去除 common 和同范数方向后，相对于原生注意力概率的平均 TV。右图是分簇 softmax 对低频重复短语正确来源词位的平均注意力概率改变，6,111 和 6,086 个合格查询。横轴为百分点。第一次比较持分数、融合权重、可见键一致，第二次用乱归属，最后一次显示相对冻结原生分数的变化。

[PDF](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/figures/06_attention_probe.pdf) · [PNG](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/figures/06_attention_probe.png) · [Qwen3 分数表](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/attention/qwen3_score_results.csv) · [Qwen3.5 分数表](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/attention/qwen35_score_results.csv) · [配对逐文档数据](/data/250010109/MoE_Router/experiments/1204_attention_cluster_hypothesis/attention/)
