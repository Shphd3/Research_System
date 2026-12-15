# Attention 输入在前 8 个协方差方向上的投影分布

冻结 Qwen3.5-2B-Base。测量零基 L3、L11 和 L23 的 Full Attention 实际输入，即当前层输入 RMSNorm 之后、Q/K/V 投影之前的 2,048 维向量。发现集用 32,768 个文档前缀的 2,097,152 个词位逐层求均值和前 8 个协方差方向，20,480 个独立留出前缀的 1,310,720 个词位逐层统计投影分布。

| 层位 | 独立分布图 |
|---|---|
| 浅层 L3 | [PDF](figures/attention_input_signed_pc8/L03_attention_in_signed_pc8.pdf) · [PNG](figures/attention_input_signed_pc8/L03_attention_in_signed_pc8.png) |
| 中层 L11 | [PDF](figures/attention_input_signed_pc8/L11_attention_in_signed_pc8.pdf) · [PNG](figures/attention_input_signed_pc8/L11_attention_in_signed_pc8.png) |
| 深层 L23 | [PDF](figures/attention_input_signed_pc8/L23_attention_in_signed_pc8.pdf) · [PNG](figures/attention_input_signed_pc8/L23_attention_in_signed_pc8.png) |

对一个留出词位的输入向量 \(h\)，先减去发现集均值 \(\mu\)，再与第 \(i\) 个单位特征方向 \(u_i\) 做内积。横轴是得到的带符号数值 \((h-\mu)^\top u_i\)，刻度为原始表征单位。竖虚线是零，小黑线是投影的中位数。每个方向的曲线按自己的峰值缩放，便于比较宽度、峰的位置和偏斜。每行旁的百分比是这个方向解释的发现集方差。实际概率和密度见直方图，CSV 另保留各词频档。

每图显示到该测点发现集 PC1 标准差的正负 5 倍，图外词位保留在分母和尾部计数里。通过绝对值最大载荷的坐标取正来固定方向符号。同一个 PC 编号只表示该层的方差排名，各层分别求方向。

三层前 8 个方向合计分别解释发现集方差的 16.37%、19.71%、17.10%。浅层 L3 的 PC2 有明显右偏，中央 90% 为 [−9.04, 17.23]。中层 L11 的 PC1 向负侧延伸更远，中央 90% 为 [−15.60, 11.02]。深层 L23 的 PC1 正侧有较尖的峰，负侧有较宽的肩部，中位数为 0.64，中央 90% 为 [−16.24, 14.02]。这些分位数用实际投影计算。三个测点的 24 条总体曲线均覆盖全部留出词位。

[直方图 CSV](figures/attention_input_signed_pc8/signed_histogram.csv) · [精确分位数 CSV](figures/attention_input_signed_pc8/signed_quantiles.csv) · [前 8 个特征值 CSV](figures/attention_input_signed_pc8/pca_spectrum.csv) · [运行回执](figures/attention_input_signed_pc8/receipt.json) · [实验日志](log.md#attention-input-signed-pc8)
