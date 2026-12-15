# 前八个协方差特征方向的带符号投影

Qwen3.5-2B-Base。2,097,152 个发现词位用于逐测点拟合协方差，1,310,720 个留出词位用于统计分布。继续使用同一文档拼接、模型和采样位置。

| 层位（从 0 开始） | Attention 分支输出 | MLP 实际输入 |
|---|---|---|
| 浅层 L3 | [PDF](figures/signed_pc8/L03_attention_out_signed_pc8.pdf) · [PNG](figures/signed_pc8/L03_attention_out_signed_pc8.png) | [PDF](figures/signed_pc8/L03_mlp_in_signed_pc8.pdf) · [PNG](figures/signed_pc8/L03_mlp_in_signed_pc8.png) |
| 中层 L11 | [PDF](figures/signed_pc8/L11_attention_out_signed_pc8.pdf) · [PNG](figures/signed_pc8/L11_attention_out_signed_pc8.png) | [PDF](figures/signed_pc8/L11_mlp_in_signed_pc8.pdf) · [PNG](figures/signed_pc8/L11_mlp_in_signed_pc8.png) |
| 深层 L23 | [PDF](figures/signed_pc8/L23_attention_out_signed_pc8.pdf) · [PNG](figures/signed_pc8/L23_attention_out_signed_pc8.png) | [PDF](figures/signed_pc8/L23_mlp_in_signed_pc8.pdf) · [PNG](figures/signed_pc8/L23_mlp_in_signed_pc8.png) |

## 读图

对第 (i) 个单位协方差方向 (v_i)，横轴是留出词位的原始带符号投影 ((h-\mu)^\top v_i)，其中 (mu) 来自发现集。图合并原来的各词频档，CSV 保留分档数据。图中的 PC 按发现集特征值排序，左侧百分比为方差解释率。虚线是零，小黑竖线是留出中位数。每条曲线高度按自身峰值缩放，共用本测点的原始横轴，可比较不同方向的宽度、偏斜和峰的位置。换测点时需看横轴刻度。

图覆盖该测点 PC1 发现标准差的约 ±5 倍。图外词位也计入 CSV 的分母和尾部计数。方向符号由绝对值最大载荷坐标取正固定；特征向量反号会把图左右镜像。直方图表给出各箱原始数目、密度和占比，分位数表以未分箱的投影计算。

[投影直方图 CSV](figures/signed_pc8/signed_histogram.csv) · [各方向精确分位数 CSV](figures/signed_pc8/signed_quantiles.csv) · [特征值与奇异值](figures/signed_pc8/pca_spectrum.csv) · [运行回执](figures/signed_pc8/receipt.json) · [实验日志](log.md#signed-pc8)
