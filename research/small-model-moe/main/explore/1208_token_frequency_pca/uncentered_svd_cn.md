# 原表征矩阵的 SVD 与逐层主方向

[问题与运行记录](log.md#uncentered-svd)。冻结 Qwen3.5-2B-Base，沿用前次的 DCLM 留出 20,480 篇文档前缀和拼接顺序，共 1,310,720 个词位。对全部 24 层，分别取 Attention 或线性混合器的实际输入、残差相加前的分支输出、MLP 实际输入。图画分支输出，表保留全部三个测点。

对同一测点，把每个词位向量作为一行组成 \(X\)，保留原均值。FP64 分块累加 \(X^\top X\)，其特征值的平方根与直接对 \(X\) 做 SVD 得到的奇异值相同。中心化对照在同一批词位上减去逐测点均值。为比较形状，谱图画 \(\sigma_r/\lVert X\rVert_F\)，所以第一个点的纵坐标平方就是第一方向的能量份额，原始奇异值见 CSV。

判读第一方向看两个量。\(\sigma_1^2/\sum_r\sigma_r^2\) 是它拿走的全部平方能量比例，\(\sigma_1/\sigma_2\) 是它比次强方向大多少。如果原矩阵和中心化矩阵的第一份额差别很大，可以继续核对原矩阵首方向的均值贡献 \((\mu^\top v_1)^2/(\sigma_1^2/N)\)。这里 \(v_1\) 是原矩阵第一右奇异向量，\(N\) 是词位数。共同均值和词位间方差通过这组量分开检查。

| Full Attention 输出 | 原矩阵第一方向占总能量 | 第一奇异值 / 第二奇异值 | 去均值后第一方向占总方差 | 原首方向中均值的能量份额 |
|---|---:|---:|---:|---:|
| L3 | 23.49% | 2.62× | 5.44% | 93.54% |
| L11 | 26.59% | 2.29× | 6.97% | 97.23% |
| L15 | 48.04% | 1.76× | 56.34% | 0.52% |
| L23 | 49.88% | 3.50× | 10.46% | 95.31% |

跨全部 24 层，分支输出第一方向的原矩阵能量份额为 **9.61%–60.54%**，中位 25.04%。L8 最低，L0 和 L2 超过 60%。L23 的第一方向大部分能量来自均值。L15 是另一种情况，去均值后第一方向仍捕获 **56.34%** 的方差，同时第一奇异值达到第二方向的 5.28 倍。Attention/线性混合器输入的原矩阵首方向在 17.17%–36.42%，MLP 输入为 6.91%–30.37%。这些结果描述实测表征几何，首方向与 SAE Common 的关系需要另行比较方向或贡献。

[三层完整谱 PDF](figures/uncentered_svd/attention_output_raw_svd.pdf) · [PNG](figures/uncentered_svd/attention_output_raw_svd.png) · [24 层首方向份额 PDF](figures/uncentered_svd/attention_output_top1_by_layer.pdf) · [PNG](figures/uncentered_svd/attention_output_top1_by_layer.png) · [全部 72 个测点 CSV](figures/uncentered_svd/layer_summary.csv) · [原始奇异值谱 CSV](/data/250010109/MoE_Router/experiments/1208_qwen35_token_frequency_pca/uncentered_svd/spectrum.csv)
