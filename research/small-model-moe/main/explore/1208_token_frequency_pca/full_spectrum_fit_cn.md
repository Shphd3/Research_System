# Qwen3.5-2B 的完整协方差谱可以用什么函数描绘？

同一冻结 Qwen3.5-2B-Base 上，按零基 L3、L11、L23 分别取 Attention 分支输出和 MLP 实际输入。发现集用 32,768 个 DCLM 文档前缀（2,097,152 词位）拟合，独立留出用 20,480 篇（1,310,720 词位）验证。每 4 篇各取 64 词位用 EOS 拼接，统计时排除插入的 EOS。每个测点分别中心化。发现和留出两份协方差各得到 2,048 个正的特征值。

## 函数与参数

七类函数在发现集按对数特征值最小二乘拟合。六个测点的留出误差均由这一五参数形式取得最小值。

\[
\widehat\lambda_r=A\,r^{-\alpha}
\left[1+(r/r_b)^2\right]^{-(\beta-\alpha)/2}
\left[1-\frac{r-0.5}{d}\right]^\gamma,
\qquad d=2048,\quad r=1,\ldots,d.
\]

\(r\) 是从最大特征值往下数的名次，\(d\) 是协方差矩阵的宽度，\(A\) 控制整体量级，\(\alpha\) 控制前段下降的斜率。中间项通过 \(r_b\) 和 \(\beta\) 描述斜率的平滑变化，\(\gamma\) 则控制靠近末位时的额外下弯。三层 Attention 输出的 \(r_b\) 都贴住了拟合允许的上限 2,048，因此这三个测点只能确定曲线有连续弯曲和谱尾下跌，无法凭拟合定位实际分段点。

| 层位 | 测点 | \(A\) | \(\alpha\) | \(\beta\) | \(r_b\) | \(\gamma\) | 留出 log-RMSE | 单一幂律 log-RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| L3 | Attention 输出 | 0.06230 | 0.662 | 3.323 | 2048 | 1.825 | 0.113 | 1.544 |
| L3 | MLP 输入 | 40.858 | 0.712 | 0.630 | 16.4 | 0.213 | 0.022 | 0.161 |
| L11 | Attention 输出 | 0.05993 | 0.676 | 6.025 | 2048 | 1.850 | 0.155 | 1.725 |
| L11 | MLP 输入 | 61.146 | 0.759 | 1.161 | 2048 | 0.202 | 0.023 | 0.178 |
| L23 | Attention 输出 | 8.857 | 0.934 | 4.924 | 2048 | 1.692 | 0.160 | 1.526 |
| L23 | MLP 输入 | 122.527 | 0.800 | 0.465 | 586.6 | 0.323 | 0.027 | 0.205 |

log-RMSE 是留出每个排名上 \(\log\widehat\lambda_r-\log\lambda_r\) 的均方根，每个排名等权。全谱误差小仍可能偏离主要方向，例如 L11 Attention 输出的前 8 维累计方差实测 23.83%，拟合 18.02%。推导若依赖前 8 维的能量，可直接代入实测特征值，再用经验函数近似剩余谱。

对协方差矩阵 \(C=X^\top X/N\)，\(X\) 的每一行是一个中心化后的词位向量，\(N\) 是词位数。图中的 \(\lambda_r\) 等于协方差矩阵本身的奇异值。若要得到原中心化表征矩阵 \(X\) 的奇异值，换算为 \(\sqrt{N\lambda_r}\)。谱曲线只给出各方向的方差大小。方向的偏斜、峰数以及与 Common 的对应关系还需用投影分布或打分分解来判断。

## 六张独立图

| 层位 | Attention 分支输出 | MLP 实际输入 |
|---|---|---|
| 浅层 L3 | [PDF](figures/full_spectrum_fit/L03_attention_out_fit.pdf) · [PNG](figures/full_spectrum_fit/L03_attention_out_fit.png) | [PDF](figures/full_spectrum_fit/L03_mlp_in_fit.pdf) · [PNG](figures/full_spectrum_fit/L03_mlp_in_fit.png) |
| 中层 L11 | [PDF](figures/full_spectrum_fit/L11_attention_out_fit.pdf) · [PNG](figures/full_spectrum_fit/L11_attention_out_fit.png) | [PDF](figures/full_spectrum_fit/L11_mlp_in_fit.pdf) · [PNG](figures/full_spectrum_fit/L11_mlp_in_fit.png) |
| 深层 L23 | [PDF](figures/full_spectrum_fit/L23_attention_out_fit.pdf) · [PNG](figures/full_spectrum_fit/L23_attention_out_fit.png) | [PDF](figures/full_spectrum_fit/L23_mlp_in_fit.pdf) · [PNG](figures/full_spectrum_fit/L23_mlp_in_fit.png) |

横轴是特征值排名，纵轴是该方向的方差，双对数轴。黑线是留出实测，蓝虚线是五参数发现集拟合，棕色点线是单一幂律。越靠左方差越大，右端急降对应方差很小的方向。

[七类函数的留出误差](figures/full_spectrum_fit/scores.csv) · [精确参数](figures/full_spectrum_fit/parameters.json) · [各模型逐秩曲线](figures/full_spectrum_fit/fitted_curves.csv) · [发现谱](/data/250010109/MoE_Router/experiments/1208_qwen35_token_frequency_pca/full_spectrum_fit/fit_spectrum.csv) · [留出谱](/data/250010109/MoE_Router/experiments/1208_qwen35_token_frequency_pca/full_spectrum_fit/heldout_spectrum.csv) · [运行回执](/data/250010109/MoE_Router/experiments/1208_qwen35_token_frequency_pca/full_spectrum_fit/receipt.json) · [实验日志](log.md#full-spectrum-fit)
