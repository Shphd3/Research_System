# Common 如何改变正确证据与竞争位置的分差

冻结 Qwen3.5-2B-Base 的 L15 Full Attention，沿用 L14 残差 QwenScope 32K SAE 的 Common 定义，以及已有打分重放的尺度和归一化。从 DCLM 的 16,384 篇留出文档中，原协议抽出 6,086 个低频词元可在前文重复位置检索的查询。用最近的正确来源做证据。主对照在每个头上选去掉 Common 后得分最高、且后续词元与答案不同的位置做竞争者。模型拟合按文档拆开，主口径用 39,384 个查询×头配对拟合，9,304 个配对验证，后者来自 618 篇文档。

## 分布和拟合

记 \(M_0\) 为去掉 Q、K 两侧 Common 后的正确证据分数减竞争位置分数，\(D\) 为加回 Common 增加的同一分差，故原生分差为 \(M_0+D\)。\(D\) 加总了 Common×Common、Q Common×K 非 Common、Q 非 Common×K Common 三项的证据相对竞争分差。\(D>0\) 表示 Common 让证据相对竞争者得分更高。

最好的候选是位置和尺度可随 head 变化的 Student t 分布。主口径的具体拟合是

\[
D=\mu_h-0.549\,\frac{M_0+0.535}{1.452}-0.552\,\frac{\log(d_-/d_+)+0.551}{1.066}+s_h\,T_{18.15}.
\]

\(h\) 是 Attention head 编号，\(d_+\) 和 \(d_-\) 是查询距证据和竞争位置分别相隔的词位数，\(T_{18.15}\) 是自由度为 18.15 的标准 Student t 随机变量，\(\mu_h\) 和 \(s_h\) 是每个 head 的位置和尺度。例如 0 号头为 \(\mu_0=1.25\)、\(s_0=1.80\)。精确系数见 [参数 JSON](parameters.json)。简单模型和条件模型的留出负对数密度分别为 2.386（正态）、2.377（统一 Student t）、2.151（条件 Student t）。条件模型预测有害翻转 14.1%，实测为 11.7%，使用模型计算精确风险时要保留这一校准差。

## 留出分布和实测翻转

主口径用每 0.4 logit 一箱的直方图展示 \(D\)。9,304 个留出配对中 80.87% 的分差增大，19.13% 的分差减小。柱高的分母包括落在图外的 5 个配对。曲线是原条件 Student t 模型预测落入各箱的概率，参数沿用原拟合。[直方图 PDF](common_margin_density.pdf) · [PNG](common_margin_density.png) · [分箱数据](common_margin_density.csv)

| 竞争位置的选择 | \(D\) 中位数 | 原本证据领先时被反超 | 原本落后时被救回 |
|---|---:|---:|---:|
| 去 Common 后最强 | +1.88 | 364 / 3,122（11.7%） | 3,778 / 6,182（61.1%） |
| 与证据距离最近 | +0.22 | 1,441 / 5,974（24.1%） | 1,204 / 3,330（36.2%） |
| 与证据位置同 token ID 且最强 | +0.37 | 113 / 850（13.3%） | 212 / 430（49.3%） |

主口径 \(D\) 的中央 90% 落在 [−1.28, +7.25] logits。三个分项的相对分差 RMS 大小分别为 1.60、0.87、1.99 logits。每头的两位置 Softmax 权重比随 Common 乘以 \(\exp(D)\)。竞争者相对证据被放大超过 1,000 倍对应 \(D<-\log(1000)\)，主口径的 9,304 个留出配对中观察到 0 次，按距离选竞争者时观察到 1 次。该比值是两个历史位置之间的注意力权重比。强对照按 \(M_0\) 选择，选位规则本身会改变 \(D\) 的分布。这些概率用于冻结检查点的条件建模，训练中的参数、下一词交叉熵和数据效率需要相应结果。

[累计分布 PDF](common_margin_cdf.pdf) · [PNG](common_margin_cdf.png) · [逐点数据](common_margin_cdf.csv) · [留出模型比较](heldout_metrics.csv) · [实测事件及文档级区间](heldout_events.csv) · [打分分项](heldout_terms.csv) · [逐配对原始数据](/data/250010109/MoE_Router/experiments/1204_qwen35_l14_qwenscope_clusters/attention/common_pair_margin_fit/pairs_with_split.csv) · [实验日志](../log.md#common-pair-margin-fit)
