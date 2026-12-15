# Qwen3.5-2B 的不同词频词元在前五个主成分上如何激活

## 六张独立图

| 层位（从 0 开始） | Attention 分支输出 | MLP 实际输入 |
|---|---|---|
| 浅层 L3 | [PDF](figures/L03_attention_out.pdf) · [PNG](figures/L03_attention_out.png) · [CSV](figures/L03_attention_out.csv) | [PDF](figures/L03_mlp_in.pdf) · [PNG](figures/L03_mlp_in.png) · [CSV](figures/L03_mlp_in.csv) |
| 中层 L11 | [PDF](figures/L11_attention_out.pdf) · [PNG](figures/L11_attention_out.png) · [CSV](figures/L11_attention_out.csv) | [PDF](figures/L11_mlp_in.pdf) · [PNG](figures/L11_mlp_in.png) · [CSV](figures/L11_mlp_in.csv) |
| 深层 L23 | [PDF](figures/L23_attention_out.pdf) · [PNG](figures/L23_attention_out.png) · [CSV](figures/L23_attention_out.csv) | [PDF](figures/L23_mlp_in.pdf) · [PNG](figures/L23_mlp_in.png) · [CSV](figures/L23_mlp_in.csv) |

## 怎么读

- 右侧标出 PC1 到 PC5 及其发现集方差解释率。每个测点独立拟合一套 PCA，在该测点所有词频档共享这套基底。主成分是方向，格子统计的是留出词位投到该方向上的绝对激活。
- 每个 PC 下的六行是当前 token ID 在发现集出现多少次。行标签第二个数是留出词位数。未见档表示该 ID 在发现集中零次。
- 横轴从强到弱。将绝对投影除以该方向在发现集的标准差，按 ≥4、2–4、1–2、0.5–1、0.25–0.5、<0.25 分箱。每格分母是本词频档的留出词位数，每行相加约为 100%。将左侧两列相加得到至少 2 个标准差的强激活比例。
- 若想反过来问「所有落在某个激活档的词位中，各词频档占多少」，见 CSV 的 `frequency_bin_fraction_of_activation_bin`。表还附有带符号均值、正投影比例、平方激活与特征值。

## PC1 的层间变化

下表的两个数分别是低频档（发现集出现 1–4 次）和最高频档（至少 1,000 次）的强激活比例。两档留出样本分别为 42,223 和 633,482 词位。

| 层位 | Attention 输出 PC1，低频 / 高频 | MLP 输入 PC1，低频 / 高频 |
|---|---:|---:|
| L3 | 4.89% / 5.65% | 0.45% / 6.76% |
| L11 | 3.86% / 2.46% | 0.06% / 8.43% |
| L23 | 18.35% / 0.80% | 0.00% / 2.88% |

- 深层 Attention 输出的 PC1 对低频词位更容易出现强激活。低频档 7,747 / 42,223，最高频档 5,091 / 633,482。两份留出的低频减高频分别为 +17.57、+17.42 个百分点，去掉每个前缀头尾各四词位后合并差仍为 +17.15 个百分点。
- 同一深层的 Attention 输出 PC2 换成了另一个图样，最高频档 9.19%，低频档 0.05%；同层 MLP 输入 PC2 则是低频 6.80%、最高频 2.85%。PC 编号按各测点方差排名，层和采样点之间的同编号无需对应同一个方向。
- 频率强激活率与总能量占比是两个分母。深层 Attention 输出的最高频档占 48.33% 的词位和 30.38% 的 PC1 投影平方和。低频 1–4 档占 3.22% 的词位和 5.92% 的投影平方和。读数按词位加权，词元频率定义来自当前 DCLM 面板。

## 数据与测点

使用冻结的 Qwen3.5‑2B‑Base、53,248 篇去重 DCLM 文档的前 64 个词位，共 3,407,872 个分析词位。每四篇前缀加 EOS 拼成一个可因果跨段读取的块，插入的 EOS 不进入统计。32,768 篇用于拟合 PCA 和定义词频，20,480 篇用于留出统计。Attention 输出取分支自身的输出。MLP 输入取 Attention 分支输出加主残差、再经过 RMSNorm 后的向量。

[六个测点的完整统计 CSV](figures/activation_frequency.csv) · [强激活与稳健性复核](figures/strong_activation_check.csv) · [PCA 奇异值与方差解释率](figures/pca_spectrum.csv) · [运行回执](figures/receipt.json) · [实验日志](log.md)
