# 组会读图｜Qwen3.5 L14 残差 · 官方 32K SAE

1. [图 01 · 组内低秩](01_within_cluster_low_rank.pdf) **通过条件低秩，Q/K 投影后仍有优势。** 8/32 簇保留 90% 残差组内能量需 **398/159 维**，比匹配乱组的 566/228 维少约 30%。
2. [图 02 · 簇间独立性](02_cluster_independence.pdf) **激活独立未通过，高低频组对尤其少同现。** 32 簇高高、低低、高低的中位 Lift 为 **0.75 / 0.70 / 0.51**，独立基准为 1。
3. [图 03 · 簇命中频率](03_cluster_frequency_distribution.pdf) **≥10% 能量口径下 Zipf 未通过，两种簇数的指数曲线都预测得更准。** Zipf 的留出交叉熵分别高 **0.000960 / 0.000135 nat/簇·词位**，两个 95% 区间均在零以上。
4. [图 04 · 原生注意力打分](04_attention_score_comparison.pdf) **Common 携带低频检索线索，专用跨簇项与簇内项同量级。** 跨簇/簇内 RMS 为 **20.1% / 21.3%**，删 Common 使正确来源注意力从 **33.75% 降到 14.84%**，同范数随机删除后为 **31.28%**。

## 05　SAE 字典方向的低维性

每行左侧是簇 ID 和该簇的秩上限，两根柱共用这个分母。蓝柱是实际 SAE 簇，斜纹柱是同大小、同激活频率和能量分档构成的 8 次乱组中位数。柱旁依次标出达到 90% decoder 能量需要的维数，以及该维数占秩上限的百分比。秩上限取 feature 数和 2,048 中较小者。

[单页 PDF](05_decoder_direction_rank.pdf) · [350 dpi PNG](05_decoder_direction_rank.png) · [逐簇数据](../decoder_rank/decoder_rank_by_group.csv)

## 06　高低频簇分别在哪些词位激活

上半按规则领域，下半按词元表面类型。每格是该类别内簇命中率除以同一簇的全语料命中率。灰色表示少于 100 篇文档。两种分组均展示发现集头尾各四分位。具体词元、原文示例和词元身份匹配见[补测读图稿](../token_domain/readout_cn.md)。

[单页 PDF](06_token_domain_affinity.pdf) · [350 dpi PNG](06_token_domain_affinity.png)
