# 千问 SAE 簇补测

[单页总图 PDF](sae_cluster_readout.pdf) · [350 dpi PNG](sae_cluster_readout.png) · [图中数值 CSV](sae_cluster_readout.csv)

两模型各用 16,384 篇留出文档、1,048,576 个词位。只读已落盘的 L15 SAE 激活及冻结注意力干预。总图的 A、B 采用 32 个专用簇，C 沿用原有 8 簇干预。

- **A｜能量门槛拉开簇频率。** 从任一特征点亮到簇占非 Common 能量至少 10%，最高与最低频率之比从 **2.94→4.36×**（Qwen3）、**2.81→3.17×**（Qwen3.5）。指数模型在三种口径和两种簇数下的留出损失都更低。Common 占全部激活事件约 77%，占 SAE 系数平方和 **75.8% / 74.2%**。
- **B｜高低频较少同现，低频抱团因模型而异。** 32 组的高低频中位 Lift 为 **0.23× / 0.35×**，低低频为 **2.02× / 0.53×**。按每个词位的能量从大到小取组，覆盖 80% 非 Common 能量平均需 **2.29 / 2.57** 组。
- **C｜Qwen3.5 的 Common 携带低频检索线索。** 删 Common 后，正确来源位置的注意力从 **33.75% 降到 8.18%**，同范数随机删除后为 **29.09%**。Qwen3 两种删减造成的整体注意力变化接近。两模型专用跨簇项的中心化 RMS 是原生打分的 **4.3% / 8.7%**。

**原文例。** 32 组中最低四组同时达到 10% 的词位，在两模型分别有 **97/102**、**263/285** 个短窗口出现日期或时间模式。各模型选了 9 条低频和 5 条高频对照。 [词位样例](sae_cluster_supplement_figures/low_freq_cluster_examples_cn.md)

[补测分图、数值和口径](sae_cluster_supplement_figures/readout_cn.md) · [原三张主图和复算数据](sae_cluster_paper_figures/) · [执行记录](../log.md#dominant-energy-supplement)
