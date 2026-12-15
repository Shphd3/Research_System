# 论文单图与数据对照

每张图都有独立矢量 PDF 和 260 dpi PNG。主要科学结论以组内表征、关系测量和留出覆盖为范围。各处区间按留出文档重抽，条件于冻结模型、SAE 与拟合后的分组。模型间比较只用于观察效应方向是否复现。

| 检验 | 单图 PDF | 对应数据与读法 |
|---|---|---|
| 分组稳定性 | [图 1　独立重建一致率](figures/fig01_group_rediscovery.pdf) | 独立文档重建组后对齐，实心点为真实成员一致率，空心点为同频匹配置换。频率分组的一致率高是内部基线，其长尾覆盖另在图 5 检验。[稳定性和混淆矩阵](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/routing/scale_8192/) |
| 实际重建的条件低秩 | [图 2a　Qwen3](figures/fig02_qwen3_conditional_rank.pdf) · [图 2b　Qwen3.5](figures/fig02_qwen35_conditional_rank.pdf) | 冻结分组后，在发现语料拟合 PCA，报告留出 SAE 组分的中心化能量。普通留出每模型对照同频与能量匹配的乱组及公共全局基。此图使用同一 token 的 PPMI 锚点与按文档补归属的组。[留出重建、实际拟合位置和坐标](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/structure/scale_8192/) |
| 稀疏共现与受众重叠 | [图 3a　每位置同时激活几组](figures/fig03_simultaneous_groups.pdf) · [图 3b　半字典受众交叉](figures/fig03b_audience_crossing.pdf) | 图 3a 只要组内有正系数组员即计一次。图 3b 在两个半字典划分上取均值，以 50%、80%、95% 激活覆盖定义受众，与等大小随机集合比较。图 3b 仅画全样本点估计，删样稳定性另在原始表。[联合命中和数目](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/frequency/scale_8192/simultaneous_hits.csv) · [受众文件](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/structure/) |
| 组频率与 Zipf | [图 4　留出边际秩频](figures/fig04_group_frequency.pdf) | 排序与模型参数在发现集确定，在普通留出评价实际命中率与拟合。组频率可相加超过 1。补充阈值、匹配误差和额外独立留出见原始表。[边际频率](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/frequency/scale_8192/rank_frequency.csv) · [预测误差](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/frequency/scale_8192/model_fits.csv) |
| 隐藏低频覆盖 | [图 5a　Qwen3](figures/fig05_qwen3_hidden_tail_coverage.pdf) · [图 5b　Qwen3.5](figures/fig05_qwen35_hidden_tail_coverage.pdf) | 纵轴分母为普通留出上当轮定义的全部目标低频系数平方和。比较全部归属、同预算最佳组合、隐藏后实际选组、同频乱归属与同负载乱选组。绘制按文档补归属的预定方法。[各变体逐文档分子分母](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/routing/scale_8192/) |
| 覆盖缺口的分解 | [图 6　预算、选择和归属分别损失多少](figures/fig06_tail_coverage_gaps.pdf) | 在两组预算下，以同一份按文档归属的分组分解全部尾部能量。归属缺口为 1 减全组覆盖，预算缺口为全组减同预算最佳，选择缺口为最佳减隐藏选择。[原始普通留出覆盖](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/routing/scale_8192/) |
| 加样对尾部定义的影响 | [图 7　加样后的覆盖增量](figures/fig07_document_scale_robustness.pdf) | 画普通留出上 Top-2 隐藏覆盖相对同频乱归属差。两条定义为首轮固定尾部、按当轮样本重算。文档池嵌套，用于稳定性检查。相同留出词位的复算单列。[长尾名单变化](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/paper_tables/tail_membership_drift.csv) · [固定 640 文档面板](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/routing/common_panel_coverage.csv) |
| 理论中的组间独立 | [图 8　跨组二阶矩与置换参照](figures/fig08_cross_group_second_moments.pdf) | 每个低维组的前 16 个局部方向。在活跃样本做组内训练均值中心化，非活跃置零。点是每对组的归一化非对角块 Frobenius 范数。同词位位置随机交换组坐标作为参照。此处是表征次矩。[跨组矩和对角块](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/structure/scale_8192/) |
| 相对低频组的独立确认 | [图 9　最低命中率四分位的覆盖增量](figures/fig09_rarest_quartile.pdf) | 以发现集组命中率选八组中最低两组，在额外 1,536 篇独立留出比较同词位与文档补归属。分别对照本方法的同频置换，差值为百分点。[低频组分母和区间](/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis/routing/scale_8192/fresh_independent/) |

[论文图文件夹（PDF 与 PNG）](figures/) · [绘图源代码](../../../../../Projects/small-model-moe/code/1203_qwen_representation_hypothesis/render_paper.py) · [执行与统计口径](detailed_cn.md)
