# E07 · 公共方向的梯度与学习轨迹

[Anchor](../../../problem_anchors/10_loop_mechanisms/H07_update_overlap/anchor_cn.md) · [Protocol](protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md) · [综合报告](../../../problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md)

## 实验判断

R4 平均尾梯度重叠 56.9%，真方向比等位移正交方向同时改善两组。在相同初始预测和更新下，合成 κ=0.65 每尾样本四个公共更新使共同阈值从 36 增到 115 个尾样本。已有 E02 的 2.86× 为硬冻结、固定分差的单因素结论。

## 实际比较

R4 用 20+20 个两顺序事实拟合方向，额外用 120/80 个公共/长尾提示验证。四轮共享 Q/K/V 联合求导，归一化公共梯度做未中心化 Gram 秩 8。位移范数是联合 QKV 参数范数乘 1e-4 和 3e-4。模拟用步长 .08、公共轴倍率 .1 或 1、最多 1500 尾样本，并明确初始就达标为 0。

## 证据

[gradients · H07_frozen_r4.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/gradients/H07_frozen_r4.json) · [synthetic_review · H07.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/synthetic_review/H07.json) · [synthetic_review · H07_curves.json](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/synthetic_review/H07_curves.json)
