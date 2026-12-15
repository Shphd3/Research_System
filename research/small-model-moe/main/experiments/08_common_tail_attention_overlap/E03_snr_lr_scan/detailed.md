# E03｜执行记录与核查证据

[Anchor](../../../problem_anchors/08_common_tail_attention_overlap/anchor_cn.md) · [日期日志](../../../explore/1211_common_tail_synthetic_overlap/log.md) · [Protocol](protocol.md) · [报告](summary.md)

## 执行

本次训练调用 E02 的合成生成器、有效 QKV 前向、风险、位移和 SGD，新增名义倍率、Adam 与稳定窗口。预检匹配了批量 64 和 4,096 的既有批次开头。Adam 的更新与 PyTorch 在测试梯度上匹配。还核查了两种重叠下的 QK 裁剪以及空专家的参数与时钟。使用本地 CPU、七个工作进程和 FP64。正式 34 个分片约用 326 秒。

| 记录 | 核查 |
|---|---|
| 612 条训练轨迹 | 576 条随机轨迹和 36 条确定性轨迹。180 个扫描单元全覆盖。 |
| 逐步风险 | 从所有原始轨迹重算第一次过线、128 步稳定窗口起点与终点。稳定 384 条，达到预算 201 条，触发发散 27 条。 |
| 数据数 | 16 个批量和种子组合。核查 320,000 个批次计数，逐批总量为对应全局批量。 |
| 对照一致性 | 总体 SGD 1× 的 D10 无重叠、有重叠和 M1 分别在 5,221、14,915 和 577 步首次达标，与 E02 复算一致。 |
| 公共预测 | 所有正式轨迹均保持公共输出增益为 1。 |
| SNR | 3,000 个精确矩记录，2,400 个独立批样估计。2,360 个可计算相对误差的记录中，SNR 相对误差中位数 0.30%。最大偏差 27.61% 来自风险约 0.03 时 M1 专家 8 的弱 V 信号。主表数值使用精确矩。 |
| 图 1 | 单坐标，固定批量 4,096。误差棒为四种子最小值到最大值，全部图值由正式轨迹复算。 |

## 数据清单

- [原始运行目录](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan) 分批量、种子和优化器保存风险、长尾损失、位移、截断与达标状态。每个分片有 TensorBoard 事件和逐步数组。
- [正式配置及源码指纹](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan/launch_manifest.json) · [预检](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan/preflight.json) · [轨迹核查](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan/scan_audit.json)
- [精确信噪比](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan/snr_exact.csv) · [经验信噪比](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan/snr_empirical_check.csv) · [SNR 核查](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan/snr_audit.json)
- [全条件扫描表](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan/grid.csv) · [逐种子结果](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan/runs.csv) · [配对效率与最优设置](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan/summary.json) · [单图原值](/data/250010109/MoE_Router/experiments/1211_common_tail_snr_scan/figure_points.csv)

最优条件从本次固定网格与原定种子中选出。重复确认的样本暴露量也保存在逐种子结果中。总体梯度条件只记录更新数。
