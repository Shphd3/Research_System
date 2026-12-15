# E03 · 执行与复查入口

2026-12-01 本机 H100 MIG 3g.40gb。冻结模型 BF16、前向关闭梯度，无训练、权重修改或新模型下载。可重放代码在 [Round 3 执行目录](/data/250010109/Research_System/Projects/small-model-moe/code/round3_nonlexical_mlp_trace)。Python 3.10，复用本地 PyTorch 2.8.0 CUDA 12.8，Transformers 5.3.0、tokenizers 0.22.2、Snowball 3.0.1。2B 线性混合器沿用 R2 三角求解与等价性校验。严格资产检查和加载日志均在执行归档。

1. data.py、expand.py、natural.py 构造候选，screen.py 双模型初筛。panels.py 以不同原题配对，按题型、深度和双分词器距离匹配。certificates.py 从发布证明图重建 60 个三元组；precision.py validate 从发布自然实例中核验 30 个三元组。
2. run.py 分 history、proof 采样，记录双向逐头和逐模块补丁、同层随机头、等能量方向和逐层读出。gate.py 根据旧头迁移和重合度判别；follow.sh 加载其他题族决定的核心头、下游层和供体，执行无重合、历史及自然题复核。2B 的普通 Attention 头统计限定于 L3、7、11、15、19、23。线性混合层均完成整块替换。
3. provenance.py 从冻结权重重建 R2 OV 基。check_readout.py 和 check_rescue.py 在相同批次条件下复核头、谱、下游模块与救回，保留无操作对照。analysis.py、diagnostics.py、matched_stats.py、rescue_stats.py 计算逐例读数与 1,000 次题族配对区间。figures.py、cases.py、report.py、validate.py 生成并复核交付。
4. 历史队列保留 R2 原有的无关修改距离偏差，只与自身的随机模块方向比较。跨轮仅一个题族在两边均有通过恢复率门槛的错题。自然题经过实例化，原推理前缀与测试标签可核验，不能据此估计自由生成全轨迹首次错误率。

[逐题主数据](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round3_nonlexical_mlp_trace/case_metrics.csv) · [原生区间](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round3_nonlexical_mlp_trace/bootstrap_metrics.csv) · [高精度区间](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round3_nonlexical_mlp_trace/matched_precision_summary.csv) · [高精度救回](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round3_nonlexical_mlp_trace/matched_rescue_summary.csv) · [执行校验](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round3_nonlexical_mlp_trace/execution_checks.json) · [Summary](summary.md) · [执行日志](../../../explore/1130_long_range_reasoning/log.md)
