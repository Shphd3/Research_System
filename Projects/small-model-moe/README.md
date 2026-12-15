# 小模型 MoE · 代码与复现

从[科学问题](../../research/small-model-moe/README.md)找到实验和运行配置，再到 [code](code/) 查实现。主目录的 `main/` 指向同一份科研记录。实验原始产物见各日志中的执行路径。

| 想核对什么 | 源码与运行经过 |
|---|---|
| Attention 更新归属与条件写入 | [Q、K、V、O 实现与复核](code/1215_attention_update_allocation/README.md) · [E01 证据](../../research/small-model-moe/main/experiments/12_attention_update_allocation/E01_attention_update/detailed.md) · [接口与限制](../../daily_research_reports/1215/attention/method/METHOD.md) |
| 低频组合如何选择已有专家 | [名册、分发与自检](code/1214_compositional_routing/README.md) · [待审方案](../../research/small-model-moe/main/experiments/11_compositional_routing/E01_roster_routing/protocol.md) · [构造记录](../../research/small-model-moe/main/explore/1214_compositional_routing/log.md) |
| 残差宽度与专家容量 | [模型](code/narrow_residual_moe/) · [同质量比较](code/replay_narrow896_supervised_rank.sh) · [日志](../../research/small-model-moe/main/explore/1128_feature_grouping/log.md) |
| 按句平均 V 会丢掉哪些事实 | [分析与复算](code/1213_sentence_value_pooling/README.md) · [原生重放](code/1213_sentence_value_pooling/run.py) · [独立核对](code/1213_sentence_value_pooling/verify.py) |
| 双路 Attention 与两跳检索 | [训练实现](code/1201_spectral_training/) · [日志](../../research/small-model-moe/main/explore/1201_spectral_training/log.md) |
| 历史如何改变专家选择 | [历史入口](code/1211_history_readout_routing/model.py) · [路由计算](code/1211_history_readout_routing/model_moe.py) · [干预](code/1211_history_readout_routing/diagnose_observers.py) · [日志](../../research/small-model-moe/main/explore/1211_history_readout_routing/log.md) |
| 共享方向与训练轨迹 | [梯度](code/1211_loop_mechanisms/gradients.py) · [合成对照](code/1211_loop_mechanisms/synthetic.py) · [日志](../../research/small-model-moe/main/explore/1211_loop_mechanisms/log.md) |

历史图表可从系统根目录用 `python Projects/small-model-moe/code/1128_meeting_figure.py` 重绘，原始输入见[图表出处](../../research/small-model-moe/main/explore/1128_feature_grouping/figures/SOURCES.md)。[容量算例](code/width_warmup.py)的预测和原始读数保留在 11 月 28 日的探索日志中。

[运行约定](AGENTS.md) · [复用索引](../../docs/training_reuse_index.md) · [历史推导](../../research/small-model-moe/sources/theory/README.md) · [组内来源](../small_model/users/)
