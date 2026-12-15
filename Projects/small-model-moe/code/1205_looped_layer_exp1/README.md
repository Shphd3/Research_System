# 稠密单块循环基线

顺序读 [experiment1.py](experiment1.py) 的 `LoopedLayer`、`LoopedTransformer.states`、`train_main` 和 `learning_rate`。每轮运行同一个块，最终状态预测下一个 token。训练中的每次更新覆盖 64 个连续序列，每条序列有 4,096 个目标。模型源固定为 [LiShang Experiment 1 的 39db17d 版本](https://github.com/memxlife/small_model/blob/39db17db0cf5cf7ea7b709efedc32a129bcbca1e/users/LiShang/looped_layer/experiment1.py)。

- `prepare_data.py` 将原始 DCLM 用本地 GPT-2 词表分词、按上游顺序打包，并冻结留出序列和目标词频分组。
- `worker.sh` 加载既有集群环境。`worker.py` 找到两个节点并用 `torch.distributed.run` 分别运行实卡恢复检查、正式主跑、固定 R=1 对照。
- `plot_run.py` 从两支 JSONL 生成按累计预测词元对齐的曲线。`watch_run.py` 读取本作业的状态和挂载日志。

A0 的 recipe 提供了按全局目标计数、梯度累积时在最后一个微批才同步、从共同完整状态续训、按累计目标记录 TensorBoard 的依据。循环基线保留 LiShang 的 GPT-2 分词、同文档掩码、AdamW 参数、恒定学习率和加轮规则。A0 的 Qwen3 词表、固定 lane 打包法、架构和 checkpoint CE 属于它自己的比较。 [A0 配置](/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline/configs/formal.json) · [A0 训练入口](/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline/moe_baseline/train.py:218)

生产根目录为 `/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1`。实际代码和参数以作业回执、对应 release 指纹清单及每支的 `config.json` 为准。 [本轮协议与运行记录](../../../../research/small-model-moe/main/explore/1205_looped_layer_capacity/protocol_cn.md)
