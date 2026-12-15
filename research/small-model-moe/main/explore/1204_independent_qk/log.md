# 与 A0 配对的独立 Q/K 双路注意力试跑

[研究问题](../../problem_anchors/04_independent_qk/anchor_cn.md)

研究者授权一条 2 节点 × 2 H100 Reserved 作业。实际参照为 R03 A0，3,815 次更新、1,000,079,360 个有效目标，四条逻辑数据通道，BF16，峰值学习率 3e-4，预热 1,000，初始种子 17。每卡 16 段、两次梯度累积，采用层激活重算。模型使用当前空间在线学习的四等宽特征组，每侧 4 倍升维，非负 Top-32 特征平方和选组，Q/K 各使用四个单独的全线性专家。未发现与此新投影空间已核准匹配的 SAE。共享 Q/K 使用原 Rank-One 双向稳定规则，0.99 连续三个窗口，保留固定抽取尺度和可转动方向。加载原 A0 初态后将共享 O 权重一半初始化。预期因果前缀、选中专家和两侧门控的纯任务反传均通过；双图起点的留出 NLL 单独观察。

[配置](/data/250010109/Research_System/Projects/small-model-moe/code/1204_independent_qk/config.json)

北京时间 12 月 4 日 01:22，目标配置核对通过。单 H100 MIG 依次重放四条真实数据通道，首步共 262,144 个有效目标，批次掩码与 A0 相同。首步 NLL 12.144593，峰值预留 14.045 GiB，Q/K 编码器梯度范数为 0.033059/0.128597。第一次本地尝试暴露空辅助损失的诊断接口，移除空项的求导，保持纯交叉熵后通过。参数总量 776,424,448，单词元激活口径 474,434,560，含全部稀疏编码器矩阵、每侧一叶和 A0 Top-2 前馈专家。冻结源码校验后平台接受 pt-p1rkzhq5，监督截止为北京时间 02:02:32。[本地功能回执](/data/250010109/MoE_Router/experiments/1204_independent_qk/receipts/functional.json) · [平台回执](/data/250010109/MoE_Router/experiments/1204_independent_qk/receipts/submit-e06-independent-qk-s17-full-20261203T172228Z.json)

北京时间 02:02:32 完成 40 分钟监督。最后一次成功的平台查询在 02:02:05，状态 STARTING。02:01:48 的两个 worker 均 Pending，主机与 Pod 地址为空。截止查询两秒超时，截止本地无正式训练日志、NCCL 回执或检查点。保留唯一作业 pt-p1rkzhq5 排队。首轮默认比较使用第 200 步的完整冻结 EVAL，在确认样本数和累计有效词元一致后才计算差值。[监督记录](/data/250010109/MoE_Router/experiments/1204_independent_qk/receipts/supervision.jsonl) · [worker 快照](/data/250010109/MoE_Router/experiments/1204_independent_qk/receipts/workers.txt)

12 月 4 日北京时间 04:42，初次作业 pt-p1rkzhq5 在第 0 步前失败。跨节点 4 MiB all-reduce 通过，但旧 RDMA 日志匹配器漏掉实际 NCCL RDMA Plugin v8 的 GDRDMA 通道。修复匹配器以识别插件通道并逐条校验跨节点 rank 对，旧 IB 格式仍可识别，Socket 和同节点回放仍被拒绝。预测修复后可越过原预检退出点。按研究者指示使用同一份模型与 A0 配置，在相同 2×2 H100 Reserved 拓扑重启。[回放回执](/data/250010109/MoE_Router/experiments/1204_independent_qk/receipts/rdma_replay_retry01.json)

北京时间 08:21，原作业终态及零检查点已确认。替代作业 pt-6u2k4dsx 获准，两节点各两张 H100 Reserved。新只读发布副本只改 RDMA 校验和启动记录目录，配置逐字节相同，旧作业回执保留。[重跑提交回执](/data/250010109/MoE_Router/experiments/1204_independent_qk/receipts/submit-e06-independent-qk-s17-r1-full-20261204T002056Z.json)

北京时间 08:23，替代作业 pt-6u2k4dsx 为 RUNNING。两节点四张 H100 实际通过 4 MiB NCCL all-reduce 和跨节点 GDRDMA 验证。正式训练已核实至第 12 步，累计 3,145,728 个有效词元。首步 NLL 12.144593，Q/K 纯交叉熵梯度有限非零。零步存档校验回执已生成。 [通信回执](/data/250010109/MoE_Router/experiments/1204_independent_qk/receipts/coord_retry01/d06fa830e5534e17a3d79b13ea333b81/rdma-receipt.json) · [正式日志](/data/250010109/MoE_Router/experiments/1204_independent_qk/formal/history.jsonl)
