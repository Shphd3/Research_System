# V7 d384 初始值读出复用，单卡 10B

[主问题](../../problem_anchors/12_attention_update_allocation/subanchors/12_15_qk_interference_anchor.md#joint21) · [短跑前序](../1221_readout/log.md) · [构建程序](../../../../../Projects/small-model-moe/code/1222_v7reuse/build.py) · [原 Base](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/certificate.md) · [新目录](/data/250010109/MoE_Router/experiments/1222_v7reuse/d384/)

12 月 22 日提交前。星宇要求只训练读出复用版，与 V7 Base 原长训同计划。停止刚启动的 pt-ufot2l0m 并确认 SUSPENDED、Worker Deleted。保留其全部输出。已有 om-6s6pdxbf 是唯一 Base 对照，不再训练另一份 Base。短跑两臂已通过首步和重新读档，复用臂最后看到 81 步，原生臂 10 步。短跑双值注意力分块参数与长训不同，故另开目录从原种子起步。先前观测不能作为本轮正式结果。账户内另两项 V7 训练不动。

只用一个 share-cluster H100 Reserved。复用刚核过的两个资源池与共享挂载，01g-02 有等待配额记录，不并行提交。shphd-lite-0911 及 Base 原 Torch 2.8 cu128 层。dclm_gpt2_v6_long_20261219、hrj_gpt2_tokenizer_1219 原目录严格可读，运行时检查三份数据完整摘要、初始模型和首批哈希。V7 Base 原训练程序，L3、6、9 沿用 L2、5、7 的门前 V0 读出，梯度回流，其他路径不动。与原版完全相同的 H100 兼容层。每步 128 × 1024，微批 8 累积 16，130944 有效目标。seed 42，AdamW/Muon，200 步预热到 0.0006，余弦日程 76294 步。首步在本任务内验证有限更新、计数、TB、断点往返才继续。每 100 步滚动，原节点另存权重含末步。250 步和每 500 步评估相同 1024 行，末步 4096 行。JSONL、TensorBoard 与 checkpoint.pt 保存在 run_reuse。

AI 测前预测。若重复聚合有冗余，同输入预算验证损失接近，去掉启动编译与评估开销的通常步时下降。若重读有用，后期质量可能变差。沿用短跑探索阈值作参考，同步差至多 +0.002 nat 且中位时间改善至少 1%，另列末步全量与同段有效吞吐。新轨迹没有 1750 步验证，不复用旧三点判据。在不同时间和物理卡上，微小速度差可能来自硬件。单种子不足以推断普遍收益。

北京时间 11:14:18，已提交 pt-fod4h3zg。[执行记录](/data/250010109/MoE_Router/experiments/1222_v7reuse/d384/receipts/certificate.md) · [提交回执](/data/250010109/MoE_Router/experiments/1222_v7reuse/d384/receipts/submit-v7-reuse-d384-1h-1222-20261222T031416Z.json)。平台确认单进程、单卡 Reserved，实际脚本等于预览，仅执行复用版。

11:17:18 启动观察结束。[平台 STARTING](/data/250010109/MoE_Router/experiments/1222_v7reuse/d384/receipts/031718.json)，[Worker Pending](/data/250010109/MoE_Router/experiments/1222_v7reuse/d384/receipts/031718.workers)。尚无新损失，保留此 ID。
