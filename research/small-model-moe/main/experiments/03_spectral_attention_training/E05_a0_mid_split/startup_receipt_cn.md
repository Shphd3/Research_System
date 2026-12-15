# A0 中间层双路与四叶 Q/O 预训练提交回执

北京时间 2026-12-02 03:08:52 结束监督。平台结果 **NOT_SUBMITTED_AFTER_40MIN**，作业 ID **无**。创建请求获准 0 次，准入拒绝 20 次。

## 七项验收与真实数据预检

| 验收项 | 结果 | 直接证据 |
|---|---|---|
| 1. 拆分等价 | PASS | 最大绝对误差 2.384e-07，零门基准 logits 差为 0 |
| 2. 动态抽取和 DDP 重建 | PASS | 秩从 0 升至 1 再到 4，两个 CPU/Gloo 进程的有效权重校验和一致 |
| 3. 因果前缀 | PASS | 保留相同前缀并修改后缀，三个架构组合和三种对照路由的前缀最大误差均为 0 |
| 4. 硬 Top-1 | PASS | 两个测试层的未选叶任务梯度全部为 0，正交损失梯度独立检查 |
| 5. 恢复轨迹 | PASS | 重载后再更新一步的参数最大差 0 |
| 6. 参数计数 | PASS | 四个足尺模板的初始参数和激活参数账本通过 |
| 7. BF16 设备训练 | PASS | 在 H100 MIG 上两个足尺模板各 20 次更新均有限，峰值分配分别为 11.45 / 11.28 GiB |

原始硬路由的前缀最大差为 1.90735e-6。固定已选行的矩阵计算分块后，原 1e-6 验收阈值下实测为零。

真实预检使用最终配置、原始初态和 DCLM 的四条采样通道，运行在一个 39.5 GiB 的 H100 分区上。每个微批为 16×2,048，每次更新的 262,144 个有效目标及其掩码指纹逐步匹配 A0。新建的 L2–L5 在预检与正式入口均重算激活。另在缩宽模型上以四个 Gloo 进程检查了软路由和硬路由的梯度归约。

| 本地步 | 有效目标累计 | 训练 NLL | 裁剪前梯度范数 | 词元/秒 | 峰值分配 / 预留 GiB |
|---:|---:|---:|---:|---:|---:|
| 1 | 262,144 | 12.146187 | 3.7642 | 6,560 | 29.43 / 30.37 |
| 2 | 524,288 | 12.131773 | 3.6907 | 7,681 | 29.43 / 30.37 |
| 3 | 786,432 | 12.124256 | 258.0807 | 7,254 | 29.43 / 30.37 |
| 4 | 1,048,576 | 12.125563 | 58.7972 | 7,104 | 29.43 / 30.37 |
| 5 | 1,310,720 | 12.108164 | 23.7719 | 7,224 | 29.43 / 30.37 |

峰值预留后尚余 9.13 GiB。第 3 步的裁剪前梯度范数升高，裁剪阈值始终为 1.0。第 4 步 NLL 小幅回升，第 5 步低于首步。

| 首步梯度范数 | 语言损失 | 加权辅助损失 | 总损失 |
|---|---:|---:|---:|
| q_leaves | 9.0263689e-05 | 3.1321102e-07 | 9.0284862e-05 |
| o_leaves | 0.002598562 | 9.2925311e-06 | 0.002598786 |
| router | 0 | 0.0073455749 | 0.0073455749 |
| gamma | 0 | 0 | 0 |

在同卡、同初态的两段真实 EVAL 上，A0 与 γ=0.1 变体的八层 FFN 选叶逐项相同，4096 个位置的 622329856 个词表 logits 最大绝对差为 0。

γ=0.1 使语言损失能够更新 Q/O 叶的输出因子。初始化时四个叶输出都为零，交换其路由权重不会改变词表 logits。首步路由梯度全部来自负载均衡项，γ 自身首步梯度为零。A0 的首步有效学习率为零，参数从第二步开始移动。

## 与集群 A0 的逐项核对

正式参照为 `/data/250010109/MoE_Router/experiments/20261109_teacher_routing_signal_concentration/runs/A0/resolved_config.json`，SHA256 为 `873070c6e83ed0d462dc7d90b23d50e5dd5bd82c8f3e3e4a2f8f3e93579dda7d`。相同初态的母线长训使用 50B 词元。11 月 A0 对照及后续 A0_reference.yaml 对应本次的 3,815 步。

| 字段 | 集群 A0 | 提交配置 | 核对 |
|---|---|---|---|
| data.manifest | /data/250010109/training_data_views/dclm_pair_v1/manifest.json | /data/250010109/training_data_views/dclm_pair_v1/manifest.json | 相同 |
| sampler | ReferenceTopologyBlockSampler | ReferenceTopologyBlockSampler | 相同 |
| train window | 30000000000 | 30000000000 | 相同 |
| global valid targets/update | 262144 | 262144 | 相同 |
| valid token target | 1000079360 | 1000079360 | 相同 |
| world_size | 4 | 4 | 相同 |
| seed | 17 | 17 | 相同 |
| dtype | bfloat16 | bfloat16 | 相同 |
| max_steps | 3815 | 3815 | 相同 |
| micro batch | 16 | 16 | 相同 |
| gradient accumulation | 2 | 2 | 相同 |
| LR | 0.0003 | 0.0003 | 相同 |
| minimum/peak LR after warmup | 1 | 1.0 | 相同 |
| warmup | 1000 | 1000 | 相同 |
| schedule horizon | 190749 | 190749 | 相同 |
| weight decay | 0.1 | 0.1 | 相同 |
| betas | [0.9, 0.95] | [0.9, 0.95] | 相同 |
| eps | 1e-08 | 1e-08 | 相同 |
| grad clip | 1.0 | 1.0 | 相同 |
| first applied LR | 0 | 0 | 相同 |
| log cadence in steps | 1 | 1 | 相同 |
| eval cadence | 250 | 250 | 相同 |
| checkpoint cadence | 500 | 500 | 相同 |
| validation sequences | 1024 | 1024 | 相同 |
| evaluation microbatch | 2 | 2 | 相同 |
| FFN experts | 8 | 8 | 相同 |
| FFN width | 1536 | 1536 | 相同 |
| FFN top k | 2 | 2 | 相同 |
| FFN bias update | 0.001 | 0.001 | 相同 |
| shared KV across layers | False | False | 相同 |
| vocab_size | 151936 | 151936 | 相同 |
| hidden_size | 1024 | 1024 | 相同 |
| num_hidden_layers | 8 | 8 | 相同 |
| num_attention_heads | 16 | 16 | 相同 |
| num_key_value_heads | 8 | 8 | 相同 |
| head_dim | 128 | 128 | 相同 |
| rms_norm_eps | 1e-06 | 1e-06 | 相同 |
| rope_theta | 1000000.0 | 1000000.0 | 相同 |
| initializer_range | 0.02 | 0.02 | 相同 |
| rolling checkpoint retention | 2 | 3 | 用户指定 3–5，选择 3 |
| gamma |  | 0.1 | 新增中间层机制 |
| soft to hard gate, step |  | 572 | 新增中间层机制 |
| earliest eligible extraction |  | 763 | 需三个连续稳定窗口 |
| activation recomputation | False | [2, 3, 4, 5] | 仅新架构层重算激活，预检与正式入口一致 |
| model.split_attention.enabled | 关闭 | true | 与研究者锁定值一致 |
| model.split_attention.target_layers | 无此新增组件 | [2, 3, 4, 5] | 与研究者锁定值一致 |
| model.split_attention.fusion | 无此新增组件 | "smooth_gate" | 与研究者锁定值一致 |
| model.split_attention.gamma_init | 无此新增组件 | 0.1 | 与研究者锁定值一致 |
| model.split_attention.per_head_gate | 无此新增组件 | false | 与研究者锁定值一致 |
| model.split_attention.alpha_res | 无此新增组件 | 1.0 | 与研究者锁定值一致 |
| model.shared_kv_pool.enabled | 关闭 | false | 与研究者锁定值一致 |
| model.hier_qo_experts.enabled | 关闭 | true | 与研究者锁定值一致 |
| model.hier_qo_experts.target_layers | 无此新增组件 | [2, 3, 4, 5] | 与研究者锁定值一致 |
| model.hier_qo_experts.num_experts | 无此新增组件 | 4 | 与研究者锁定值一致 |
| model.hier_qo_experts.rank | 无此新增组件 | 8 | 与研究者锁定值一致 |
| model.hier_qo_experts.router_mode | 无此新增组件 | "annealed_gate" | 与研究者锁定值一致 |
| model.hier_qo_experts.top_k | 无此新增组件 | 1 | 与研究者锁定值一致 |
| model.hier_qo_experts.temperature_start | 无此新增组件 | 2.0 | 与研究者锁定值一致 |
| model.hier_qo_experts.temperature_end | 无此新增组件 | 0.5 | 与研究者锁定值一致 |
| model.hier_qo_experts.anneal_steps | 无此新增组件 | 572 | 与研究者锁定值一致 |
| model.hier_qo_experts.hard_after_steps | 无此新增组件 | 572 | 与研究者锁定值一致 |
| model.hier_qo_experts.ortho_loss_weight | 无此新增组件 | 0.0001 | 与研究者锁定值一致 |
| model.hier_qo_experts.load_balance_weight | 无此新增组件 | 0.01 | 与研究者锁定值一致 |
| rankone.enabled | 关闭 | true | 与研究者锁定值一致 |
| rankone.target_layers | 无此新增组件 | [2, 3, 4, 5] | 与研究者锁定值一致 |
| rankone.target_suffixes | 无此新增组件 | ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"] | 与研究者锁定值一致 |
| rankone.forward_mode | 无此新增组件 | "factorized" | 与研究者锁定值一致 |
| rankone.geometry_step_mode | 无此新增组件 | "grouped" | 与研究者锁定值一致 |
| rankone.expert_mutual_orthogonality | 无此新增组件 | false | 与研究者锁定值一致 |
| rankone.expert_scale_mode | 无此新增组件 | "fixed_at_extraction" | 与研究者锁定值一致 |
| rankone.strategy | 无此新增组件 | "direction_stability" | 与研究者锁定值一致 |
| rankone.step0_check | 无此新增组件 | false | 与研究者锁定值一致 |
| rankone.find_unused_parameters | 无此新增组件 | true | 与研究者锁定值一致 |
| spectral_monitor.enabled | 关闭 | true | 与研究者锁定值一致 |
| spectral_monitor.interval | 无此新增组件 | 250 | 与研究者锁定值一致 |
| training.architecture_metrics | 无此新增组件 | false | 与研究者锁定值一致 |
| rankone first eligible step | 无此新增组件 | 763 | 占总步数 20.00%，需满足阈值 0.99 |

首步评估是 32 段、65,536 个有效目标，正式过程使用冻结 EVAL 的 1,024 段、2,097,152 个目标。原 A0 在第 200 步有一次额外阶段评测和保存。后续每 250 步评测，每 500 步存盘，A0 里程碑另存。谱观测每 250 步落盘。TensorBoard 的 architecture_metrics 关闭，损失、谱和路由指标使用本地文件。

## 四卡提交与监督

- 开始时间为北京时间 2026-12-02 02:28:52，截止时间为 2026-12-02 03:08:52。
- 申请为 share-space / share-cluster / h100-4-reserved，单节点四张 H100 80 GB，88 vCPU、960 GiB，实例 n6ls.iu.i40.4。配置摘要为 `35428c19032c0fd74e4fa5deae26003adf65024e9330e57f9b24d78dda0057ef`。
- 正式命令为 `python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 train.py --config configs/a0_8l_mid_split_hier_qo_submit.json`。
- 正式输出目录为 `/data/250010109/MoE_Router/experiments/1202_a0_mid_split/runs/formal`。平台提交完整命令见收据包中的 submit_preview.txt。
- ACP 在创建阶段返回 HTTP 429 / MEMBER_QUOTA_EXCEEDED，成员剩余 0 GPU、0 vCPU、0 GiB。平台未分配作业 ID 或队列位置。正式训练步数为 0。P12 的只读检查也未解析出该工作区。

可在挂载项目盘的终端查询

```bash
bash /data/250010109/Research_System/Projects/small-model-moe/code/1202_a0_mid_split/rankone_split_attn_v1/check_progress.sh
```
