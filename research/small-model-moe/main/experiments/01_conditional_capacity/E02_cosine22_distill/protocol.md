# E02 · 共享基座、去公共余弦路由与连续蒸馏

归属 [条件容量 Anchor](../../../../main/problem_anchors/01_conditional_capacity/anchor_cn.md)。同等学生参数预算和激活宽度下，这套深层结构和教师监督能否降低真实长尾预测误差？

A0 共 507,988,992 个参数。E02 浅四层复用 A0，深四层每层共享宽 1,024，22 个宽 512 的细专家选 4 个。所有层每 token 激活宽为 3,072。深层路由先减前一步结束后更新的全局均值（首步零，首次全量赋值，随后 EMA 0.99），再以可学习温度计算余弦。负载偏置只用于选专家，选中的原始分数经 softmax 加权。L7 与 Qwen3-0.6B L27 均取块后、最终 RMSNorm 前的残差。逐微批在有效位置中心化，监督线性投影后的余弦。学生 CE、全词表 KL、方向损失权重分别为 0.8、0.2、0.05。

复用 A0 初态、优化器、有效位置掩码和采样顺序。深层划分复用全部原始专家神经元，细路由重新初始化。种子 17，四卡每卡每微批 4 条、累积 8 次，全局常规更新 262,144 个有效目标。50B 为上限，沿用历史精确 token 边界。教师只参与训练；报告学生 NLL 与教师编码耗时、端到端吞吐。

**AI 建议。** 在 500M、1B、3B 上对 A0、HD4-Oracle、Narrow896 逐位置对齐，整体、稀有词和十档 SAE 各报学生减对照 NLL，按序列配对 bootstrap。若稀有词与低频档持续改善且整体未受损，保留组合；若仅整体改善或多档区间跨零，暂缓长尾机制结论。最强竞争解释是教师软目标本身带来收益，后续固定架构关掉蒸馏可区分两者。本轮仅提交组合版本。

运行目录在 `/data/250010109/MoE_Router/experiments/1130_cosine22_distill`，入口 `release/run_acp_worker.sh`，代码版本见 `release/release.json`，证据见 `evidence/`，训练与评测写入 `runs/formal/`。输入资产为 `dclm_pair_v1`、`checkpoint_moe_baseline_dense_aligned_initial_20261030`、`model_qwen3_0p6b_base_official_a5`、`dataset_teacher_routing_dev_eval_20261109` 和 `analysis_v62_a0_frequency_baseline_20261126`。

启动回执：Reserved 作业 `pt-ug0y46ie`，两节点各两张 H100 80GB；四个 rank 从第 3 步恢复，已核验第 7 步。实测与停机凭证在执行目录的 `evidence/startup_verified.json` 和 `evidence/narrow_stop.json`。
