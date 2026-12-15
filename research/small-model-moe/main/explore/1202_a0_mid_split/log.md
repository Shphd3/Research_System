# 2026-12-02 · A0 中间层双路训练

[研究问题](../../problem_anchors/03_spectral_attention_training/anchor_cn.md) · [E05 协议](../../experiments/03_spectral_attention_training/E05_a0_mid_split/protocol.md)

运行前预测：数学等价拆分与因果前缀应通过原阈值。零初始化的叶输出会阻断首次语言损失对路由选择的梯度，但非零平滑门可给叶输出因子传递梯度，负载辅助损失也可能给路由传递梯度。分别测量。研究者本轮授权通过四道串行门禁后提交一个正式作业。源码附件 SHA256 为 f993de727a20ae810196609badbe875b4845760cf9df2d1b1158aab86e47e174。

门禁 1 七项全绿。起始工作副本缺少上游对照目录，已从原 zip 恢复；硬路由分派的 GEMM 行数受后缀负载影响，将已选行按固定块送入叶专家，保留原验收阈值。原始 1.90735e-6 的前缀误差复测为零。测试 2 为两进程 Gloo，测试 7 为本地 H100 MIG 3g.40gb 上两个足尺模板各 20 步 BF16。[完整回执](/data/250010109/MoE_Router/experiments/1202_a0_mid_split/audit/receipt/audit_results.json)

门禁 2 采用 A0 原生 50B 长训的 runs/formal/resolved_config.json，与同一作业的 configs/formal.json 全字段一致。190749 步含里程碑 prefix mask，首步 LR=0，采样器四条固定通道，每通道每步 32 段。保留原共同初态、非目标层、原生 FFN、CE 和校验。周期存档改保留 3 份。附件 20 步样例和 1B 消融运行另外有不同的预算。资产 dclm_pair_v1 与 checkpoint_moe_baseline_dense_aligned_initial_20261030 均可读。[逐项比较](/data/250010109/MoE_Router/experiments/1202_a0_mid_split/audit/a0_alignment.csv)

门禁 2 复核更正。10 月 31 日的 50B 记录是共享母线。11 月 11 日独立记录实际分别比较过母线与 A0；11 月的 arms/A0_reference.yaml 与真正 runs/A0/resolved_config.json 除运行时加入的 evaluation_root 外逐项相同。提交配置据此更正为 3815 步、1000079360 词元、250 步评测、500 步周期存档，峰值 LR 日程仍定义到第 190749 步。Top-1 从零基步 572 切入，最早允许抽取步为 763。留出集首次评测使用原 A0 的首 32 段，后续评测调用原始 1024 段 EVAL 评估器，输出到新作业。三个历史评测资产已检查。

预检经历。用母线对齐时，PyTorch 的单次生成器上下文在第二次反向重放报错，改为可重入的负载计数保护后完成五步；完全保存中间激活时，本机 MIG 在分块词表投影处报告 CUDA allocator 内部错误。最终 A0 版本只给新建的 L2–L5 重算激活，预检和正式共用同一设置。小尺寸四进程 Gloo 通过软路由、更新后及硬路由的逐参数梯度对照。原判定只使用绝对差，在约 1482 量级梯度处差 0.000122；逐元素以绝对和相对精度复核通过，参数最大相对 L2 误差低于 1e-7。

最终真实五步在 39.5 GiB H100 MIG 单卡分区完成，四条原始数据通道逐一重放，每步 262144 个标签的指纹全部命中。NLL 12.146187 → 12.108164，峰值分配 29.425 GiB、预留 30.373 GiB。第 3 步裁剪前范数 258.081。四进程 Gloo 在最终模型的三种路由阶段核对，最大逐参数相对 L2 差 1.19e-7 以内。首步路由总梯度 0.00734557，全部来自辅助损失；γ 首步梯度为零。临时预检目录已清理。[五步记录](/data/250010109/MoE_Router/experiments/1202_a0_mid_split/audit/real5_final/gate3.json)

2026-12-02 02:28:52 北京时间起开始正式四卡准入监督，使用 share-space / share-cluster / h100-4-reserved。首次创建返回 429 MEMBER_QUOTA_EXCEEDED，账户余量为零，未分配 ID。执行器按两分钟周期核对同名作业，保留所有已拒请求与平台答复；截止 03:08:52。[提交监督记录](/data/250010109/MoE_Router/experiments/1202_a0_mid_split/receipts/admission_history.jsonl)

准入等待期间，以缩宽八层 BF16 模型复核正式保存/恢复入口。将检测间隔压缩到每步后，全部 16 个 Q/K/V/O 投影完成动态抽取。保存、重载后下一步总损失与连续运行同为 4.43300343，所有参数最大绝对差为 0。[恢复回执](/data/250010109/MoE_Router/experiments/1202_a0_mid_split/audit/hybrid_resume.json)

使用正式 A0 初态及相同 H100 分区，直接比较真实 EVAL 的头两段。4096 个位置 × 151936 个词元，共 622329856 个词表 logits 的最大绝对差为 0，两种模型的 CE 均为 12.13376671 nat，八层 FFN 分配完全相同。该结果直接检验 γ=0.1 与零叶输出初始化下的零步接入。[逐项回执](/data/250010109/MoE_Router/experiments/1202_a0_mid_split/audit/native_vs_split_step_zero.json)

03:08:52 北京时间到达 40 分钟，监督已结束。共 20 次正式创建请求均在准入层被拒，最后一次作业列表核对也没有此名作业。没有作业 ID、队列位次或正式更新，没有取消作业。正式输出目录尚未创建。[完整回执](../../experiments/03_spectral_attention_training/E05_a0_mid_split/startup_receipt_cn.md) · [平台监督终态](/data/250010109/MoE_Router/experiments/1202_a0_mid_split/receipts/monitor_final.json)

### 09:06 北京时间 · 5090 Spot 与硬路由反传

研究者授权 E05 迁移到一台 4×5090 Spot，沿用 A0 完整 recipe，首先检查早期损失。预测初始训练损失接近同批 A0；当叶增量已产生差异，硬 Top-1 的直通估计应使纯语言损失能传至门控。用目标设备重跑原七项，记录实际每层路由与 Q/O 梯度，查看前 10–20 步的词元、损失和显存。原预检累计 5 步，正式 H100 轨迹此前未被创建。[协议](../../experiments/03_spectral_attention_training/E05_a0_mid_split/protocol.md)

09:09 北京时间，核对原 E05 源码与配置 SHA、A0 初态和数据资产，使用 PyTorch 2.8 / CUDA 12.8 在本机 H100 分区重跑七项，7/7 通过。独立任务梯度测试两层中，门控参数梯度范数 0.01894–0.23235，未选叶均为零。首次提交因旧工作区协议不识别 service_time_expression 在创建前退出。核对无同名作业后使用兼容入口，平台接受单节点四卡 5090 Spot 作业 pt-esxyog5r。为适应 32 GiB，采用八层激活重算，保持每卡微批、有效词元与学习率日程。[提交回执](/data/250010109/MoE_Router/experiments/1202_a0_mid_split/spot5090/receipts/submit-e05-a0-mid-qo-s17-5090-full-20261202T010952Z.json)

09:14 北京时间，独立用 2.8 / CUDA 12.8 在本机单 H100 分区重放四通道、五个真实 A0 批次。第 5 步损失 12.108202，对应 A0 12.103083。取更新后的模型和真实验证前缀 128 个词元，临时让四个目标层均执行硬 Top-1，单独对预测交叉熵求导。四层路由 down/up 范数范围为 2.14e-9–1.49e-7；L4 叶分配为 [0,53,21,54]，空叶 Q、O 的输出因子梯度均恰为零。该测量没有变更正式路由日程或模型参数。[真实前缀纯任务梯度](/data/250010109/MoE_Router/experiments/1202_a0_mid_split/spot5090/local_real5/hard_top1_task_probe.json)

09:33 北京时间，四张实体 RTX 5090、NCCL 和目标环境七项测试全部通过。作业 pt-esxyog5r 已核实 22 步。第 6 批四个 rank 各取 128 个真实词元强制硬路由，纯语言损失在所有 16 个 rank×层组合的路由器均有非零梯度，未选叶任务梯度为零。前 20 步同批对照 E05 11.60845、A0 11.57217，第 11–20 步均差 +0.03861 nat。正式日程在第 573 次更新切换，切换当步单独记录。作业继续运行。[本次验收与同批比较](../../experiments/03_spectral_attention_training/E05_a0_mid_split/spot5090_startup_cn.md)
10:24 北京时间，收到迁移授权时 Spot 已到 866 步，最近存档为 500。等待下一个完整里程碑交接，预期减少重算能提高吞吐，按实际计时核实。

四卡 H100 Reserved pt-afuj076m 已从第 1000 步恢复；原 Spot pt-esxyog5r 已 SUSPENDED，原日志至 1016。第 1001–1010 步两端掩码完全匹配，吞吐中位数 72309 → 105361 词元/秒（1.46×），峰值分配 42.84 GiB、预留 43.17 GiB。H100 七项通过。 [续训日志](/data/250010109/MoE_Router/experiments/1202_a0_mid_split/h100_resume_1000/formal/history.jsonl)
