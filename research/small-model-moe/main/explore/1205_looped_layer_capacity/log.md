# 稠密单块循环模型的容量与长尾预测

[Anchor](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [本轮协议](protocol_cn.md)

## 2026-12-05 启动前预测与授权

研究者要求用两节点各两张 H100 Spot，把导师的 Experiment 1 主跑及首次加轮对照跑完，持续看护并交付图。下一轮在图后讨论。AI 跑前预测为 `R=2` 从共同平台检查点续训时，同词元总体 NLL 优势达到 0.01 nats/token，低频目标有同向收益。若固定 R=1 继续训练可追平，则当前平台判据不足以说明新增循环的收益。预测与上游结果状态分别保留。

- 上游代码固定 `39db17db0cf5cf7ea7b709efedc32a129bcbca1e`。复用模型、数据打包语义、增长与停止规则、首轮对照和 SVD。
- 集群执行目录为 `/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1`。训练实现位于 `Projects/small-model-moe/code/1205_looped_layer_exp1`。
- 计划记录本集群原始数据与 GPT-2 词表的来源、指纹、完整训练与留出数量、首步和恢复验证、作业回执及作图证据。

### 2026-12-05 06:28 UTC · ACP 接受提交

- 本集群源资产 `dclm_gpt2_loop_exp1_source_20261205` 通过严格读权限核验。训练源为本地 DCLM global01 原始压缩分片。留出源为同一官方上游版本 `a3b142c183aebe5af344955ae20836eb34dcf69b` 的 global10/local9 第 0 个压缩分片，独立于训练源。以原始压缩分片为排序和读入边界，PPU 用 `part-*` 打包，跨平台的数据序列边界及数值重放未证实相同。已独立制备指定 1024 个留出序列；训练数据继续制备。
- 生产端加入 JSONL 与 TensorBoard 全局 NLL、累积目标、词频组、原定谱记录和 Spot 恢复。固定 R=1 对照匹配 R=2 的调度，保留等 token 对照。CPU 小尺寸检查在已验证的 protobuf 配置下通过 R=1→2、保存、分叉、目标计数和相同学习率。
- SCO 旧兼容代理解析 workspace 字段失败（作业未创建），确认列表无重名后只修复该响应字段的兼容。`pt-314hz13u` 正式提交，最初 `STARTING`。原始回执为 `receipts/submit-loop-layer-exp1-spot-01-20261205T062822Z.json`。正式指标需要等待实卡、四 rank 和数据冻结的回执。

### 2026-12-05 06:35 UTC · 等待 Spot 双节点配额

平台 worker 事件 `receipts/events-01-master-verified.json` 显示 `FailedScheduling`，需要每节点 2 张可调度 GPU。两个 worker 尚未落位，正式更新尚无。保留队列，继续准备输入并监督本作业。GPT-2 词表大小 50,257、EOT 50,256 已实读核对，冻结全球留出分片前 1024 序列共 4,194,304 个有效目标，其中 EOT 3,380 个。

### 2026-12-05 07:11 UTC · 确认平台停止规则与条件资源后备

研究者确认本轮单独跑清楚循环平台，保留平台检查点，随后讨论通过 RankOne 等增加容量改善长尾。原四卡若实在无法分配则允许两节点各一卡 H100 Spot。四卡队列继续观察满一小时。已核实后备规格 `n6ls.iu.i40.1` 为每节点 1 张 N6LS-80G-SXM5，并冻结后备 `release_02`。未提交第二份并发作业。

### 2026-12-05 07:30 UTC · 切换到授权的两节点各一卡

四卡 `pt-314hz13u` 持续一小时处于 STARTING，两个 worker 未分配；调度回执 `events-01-master-0728.json` 为 GPU 数不足。原作业已停止并核实为 SUSPENDED，未发生训练更新。替代 `pt-oilj183d` 已接受。实际运行版本 `release_02_slim` 删去失用的 PPU 命令、Trackio 和重复原始源码副本，保留 DCLM 数据语义、模型、全局批、平台与对照参数。A0 已核对的做法为有计数的 DDP、最后微批同步、原子完整状态、同目标坐标记录。本次保留导师自己的数据与模型接口，不使用 A0 的 Qwen3 词表和固定 lane 打包。两 rank CPU 比对精简前后主跑与其对照，逐点损失、加轮事件及 LR 一致。

### 2026-12-05 08:41 UTC · 两卡后备仍待分配

`pt-oilj183d` 已排队约 71 分钟，仍为 STARTING，无 pod 或实卡回执。`events-02-master-0820.json` 与 `events-02-worker-0820.json` 的 HTTP 200 响应均显示每节点 1 张 GPU 调度不足。数据已制备 11,020,179,798 个材料词元，剩余由本作业两 worker 制备并冻结。无正式指标，保留队列及单一监控，不创建重复作业。

### 2026-12-05 09:28 UTC · 改为本地实卡并补齐输入

研究者要求优先本地训练。`pt-oilj183d` 的两个 worker 均 Pending，原作业无实卡回执和任何更新。已停止作业，保留平台回执以免本地和集群跑出两条主轨迹。当前可见一个 H100 MIG 3g.40gb，CUDA 12.8、PyTorch 2.8.0；本地按协议做真实数据的更新与恢复检查，并继续完成同一数据清单。

### 2026-12-05 本地资格与连续前缀

本地 H100 MIG 上真实 DCLM 首次 R=1 更新有限损失 11.0622，每步 262,144 有效目标。由第 2 步完整状态恢复后 R=2 有限损失 11.0880。首次测试每卡微批 4、累积 16，跨 R=2 恢复验证通过。正式轨迹使用 `release_local_01`，加入经过资产校验的确定性前缀衔接，在首次评估前核对并启用完整数据清单。

### 2026-12-05 09:34 UTC · 本地正式优化已启动

已核验 `dclm_gpt2_loop_exp1_prefix_20261205`，起始 336,097 条可用训练序列和固定 1024 条留出序列。正式目录 `main/` 的第 1 步已写入 NLL 11.062188、全局梯度范数 5.207565、262,144 有效预测目标，轮数为 1；step0 基线 SVD 已存。实卡和正式代码分别见 `receipts/local_device.json`、`receipts/release_local_01.sha256`。同一轨迹仍在训练，平台和最终图待后续。

### 2026-12-05 10:25 UTC · 首次留出评估故障与恢复

完整训练材料为 20,094,785,769 个 GPT-2 token、4,905,875 条训练序列，清单 SHA-256 为 `f99e16672cb82c9633b5d8e658b5e9089d9cc82869fe49ea7fd56a89067392`。在首次留出评估之前，完整清单与起始前缀、留出序列均通过一致性核对。第 1000 步更新有限，首次评估在交叉熵申请显存时报 NVML/CUDA allocator 断言。排查发现加入前缀检查时把装饰器挂在了数据检查上，留出计算积累了计算图。修复仅把 `torch.no_grad()` 放回留出前向，冻结 `release_local_02`。从已提交的第 900 步完整滚动检查点恢复，以相同数据游标重放 901–1000 并执行原评估。已失败分段的 TensorBoard 文件保留，图表读取同轨迹恢复日志，删除回滚区间的旧重复采样。

### 2026-12-05 10:33 UTC · 第一完整留出评估与恢复验收

第 1000 步的重放与失败前分段都计 262,144 个有效目标。训练 NLL 从 5.4982256 到 5.4981984，相差约 0.0000272 nats/token。随后同一步的留出 NLL 为 5.6041013（4,194,304 个目标），低频组 11.4270567（80,176 个目标），中频 10.3844467（201,706 个目标），高频 5.2386507（3,909,042 个目标），文档标记 4.8573723（3,380 个）。样本数核对通过，检查点、谱和 TensorBoard 均落盘。证据见 `receipts/local_eval_001000_verified.json`。已恢复持续 R=1，单个预热期评估点不能判断平台与长尾收益。

### 2026-12-05 14:04 UTC · 本地宿主更换与两节点恢复

本地宿主已更换，训练进程不存在。正式最后记录第 4210 步，检查点到 4200。第 4000 步全量留出 NLL 为 4.663321，低频组 9.094662（80,176 个目标），R=1。研究者授权本地不行时提交两节点各一张 H100。已经固定 4200 步状态并进行 GPU 数变换验证，逐张量核验模型和优化器，训练游标由单 rank 的 67,200 个微批改为两 rank 的 33,600 个微批，全球序列索引为 268,800。第一个全球 64 序列批次的所有 token 相同。槽位变化后的轨迹还需实卡、跨节点通信、正式优化和完整评估核验。

ACP 已接受续训作业 `pt-zjva74qf`（14:04:21 UTC），路径见本次回执。旧本地日志为失败分段，须以恢复分段的最新事件为进度根。

### 2026-12-05 15:23 UTC · 两个实卡 rank 正式续训

`pt-zjva74qf` 两个节点各有一张完整 NVIDIA H100 80GB，PyTorch 2.8.0/cu128。各 rank 的实际 all-reduce 与两 rank 断点资格检查通过。两卡从 4200 步进入正式 R=1。第 4201 步有限训练 NLL 4.41333866，目标数 262,144，累计 1,101,266,944，首步日志已持久化。首个续训后的完整评估仍按原日程在第 5000 步。

### 2026-12-05 15:31 UTC · 第 4700 步后的 Spot 抢占

`pt-zjva74qf` 的 master 事件由 lepton-core-scheduler 报 `Evicted / has been preempted by job`，kubelet 停止 PyTorch 容器，两个 worker Deleted，作业 FAILED。上一次真实训练记录至第 4700 步和 1,232,076,800 个目标。第 4700 步完整检查点加载通过，确认保有 R=1 和前四个评估点，优化器及模型张量均存在。原轨迹无需改变设置，从同一两节点 Spot 配置恢复。第 5000 步未评估。

同配置恢复作业 `pt-qzkvxskn` 已接受，验证从第 4700 步进入正式更新并完成第 5000 步留出评估。

### 2026-12-05 15:38 UTC · 研究者选定单节点两张 RTX 5090 Spot

H100 补投的两个 worker 仍 Pending，正式进度和完整检查点仍为 4700。研究者授权改用 `5090-2-spot` 续训。复核输入 `dclm_gpt2_loop_exp1_source_20261205`、`dclm_gpt2_loop_exp1_bins_20261205` 和 `loop_exp1_acp_step4700_recovery_20261205` 的严格访问检查。执行端改用单节点 `torchrun`，保留两 rank、微批 4、累积 8 和原训练计算。预期首个正式更新为第 4701 步，累计 1,232,338,944 个目标。第 5000 步预期覆盖相同 4,194,304 个留出位置，随后应有下一次有限梯度的正式更新。

### 2026-12-05 15:40 UTC · ACP 接受双 RTX 5090 续训

已确认 `pt-qzkvxskn` 为 SUSPENDED 且两个 worker Deleted。第 4700 步完整检查点 SHA-256 为 `308e6bdf8bbbcfd2311d8868a6e4638502cd518da8d5150abb787bf2c508f51d`。新作业 `pt-akq7saan` 于 15:40:46 UTC 接受，单节点两张 RTX 5090 32GB Spot。冻结版本 `release_acp_5090_resume`，实卡检查和后续评估待监控。 [提交回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/submit-loop-layer-exp1-spot-05-5090-20261205T154046Z.json)

### 2026-12-05 16:00 UTC · 首个 5090 作业被抢占

`pt-akq7saan` 获得同一节点两张 RTX 5090。PyTorch 2.8.0/cu128 和实际 NCCL all-reduce 已核实。工程首步训练 NLL 11.062189，四序列留出 NLL 11.050384。恢复后第二步训练 NLL 11.067069，留出 NLL 11.047316。两个阶段的完整检查点、全局目标计数以及 TensorBoard 都从持久文件复核通过。平台在 16:00:31 抢占 Pod，尚未进入正式主跑。复用同规格工程结果，下一次仍从第 4700 步接续并监看第 5000 步。 [工程核验](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/qualification-rtx5090-2.json) · [抢占事件](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/events-05-5090-terminal.json)

### 2026-12-05 16:02 UTC · 原规格再次续训

ACP 接受替换作业 `pt-3ms71rl7`。旧作业已 FAILED，本轮复用已完整核验的同配置工程结果，并在正式启动时再次核对实卡和 all-reduce。主轨迹仍只接第 4700 步。 [提交回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/submit-loop-layer-exp1-spot-06-5090-20261205T160259Z.json)

### 2026-12-05 16:35 UTC · 双 5090 正式续训

`pt-3ms71rl7` 实际使用同节点两张 RTX 5090，两 rank NCCL all-reduce 通过。正式训练从 4700 步恢复，首个有效更新 4701 的训练 NLL 为 4.3750768、梯度范数 0.4435488、学习率 0.0003，累计 1,232,338,944 个目标，每更新 262,144。R=1。两 rank 仍是各自每步 8 × 4 序列。 [启动日志](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/coord-06/session-ecw6tr9t/main-node0.log) · [正式指标](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/main/log.jsonl)

### 2026-12-05 16:41 UTC · 第 5000 步全量留出与评估后更新通过

`pt-3ms71rl7` 在 R=1 的 1,310,720,000 个训练目标处完成固定留出评估。整体 NLL 4.5383947（4,194,304 个目标），低频 8.7218816（80,176），中频 8.0602540（201,706），高频 4.2717763（3,909,042），文档分隔符 3.4813365（3,380）。K/V 谱文件和第 5000 步 TensorBoard 标量均已落盘。后续第 5010 步训练 NLL 4.4443566、梯度范数 0.4510042，目标计数与 TensorBoard 复核通过。主轨迹继续按原平台规则推进。 [验收回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/rtx5090-step5000-verified.json) · [训练与留出阶段图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/01_training_quality.png) · [训练和 K/V 诊断图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/02_training_and_kv_diagnostics.png)

### 2026-12-06 02:06 UTC · 平台状态复核与分频曲线

作业 `pt-3ms71rl7` 正在运行，复核时最近完整检查点为第 29,530 步。R=1 在第 17,000 步（4,456,448,000 个训练目标）触发平台，前 5,000 步整体留出 NLL 从 4.389262 降至 4.382239，改善 0.007024，平台检查点 `main/plateau_R1.pt` 已写出。R=2 已完成 12,000 个阶段更新，最近留出评估为全局第 29,000 步（7,602,176,000 个训练目标）。与第 24,000 步相比，整体留出 NLL 从 4.088928 降至 4.029814，改善 0.059114，仍高于触发阈值 0.01。低频组同期从 7.486493 降至 7.261373，近期第 27,000 步曾到 7.087761。低频组包含训练语料中出现次数最少的 16,728 种已见词元，每次留出评估固定 80,176 个位置，全集 4,194,304 个位置。固定 R=1 配对分支尚无评估记录。

本地宿主重建后恢复同一作业的后台监控。新增两张按累计训练目标对齐的图，保留所有留出评估散点、近段放大和加轮即时评估。 [整体曲线](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/03_overall_loss.png) · [低频曲线](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/04_low_frequency_loss.png) · [留出数据](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/heldout_points.csv)

### 2026-12-06 02:20 UTC · 切换单节点四张 RTX 5090 与教师 SAE 评估

研究者明确授权停止当前双卡作业，原轨迹改用四张 RTX 5090 Spot 续训。R=2 已在第 30,000 步写出平台检查点，随后加到 R=3。切换前先固定最近完整状态，停旧后复核最终落盘更新。新拓扑拟为四 rank、每 rank 微批 2、每步累积 8，保持每个累积位置共 8 条序列、每更新 64 条序列及原游标。预期首步恢复后目标计数正常，继续原平台与配对计划。

研究者要求额外评估教师 SAE 低频特征激活时的下一词预测。AI 跑前预测为，同训练目标数的固定 R=1 对照建立后，R=2 在这一组的 NLL 更低。替代解释是继续优化带来相似的下降，或整体语言模型改善均匀覆盖这组与普通上下文。先冻结教师、频率分组与评价位置，再回放已有检查点。该评估独立于训练优化与原平台规则。

### 2026-12-06 02:25 UTC · 单节点四卡提交与冻结教师评估输入

旧作业 `pt-3ms71rl7` 已到 SUSPENDED，worker Deleted。最终完整断点第 30,080 步、R=3，累计 7,885,291,520 个训练目标。R=2 在 30,000 步的留出 NLL 为 4.038303，过去 5,000 步下降约 0.000086，触发加到 R=3。新作业 `pt-plvcxe4q` 于 02:25:11 UTC 接受，单节点四张 5090 Spot。严格核验的输入资产为冻结 DCLM 与 `loop_exp1_acp_step30080_snapshot_20261206`。四 rank 下一批 64 条序列与两 rank 完全相同，见 `recovery_4x5090/receipt.json`。 [提交回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/submit-loop-layer-exp1-spot-07-4x5090-20261206T022511Z.json)

教师评估使用已严格核验的官方 Qwen3-0.6B Base、官方分词器和 E16 末层 MLP 输入 SAE，评估规则见协议。现有一张本地 H100 MIG 用于只读标注和回放，输入为冻结 DCLM 和已完成的 4700、17,000、30,000、30,080 步状态，标注和回放保存在 `teacher_sae/`。固定 R=1 的原对照与后续主线共用同一标注。 [评估脚本](/data/250010109/Research_System/Projects/small-model-moe/code/1205_looped_layer_exp1/teacher_sae_loop_eval.py)

本地教师评估初次加载时，镜像内的 FlashAttention 扩展与挂载 PyTorch 的 ABI 不匹配，尚未生成标注。只在本地评估进程禁用该可选扩展，使用既定 PyTorch SDPA 重跑，训练端无变更。

重试时文本模型间接加载的旧 torchvision 也与运行层不兼容。对本地纯文本进程排除这一可选依赖后，Qwen3Model 导入复核通过，再启动标注。教师、SAE、语料与频率公式一致。

### 2026-12-06 02:34 UTC · 四卡开始正式更新

`pt-plvcxe4q` 的同节点四张 RTX 5090 和 NCCL 四 rank 均核验通过。第 30,081 步工程短评估有限，4 条序列、16,384 个目标、留出 NLL 4.028393。正式第 30,081 步 R=3 训练 NLL 3.833080、梯度范数 1.457504，每次更新 262,144 个目标。 [正式启动回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/rtx5090-4-formal-start.json)

### 2026-12-06 02:36 UTC · 教师 SAE 掩码落盘

256 条校准训练序列有 964,939 个可对齐前缀。选中 5,837 个 SAE 特征，校准命中数范围 32–86。正式留出 4,194,304 个预测位置中，对齐 3,844,368 个（91.66%），低频激活覆盖 1,016,983 个。精确匹配两组各 803,594 个位置，逐目标 ID 分布相同，原低频词元分组与教师筛选交叠 31,625 个目标位置。已注册 `annotation_loop_exp1_teacher_sae_20261206`，严格访问复核通过。 [标注清单](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/teacher_sae/labels.json) · [掩码审计](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/teacher_sae/mask_audit.json)

### 2026-12-06 02:39 UTC · 教师 SAE 条件预测回放

4 个实际保存的训练点与 3 个同权重切换轮数的探针均完成，分母与冻结掩码一致。全量标注组从 R=1 平台第 17,000 步的 4.529622 降至 R=2 平台第 30,000 步的 4.074775，改善 0.454847 nats/token。在同目标 ID 配对组中，低频激活改善 0.414390，未命中组改善 0.414191，差 0.000199。第 17,000 步直接加轮将标注组 NLL 升至 5.844958。在第 30,000 步的 R=2 已训练权重上只执行一轮的 NLL 为 5.561290，执行两轮为 4.074775。这组相同权重的比较测到已有模型使用第二轮的作用。固定 R=1 同训练量结果仍待主跑后的原配对阶段。

四卡正式作业继续 R=3。训练端配置已核对会在下一次完整留出评估读入冻结掩码，并让两分支记录相同分组。此刻还未到换卡后的首个全量评估点 31,000。 [教师 SAE 曲线](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/05_teacher_sae_context_loss.png) · [逐点数据](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/teacher_sae_points.csv) · [回放比较](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/teacher_sae/comparisons.json)

### 2026-12-06 02:57 UTC · 共同平台起点的配对 loss 图

以第 17,000 步 `plateau_R1.pt` 为共同起点。固定 R=1 与切换 R=2 的配对区间均定义为后续 13,000 次更新，即 3,407,872,000 个有效训练目标。两臂采用相同数据顺序、学习率与留出位置。图中 x=0 的菱形标出改用 R=2 后、后续更新前的实测。已收录 R=2 的 13 个整体留出评估点，教师 SAE 曲线使用能回放的留出点。相对于起点，R=2 端点整体 NLL 下降 0.343936，教师 SAE 标注组下降 0.454847。固定 R=1 尚未启动，现有作业将在自适应主跑结束后自动启动该分支，图与 CSV 随实际评估补齐同词元差值。 [配对图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/06_paired_r1_r2_loss.png) · [配对数据](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/paired_r1_r2_loss.csv)

### 2026-12-06 · 固定 R=1 四卡并行续训

研究者授权另起单节点四张 RTX 5090 Spot，让固定 R=1 与现有主跑同时进行。对照从第 17,000 步的平台完整状态开始，共续训 13,000 次更新，到第 30,000 步停止。教师 SAE 组、DCLM 清单、学习率和数据顺序沿用配对协议。实际输入资产为 `loop_exp1_plateau_r1_20261206`、`loop_exp1_plateau_r2_20261206`、`dclm_gpt2_loop_exp1_bins_20261205` 与 `annotation_loop_exp1_teacher_sae_20261206`，下一全球批和两 CUDA rank 切四 rank 前后逐 token 相同。沿用已通过的四卡资格，正式进程重新核验通信和留出指标。AI 跑前预测仍为等训练量下 R=2 的教师 SAE 组 NLL 更低，并比较同目标 ID 对照的改善。 [并行对照预检](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/fixed_r1_parallel_preflight.json)

R=2 在北京时间 10:17:54、第 30,000 步触发平台。该阶段执行了 13,000 步；整体留出 NLL 在第 25,000 到 30,000 步仅从 4.038389 降至 4.038303，改善 0.000086，低于 0.01。R=2 相较 R=1 平台仍改善 0.343936，主跑因此进入 R=3。

固定分支 `pt-gwqj5214` 已于 03:04:04 UTC 由 ACP 接受。原主跑 `pt-plvcxe4q` 继续 R=3。固定分支的训练日志和断点写入 `fixed_r1_parallel/`，端点验证完成后可供原作业复用。监控每分钟读取两个作业及其持久指标，并更新两臂同图。 [固定分支提交回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/submit-loop-layer-exp1-fixed-r1-spot-01-4x5090-20261206T030404Z.json)

### 2026-12-06 03:40 UTC · 两个四卡作业同时正式训练

固定 R=1 的 `pt-gwqj5214` 已获得同一节点四张 RTX 5090，并通过四 rank all-reduce。第 17,000 步全量起点评估整体 NLL 4.3822388（4,194,304 个目标），教师 SAE 低频组 NLL 4.5296257（1,016,983 个目标），匹配组各 803,594。第 17,001 步固定 R=1 写出训练 NLL 4.1508198、梯度范数 0.5080680，LR 0.00003，每步 262,144 个目标。主跑 `pt-plvcxe4q` 同时继续 R=3。 [固定分支正式启动验收](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/fixed_r1_parallel_verified.json)

### 2026-12-06 03:52 UTC · 第一个同训练量的正式配对点

固定 R=1 已完成第 18,000 步全量评估。两条分支均从共同起点训练 262,144,000 个额外有效目标，留出集合均有 4,194,304 个位置。固定 R=1 整体 NLL 4.390490，R=2 整体 NLL 4.387991，差 R=1 减 R=2 等于 0.002498。实测到位的日志逐点核对了学习率、每步预测目标和累计训练目标。固定分支在此点也记录教师 SAE 指标，R=2 在这一历史更新量的教师标注读数缺失。第一阶段平台端点第 30,000 步的配对继续等待固定分支到达。两个作业均在 RUNNING。 [第一组配对回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/fixed_r1_parallel_verified.json) · [同词元配对曲线](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/06_paired_r1_r2_loss.png)

### 2026-12-06 · 固定 R=2 平台后续训与三张分叉图

研究者授权第三项独立作业，单节点四张 RTX 5090 Spot。固定 R=2 从第 30,000 步的 `plateau_R2.pt` 恢复，沿用学习率 0.0003，关闭增长，首段到第 35,000 步，包含 1,310,720,000 个额外目标。复用原主线上 30,000 步之前的同一全局样本游标。输入资源 `loop_exp1_plateau_r2_20261206`、`dclm_gpt2_loop_exp1_bins_20261205`、`annotation_loop_exp1_teacher_sae_20261206` 严格核验通过。预期先复现第 30,000 步的总体 NLL 4.038303 和教师 SAE 组 NLL 4.074775。科研读数使用其后完整一窗的三种 NLL；竞争解释是总体平台时低频仍能通过固定两轮继续改善。 [预检回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/fixed_r2_parallel_preflight.json)

ACP 于 04:15:16 UTC 接受固定 R=2 作业 `pt-14w8flrg`。主跑和固定 R=1 继续原轨迹，监控新增固定 R=2 的独立状态。初版三图包含现有全部实测历史。17,000 与 30,000 步标出共同分叉检查点及加轮即时评估，教师 SAE 曲线保留缺测间隔。 [提交回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/submit-loop-layer-exp1-fixed-r2-spot-01-4x5090-20261206T041516Z.json) · [全量](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/07_forks_overall_loss.png) · [低频词元](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/08_forks_low_token_loss.png) · [教师 SAE](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/09_forks_teacher_feature_loss.png)

### 2026-12-06 04:24 UTC · 固定 R=2 恢复通过

`pt-14w8flrg` 使用同一节点四张 RTX 5090，四 rank all-reduce 通过。第 30,000 步全量起点 NLL 4.0383030（4,194,304 位置），低频词元 NLL 7.2660678（80,176 位置），教师 SAE 低频上下文 NLL 4.0747696（1,016,983 位置）。从 R=2 平台恢复的首个有效更新为第 30,001 步，训练 NLL 3.953719、学习率 0.0003、每步 262,144 个预测目标。主跑、固定 R=1 与固定 R=2 均在正式优化。 [固定 R=2 启动验收](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/fixed_r2_parallel_verified.json)

### 2026-12-06 04:39 UTC · 固定 R=2 首个续训评估与三图刷新

固定 R=2 从共同平台点继续训练 1,000 步，在第 31,000 步完成全量留出评估并持续优化。相对 30,000 步起点，整体 NLL 由 4.0383030 降到 4.0316279（4,194,304 个目标），低频词元 NLL 由 7.2660678 降到 7.1100555（80,176 个目标），教师 SAE 低频上下文 NLL 由 4.0747696 降到 4.0462680（1,016,983 个目标）。这三个固定 R=2 续训评估均已接入三张独立曲线。三项作业仍由同一监控器跟进。第 35,000 步的 5,000 步窗口待训练完成。 [评估回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/fixed_r2_parallel_verified.json) · [全量](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/07_forks_overall_loss.png) · [低频词元](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/08_forks_low_token_loss.png) · [教师 SAE](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/progress/09_forks_teacher_feature_loss.png)

### 2026-12-06 容量判据复核与 5090 完成回执

本次用已有评估记录检验新增循环是否仍带来可用的长尾收益。ACP 同账号运行列表中，Loop 主跑 `pt-plvcxe4q` 是唯一仍运行的四张 RTX 5090 作业。固定 R=1 `pt-gwqj5214` 和固定 R=2 `pt-14w8flrg` 分别在 30,000、35,000 步完成，经平台终态、`end` 指标、`final.pt` 及完成回执交叉核实。

- 等训练量的最终配对用固定轮数减加轮损失。第 30,000 步，R=2 相对固定 R=1 的全量、低频目标、教师 SAE 低频上下文 NLL 优势分别为 0.315486、0.782824、0.429465。第一处分叉的学习率爬升对齐，主轨迹历史 R=2 使用两卡、固定 R=1 使用四卡，维持相同全局更新配置。教师 SAE 在这一对照只有端点可配对。匹配目标 ID 后，低频激活组的优势为 0.388978，未命中组为 0.403239。
- 第 35,000 步，R=3 相对固定 R=2 的三个指标优势为 0.023684、0.035774、0.021935。五次共享评估的三个差值均为正。R=3 加轮后有 500 步学习率爬升，固定 R=2 沿用 0.0003。同时比较各自分叉后新增 5,000 步，第二轮与第三轮的全量优势分别为 0.188577、0.023684，低频目标优势分别为 0.24512、0.03577。三种口径每次各含 4,194,304、80,176、1,016,983 个固定留出位置。
- 主跑在 41,000 步由 R=3 进入 R=4。R=3 第 40,000 步全量 NLL 为 3.904249，第 41,000 步回弹至 3.939786，与 36,000 步的 3.939025 相比触发既有两点规则。36,000 至 41,000 步之间，所有两点评估斜率的中位数仍对应每十亿训练目标下降 0.0274。R=4 第 42,000 到 45,000 步的四点评估显示，全量 NLL 在 3.9268–3.9369，低频目标与教师 SAE 组均无持续下降。该区间与 R=3 后期使用不同训练词元，固定 R=3 对照待定。第 51,000 步是 R=4 首个可触发自动平台的评估点。
- PPU 协作仓同步至 `75ff152`。Li Shang 原自适应跑最后上报 R=3，第 14,000 和 35,000 步的前两轮平台 NLL 为 4.4290、4.0472。新增 `looped-grow10k` 按每 10,000 步固定加一轮，第 59,000 步 R=6 的留出 NLL 为 3.8670。八层独立权重基线的 NLL 在第 9,000 至第 10,000 步从 3.7918 升至 7.6113，同段训练 NLL 回升、裁剪前梯度范数剧增，记录的深度 8 和学习率 0.0003 恒定。后续读数需要结合该训练失稳来解释。
- AI 解读为新增轮数的收益已明显递减。第 41,000 步的单点评估同时影响平台触发和 R=4 的相对门槛。建议后续先用固定留出集上的多点评估估计下降斜率，再看同起点和等 token 下的 NLL 差值能否持续，重点看教师低频命中组相对匹配未命中组的变化。若尾部收益很小且额外计算得不偿失，可用同一检查点确定固定轮数，再比较新增参数的方案。训练或容量设计决策留待研究者裁定。

[Anchor](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [配对损失图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/capacity_review_20261206/01_loss_and_paired_gains.png) · [斜率图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/capacity_review_20261206/02_late_loss_and_slopes.png) · [PPU 对比图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/capacity_review_20261206/03_teacher_ppu_comparison.png) · [ACP 状态](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/capacity_review_20261206/acp_status.json) · [分析入口](../../../../../Projects/small-model-moe/code/1205_looped_layer_exp1/plot_capacity_review.py)

### 2026-12-06 固定 R=3 配对分支

研究者授权提交单节点四 RTX 5090 Spot，从 41,000 步 `plateau_R3.pt` 分叉固定 R=3，到 51,000 步停止。保持主跑 R=4 的 500 步学习率爬升、完整 AdamW 初态、全局数据游标和教师 SAE 标注。AI 跑前预测为 R=4 的整体及教师 SAE 低频上下文优势小于第三轮的对应收益。若匹配 token 后该差距持续扩大，第四轮仍值得进一步分析。相同批、相同硬件和阶段调度的固定三轮曲线是决定性对照。相关资产为 `loop_exp1_plateau_r3_20261206`、`dclm_gpt2_loop_exp1_bins_20261205` 和 `annotation_loop_exp1_teacher_sae_20261206`。 [Anchor](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [协议](protocol_cn.md#2026-12-06-固定-r3-与加到-r4-的配对续训)

ACP 于 09:00:38 UTC 接受固定 R=3 作业 `pt-6m33hkqc`，规格单节点四张 RTX 5090 Spot。已核对相同检查点的 15 项优化器状态、下一个 64 序列的全局批、教师掩码及主跑 R=4 的四个学习率记录点。复用 R=3 四卡恢复资格，冻结训练器与主跑字节一致。输出写到 `fixed_r3_parallel/`，提交后结束排队和调度监督。 [作业回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/submit-loop-layer-exp1-fixed-r3-spot-01-4x5090-20261206T090034Z.json) · [预检](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/fixed_r3_parallel_preflight.json)

### 2026-12-06 K/V 几何与冻结复用探针

研究者要求区分同一层的投影权重共享和历史张量跨轮复用，并参考组内 YOCO 训练观测。冻结读数使用 `loop_exp1_centered_kv_svd_through48000_20261206` 的同一批前 32 条留出序列，以及独立固定的 R=4 第 48,220 步完整状态 `loop_exp1_r4_probe_step48220_20261206`。AI 跑前预测为只在第 4 轮复用第 3 轮 K/V 的误差小于让第 2–4 轮都复用第 1 轮，K 和 V 的损失代价可能不同。竞争解释是主子空间重合较高也可能丢失预测需要的方向。探针用相同文本、固定权重和因果掩码，分别替换 K、V、两者，按原生 R=4 作配对基线。冻结教师标签和 GPT-2 训练频率组按原口径沿用。

前 32 条留出序列探索读数出炉后，锁定第 3 轮作为复用源，在其余 992 条留出序列上复测仅共享 K、仅共享 V、同时共享 K/V。预测是只共享 K 的全量损失惩罚较小，V 替换对低频目标的影响更大。该复核仍使用同一冻结检查点，在本地 MIG 执行。

为区分复用源的轮次和被替换的轮数，在前 32 条序列补做仅替换第 4 轮，分别从第 1、2、3 轮取 K、V 或 K/V。所有比较都只替换一次，由原生前三轮产生候选张量。第 3→4 的条件与 992 条留出复测完全相同。

#### 已测结果

- 导师协作仓最新为 `75ff152`。原作业起跑记录提交 `39db17d` 为北京时间 12 月 5 日 12:13:58，报告记载 12:03 启动、12:04 恢复。定时加轮 `065a25c` 为 20:18:34，PPU 在 20:30:15 上报第 10 步。八层独立权重基线 `259b3c0` 为 20:25:12，PPU 在 20:36:17 上报第 10 步。定时加轮在 50,000 至 60,000 步从 R=5 末端 NLL 3.91217 到 R=6 末端 3.85210。看板未见同一 50,000 步检查点的固定 R=5 平行续训。
- 本训练器的所有循环共用同一物理块和 W_Q、W_K、W_V、W_O，逐轮从更新后的状态重新计算 K、V。前向用整段因果注意力，`collect` 仅用于谱分析。YOCO 的后段读同一个生产端输出的历史张量。
- 固定前 32 条留出序列，每条 4,096 位置。对每个检查点、轮和张量分别用去均值后的 131,072 × 1,024 矩阵计算协方差谱，特征值归一化为方差份额。第 48,000 步从第一轮到第四轮，K 的首方向份额为 15.36% → 31.76%，有效秩为 103.76 → 58.95。V 对应为 3.68% → 2.40%，有效秩为 306.56 → 351.07。第三与第四轮的前 32 方向重合度，K 为 0.821，V 为 0.714。第一与第四轮为 0.136、0.037。独立随机子空间的期望重合度为 32/1,024。
- 在冻结第 48,220 步的 R=4 后，只替换末轮且使用同一批 32 序列时，复用第一、第二、第三轮 K 的全量 NLL 增量为 0.03885、0.01331、0.00207，V 的对应增量为 0.11745、0.07909、0.01125。从第一轮起对所有后续轮同时复用 K/V 的另一个条件，整体 NLL 增加 1.42770。
- 在其余 992 条留出序列复核仅替换末轮时，替换第三轮 K 或 V 给第四轮的全量 NLL 增量分别为 0.00285、0.01375。低频目标分别为 −0.00206、0.17133，教师 SAE 低频特征上下文分别为 0.00206、0.01511。三组目标为 4,063,232、77,324、985,026。图中误差线为对打包序列做配对 bootstrap 的 95% 区间，估计当前权重对替换的敏感度。真共享架构再训练和生成时延仍待研究。
- 主跑 51,000 步的保存文件采用一次性归档，限定本地三小时。读取已有滚动或平台检查点及对应 R=4 评估，成功后用硬链接保留权重。固定 R=3 在第 51,000 步写出 `final.pt`。归档只服务后续同一步按词位复测。 [归档输出日志](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/pin_r4_step51000.log)

#### 研究者下一轮可讨论的读数

1. 配对训练使用同一目标位置的 `NLL(R3) − NLL(R4)`。先画每 1,000 步的全量、低频目标、教师 SAE 低频上下文读数，后段同一窗口估计两臂与差值的斜率。第 41,000 步的即时加轮跳跃单列。再从精确 51,000 步状态生成逐位置 NLL。
2. 标注侧保留 Qwen3-0.6B L27 MLP 输入处冻结 SAE 的特征 ID。按共同字节前缀与 GPT-2 词位对齐。现有 bitmask 只记录某低频特征是否命中，用原模型及字典补导出逐词位的 Top-32 ID。按目标词频和每个 feature 列词位数、文档数、平均与中位数收益及配对区间。一个位置可命中多个 feature，覆盖量按位置去重。
3. 衡量 feature 的上下文特异性时，在同一 GPT-2 下一词 ID 内匹配无该 feature 的前缀，必要时匹配文档位置和长度。对每个 feature 同时报原始收益和匹配后的差值，保留正、负及近零结果。用固定支持度、文档级重采样和多重比较校正约束排名。用真实前缀、目标词和预测概率解释可重复的模式。
4. 将不同训练轨迹与同权重推理区分开。用固定 R=4 的权重截断为 R=3，可看已适配权重是否仍需要第四轮。用 K-only、V-only、KV 替换及等能量随机方向干预，可定位丢掉什么会损害具体 feature。原生 W_Q/W_O 在轮间完全相同，读法应用实际投影 Q、可见位置的 attention 排序与输出写回方向来测。
5. 类比组内 YOCO 时，同时跟踪中心化谱、均值能量、主子空间随训练旋转、loss 斜率和梯度。当前间隔 1,000 步，可定位加轮附近调整，无法分辨组内 YOCO 报告的百步窗口。若后续比较真正按轮复用的模型，再在等步骤和相同优化设置下检验 K、V 的谱是否改变，以及相同 target 和 feature 的收益是否保留。

[几何图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/kv_loop_review_20261206/01_kv_geometry.pdf) · [冻结复用图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/kv_loop_review_20261206/02_frozen_cache_reuse.pdf) · [R=3/R=4 配对图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/kv_loop_review_20261206/03_r3_r4_continuation.pdf) · [逐序列探针汇总](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/kv_loop_review_20261206/reuse_heldout_remainder/cache_reuse_probe.json) · [Anchor](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md)

### 2026-12-06 全段留出损失与逐轮 K/V 各向异性

复核已有轨迹和谱文件。主跑 `pt-plvcxe4q` 和固定 R=3 `pt-6m33hkqc` 的 ACP 状态均为 FAILED。两者的 worker 活动都有调度器抢占记录。主跑最后滚动检查点为第 48,800 步，R=4，完整留出评估与谱均到第 48,000 步。固定 R=3 到达四卡 worker 环境检查后被抢占，未留下训练或评估记录。 [主跑事件](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_stage_review_20261206/main_worker_events_authorized.json) · [固定 R=3 事件](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_stage_review_20261206/fixed_r3_worker_events_authorized.json)

- 固定 R=1 对 R=2 从 17,000 步分叉，覆盖到 R=2 阶段末端 30,000 步。13 个匹配评估点，终点 NLL 为 4.353789 对 4.038303，差 0.315486。两臂学习率爬升、全局批量和数据顺序对齐，历史 R=2 使用两卡，固定 R=1 使用四卡。
- 固定 R=2 对 R=3 从 30,000 步分叉，配对范围到 35,000 步。5 个匹配评估点，终点 NLL 为 4.029957 对 4.006273，差 0.023684。第 35,000 至 41,000 步仅有主跑 R=3。前 500 步主跑按加轮爬升，固定 R=2 维持 3e-4。固定 R=3 对 R=4 暂无配对结果。整体留出损失按累计有效目标接续，空心菱形标示在零新增训练词元时切换轮数的即时评估。
- 所有谱来自相同的 32 条留出序列，各轮 K 和 V 分别以 131,072 个词位构建中心化协方差。报告首方向方差份额、由完整方差谱计算的有效秩、90% 方差所需维数和前 32 方向的重合度。配对只比较两臂都有的同一轮次。每个分叉步的主跑谱归档为加轮后快照，原有轮次的张量在权重相同且未启用梯度重算时与加轮前一致，因此用同一快照作共同基线。
- 到 48,000 步，第一至第四轮 K 首方向份额为 15.36%、22.42%、31.32%、31.76%，有效秩为 103.76、95.24、62.01、58.95。V 首方向份额为 3.68%、2.96%、2.04%、2.40%，有效秩为 306.56、325.07、362.99、351.07。第三和第四轮 K、V 前 32 方向重合度分别为约 0.82、0.71。
- 最完整的 30,000 步配对中，第一轮 K 从固定臂的首方向 18.24%、前 32 方向 58.62%、有效秩 119.12 变为加轮臂的 13.59%、64.28%、112.10。能量从头号方向转移到其他头部方向。第一轮 V 的首方向份额由 4.59% 降到 3.52%，有效秩由 288.50 升到 317.22。35,000 步的配对中，原有第二轮 K 的首方向在 R=3 臂更高（15.61% 对 16.77%），V 的有效秩更高（311.14 对 319.63）。第 4 轮的变化来自主跑轨迹，仍缺同训练量的固定 R=3 对照。

输入谱已核验 `loop_exp1_centered_kv_svd_through48000_20261206`、`loop_exp1_fixed_r1_centered_kv_svd_20261206` 和 `loop_exp1_fixed_r2_centered_kv_svd_20261206`。 [Anchor](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [全段 loss 图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_stage_review_20261206/01_full_loop_loss.pdf) · [逐轮谱图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_stage_review_20261206/02_each_loop_kv_anisotropy.pdf) · [同轮配对图](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_stage_review_20261206/03_matched_pass_anisotropy.pdf) · [复现脚本](../../../../../Projects/small-model-moe/code/1205_looped_layer_exp1/plot_loop_stages.py)

### 2026-12-07 三组相邻循环比较补训

现有完整配对为第 17,000 到 30,000 步的固定 R=1 与 R=2。固定 R=2 旧记录在 35,000 步结束，且起始 500 步的学习率与 R=3 不同。固定 R=3 旧作业在优化前被抢占。R=4 主跑已完成到 48,800 步的完整状态。研究者授权补齐两组缺口，监督至全部训练与评估结束。

AI 预测第一组的预测收益最明显，后两组的边际收益较小。频率分组需要控制同一目标 ID 和上下文样本组成。谱方面预期后轮的 Q/K/V 激活可用不同方向，即使共享权重固定。最强竞争解释是谱变化主要来自训练进度及统一尺度变化。使用同起点、同数据、同学习率、同训练 token 的两臂，以及同一检查点的跨轮计算来辨识。历史第一组保留已知拓扑差异。 [Anchor](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [协议](protocol_cn.md#2026-12-07-匹配三次分叉并补齐训练)

北京时间 00:48 提交固定 R=2 的 `pt-p1phwtru`、固定 R=3 的 `pt-8fwe3qj4` 和 R=4 恢复的 `pt-n9ftubxc`。规格为单节点四张 5090 Spot，分别从 30,000、41,000、48,800 步恢复。预检比较优化器状态、下一全局批、恢复游标和预定学习率。00:57 的 worker 事件显示三项等待同节点四张卡。 [预检](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/pairwise_20261207_preflight.json) · [实时回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/pairwise_20261207_monitor.jsonl)

教师逐词位重放与旧低频掩码完全一致。冻结高低频各 5,837 个特征。3,844,368 个可对齐词位全部有至少一个高频命中，1,016,983 个有至少一个低频命中。高低频主对照使用特征平均 NLL。低频上下文特异性使用两边各 803,594 个目标 ID 完全匹配的词位验证。 [教师标注回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/teacher_frequency_annotation_receipt.json)

北京时间 01:26 固定 R=2 和 R=4 获得分配，01:30 固定 R=3 获得分配。三项 worker 均进入单节点四张实际 RTX 5090，分别从 30,000、48,800 和 41,000 步恢复。固定 R=2 的起点整体 NLL 为 4.038303029，和原轨迹对应检查点完全一致。恢复的四轮训练使用学习率 3e-4。 [执行回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/pairwise_20261207_execution.md) · [固定二轮实卡](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/coord-r2-control-11/node-0.json) · [固定三轮实卡](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/coord-r3-control-11/node-0.json) · [四轮恢复实卡](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/coord-r4-resume-11/node-0.json)

固定三轮 `pt-8fwe3qj4` 在 01:31 完成四个 rank 的通信检查后被调度器抢占。未写出评估或优化更新。01:34 同规格重提 `pt-s843jg35`，仍从原 41,000 步完整状态开始。四轮恢复后第 49,000 步评估整体 3.931068、低频目标 6.993532、教师低频上下文 3.947535，分母分别为 4,194,304、80,176、1,016,983。 [抢占事件](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/pt-8fwe3qj4-pairwise-worker-events-terminal.json) · [重提回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/submit-loop-pairwise-1207-r3-control-a12-20261206T173409Z.json)

北京时间 01:57，四轮 `pt-n9ftubxc` 在完成第 50,000 步留出评估和保存后被抢占。整体 NLL 为 3.920551，低频目标为 7.063843，教师 SAE 低频上下文为 3.936166。核验 `loop_exp1_r4_step50000_20261207` 与滚动恢复文件是同一个完整检查点，数据游标 400,000，AdamW 有 15 个参数状态。01:59 重提 `pt-h0mpxkpy`，从第 50,000 步续到 51,000。 [抢占事件](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/pt-n9ftubxc-pairwise-worker-events-terminal.json) · [重提回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/submit-loop-pairwise-1207-r4-resume-a12-20261206T175910Z.json)

北京时间 01:58，固定 R=3 的 `pt-s843jg35` 进入训练，41,000 步三个起点损失均与主跑相同。02:08 再次被 Spot 抢占，保留第 41,470 步和 331,760 的游标。核验完整优化状态并封存为 `loop_exp1_fixed_r3_step41470_20261207`。02:14 同规格重提 `pt-bkir7b4g`。 [抢占事件](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/pt-s843jg35-pairwise-worker-events-terminal.json) · [恢复检查点](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/fixed_r3_retry_step41470.json) · [重提回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/submit-loop-pairwise-1207-r3-control-a13-20261206T181418Z.json)

02:37，`pt-h0mpxkpy` 取得四卡并从 50,000 开始优化。固定 R=2 的严格对照到 35,000 时，R=3 的全量、低频目标和教师低频上下文 NLL 优势分别为 0.024479、0.060817、0.024064。目标 ID 完全匹配的教师低频命中和未命中组的优势分别为 0.028272、0.029422。固定 R=2 继续到 41,000。 [固定二轮记录](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/fixed_r2_matched/log.jsonl) · [四轮续跑拓扑](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/coord-r4-resume-12/node-0.json)

03:03，`pt-h0mpxkpy` 成功完成。第 51,000 步全量、低频目标、教师低频上下文 NLL 分别为 3.848728、6.841661、3.831719，端点资产为 `loop_exp1_r4_end_20261207`。离线重放 50,000 和 51,000 步生成逐词位 NLL，与集群评估相差均小于 0.00002。两点之间 957/1,024 条留出序列 NLL 下行，整体平均差 0.071825。最后一轮 Q、K、V 的前 32 方向在两点间重合 0.918、0.921、0.867。固定 R=3 端点待定。 [四轮验收](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/pairwise_acceptance.json) · [两点比较](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/r4_late_checkpoint_change.json)

03:19，固定 R=3 的 `pt-bkir7b4g` 获得四卡并从 41,470 步继续。第 42,000 步首次形成有效 R=3/R=4 配对，R=4 的全量、低频目标、教师低频上下文 NLL 优势分别为 0.006067、0.012326、0.005315。 [固定三轮实卡](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/coord-r3-control-13/node-0.json) · [固定三轮记录](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/fixed_r3_parallel/log.jsonl)

04:19，`pt-p1phwtru` 正常完成，端点资产 `loop_exp1_fixed_r2_end_20261207`。第 31,000 至 41,000 步共有 11 个同训练量评估，核对两臂 1,100 个共有训练日志步的目标计数及学习率。第 41,000 步新增轮的三项 NLL 优势为 0.036771、0.087825、0.037928。末五个共点评估的整体斜率为固定二轮 −0.024534 和新增三轮 −0.033865，单位为 nats/token/十亿训练目标。按教师逐 feature 等权平均，三轮对固定二轮的低频、高频收益为 0.023190 和 0.037667。同词元低频命中相对未命中的优势差为 −0.003414，95% 区间 [−0.005183, −0.001645]。 [配对验收](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/pairwise_acceptance.json) · [逐 feature 结果](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/feature_nll_r2_vs_r3.csv) · [配对斜率](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/paired_late_slopes.csv)

06:25，固定三轮 `pt-bkir7b4g` 达到第 51,000 步并正常退出。之后从集群查询确认三个补训作业均为 SUCCEEDED。已验收实卡、完整状态、3,400 个共有训练日志步的计数及学习率，以及三次分叉各 13、11、10 个可配对评估。注册 `loop_exp1_fixed_r3_step50000_20261207` 与 `loop_exp1_fixed_r3_end_20261207`，逐词位回放的全量 NLL 与集群读数分别相差 0.0000212 和 0.0000121。 [终态](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/final_platform_status.jsonl) · [配对验收](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/pairwise_acceptance.json)

第 51,000 步，固定 R=3 和 R=4 的全量 NLL 为 3.863145 和 3.848728。R=4 的低频目标优势为 −0.004993，教师低频上下文优势为 0.011054。低频和高频 feature 等权收益分别为 0.010429、0.014589。同目标 ID 的低频命中与未命中收益差为 −0.003571，95% 留出区间 [−0.004733, −0.002409]。50,000→51,000 步的全量 NLL 在两臂分别下降 0.073927 和 0.071825，950/1,024 条序列在两条训练线上同时改善。低频 feature #10147 的 415 个换行目标在这千步内出现相反变化，未命中该 feature 的同 ID 位置继续改善。 [逐 feature 配对](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/feature_across_forks.csv) · [最后一千步对照](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/r3_r4_final_1000_update_comparison.json)

控制目标 ID 后，三阶段同一 feature 的预测难度排名相近，Spearman 相关均在 0.97 以上。加轮收益的排名跨阶段关联较弱，低频小量增益的分半稳定性也低。比较分叉后相同的 10,000 步，三组 `W_Q` 的前 32 输入方向重合为 0.106、0.797、0.922。R=4 第 51,000 步末两轮 Q、K、V 重合为 0.797、0.802、0.715，第一与第四轮为 0.050、0.129、0.036。AI 解读为本轨迹中加轮引起的参数重排与整体边际收益一同减弱，额外循环维持了一部分一般预测收益。已观察到的最高 R 为 4，后续容量决策由研究者确定。 [三处分叉的谱数据](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/pairwise_geometry_summary.json) · [参数轨迹](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/parameter_paired_trajectory.csv) · [组会报告](/data/250010109/Research_System/daily_research_reports/1207/meeting_report/loop_pairwise_results_cn.md) · [Anchor](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md)

### 2026-12-07 教师 SAE 特征的 16 档频率对照

研究者要求沿用三个相邻循环分叉，把冻结教师的合格 feature 按训练校准集的激活频率进一步分成 16 档。使用近似等特征数的分位分组，同激活计数留在同一档。留出支持门槛沿用至少 32 个激活位置和 8 条打包序列。每档对 feature 等权求固定臂、加轮臂的预测 NLL，并报告同目标词元中心化后的配对收益。主要读数为 30k、41k、51k 的配对端点，50k 的 R=3/R=4 配对用于检查最后一千步前的分布。复用冻结标注和已有逐词位回放。

AI 跑前判断为第二轮在原始 NLL 上的增益分布较宽，后两轮较小。同词元比较将区分低频档是否确有额外优势，或其原始收益主要反映了所含目标词元的组成。先核对每档分母，再看相邻档趋势及留出区间。 [Anchor](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [已验收的配对](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/pairwise_acceptance.json)

#### 执行与结果

本地 CPU 复用已验收的逐词位 NLL，使用 `score_feature_frequency_bands.py` 完成 30k、41k、51k 三个主终点及 50k 复核。严格检查输入资产的可访问性，使用冻结教师逐位频率标注 `annotation_loop_exp1_teacher_sae_frequencies_20261207`、教师原标注 `annotation_loop_exp1_teacher_sae_20261206`、数据 `dclm_gpt2_loop_exp1_bins_20261205` 与通过配对验收的各分叉及续训检查点。首次执行被「原始收益等于两臂 NLL 之差」的断言拦截，原因为每特征激活次数重复归一化。修正后重跑检查，全部端点通过，并独立复现此前最低及最高各 20% 组的原始与同词元均值，容差 2e-7。

每档 1,762–1,873 个有留出支持的 feature，共 29,184 个，使用同一批 1,024 条留出序列和 3,844,368 个对齐位置。三次各 16 档的原始 NLL 均支持加轮。最低档减最高档的同词元收益依次为 −0.2004、−0.0080、−0.0055 nats/token。50k 到 51k，第四轮最低档的同词元收益为 −0.0064 到 −0.0052。原始 loss 改善与低频上下文的额外优势在第一处分叉给出不同判断。

[结果与口径](teacher_feature_16_bands_cn.md) · [逐档绝对值与区间](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/teacher_feature_16_bands_20261207/frequency_band_losses.csv) · [执行日志](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/teacher_feature_16_bands_20261207/score.log)

### 2026-12-07 冻结千问簇上的相邻 Loop 收益

研究者要求复用 1203 会话已经发现的表征簇，按发现集命中率从高到低，在三个共同分叉上计算每簇配对 NLL。该会话包括与旧 Loop 教师完全相同的 Qwen3-0.6B L27 Top-32 同词位共激活簇，以及后续自然语言反事实用的 Qwen3.5-2B L14 官方 Qwen-Scope Top-50 簇。直接复用前者的留出逐位标注，后者冻结原分组和原命中定义，独立提取相同 Loop 留出文本的对齐标注。两套都读 8／32 簇，沿用原发现集排名。L27 以至少一项组内特征激活为命中，L14 主定义为至少 10% 已归组非 Common SAE 系数平方和。使用相同分叉和逐位 NLL 回放，目标词元校正沿用对齐留出集的同词元均值。

AI 跑前判断为第二轮在多数簇有效，后续收益更小。竞争解释是低频簇的高原始收益来自所含目标词元，而非在同词元上更会用前缀线索。另测 L27 簇是否有低频成员激活，检验低频簇与低频 feature 各自的收益。 [Anchor](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [1203 同词位簇](../1203_qwen_representation_hypothesis/summary_cn.md) · [L14 官方簇](../1204_qwen35_l14_qwenscope_clusters/summary_cn.md)

#### 执行与结果

严格检查两套旧分组、官方 Qwen3.5 模型和 SAE、Loop 逐位标注、DCLM bins、三个共同检查点和固定臂终点。L14 首次本地提取在 Transformers 5.3 的 GPT-2 字节映射导入处失败，改用两个既有环境均提供的 converter 位置后完成。本机 H100 MIG 冻结前向用时 218 秒，3,891,704 个对齐位置；旧 64 篇固定样本的四种命中掩码一致率均为 100%。L27 首次读取 8 簇频率表遇到 pilot 和 scale_8192 两轮同表，断言拦截；限定原冻结建组轮次后复算了 3,844,368 个位置。没有新训 Loop。三对均通过逐位置配对和端点收据校验。 [输入检查](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/teacher_clusters_20261207/asset_check.json) · [终点路径检查](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/teacher_clusters_20261207/endpoint_asset_check.json) · [L14 标注](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/teacher_clusters_20261207/qwen35_l14_annotation.log) · [L27 评分](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/teacher_clusters_20261207/qwen3_l27_score.log) · [L14 评分](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/teacher_clusters_20261207/qwen35_l14_score.log)

L14 32 簇同词元低频四分位减高频四分位为 +0.01220、+0.00038（跨零）、+0.00536。L27 32 簇为 −0.00824、−0.00108、−0.00021（跨零）。在共同对齐的 3,833,132 个位置重复，两套方向维持。L14 的 C8 与 L27 的 C31 是第二轮突出的组，C8 有 55.7% 的命中同时命中 C31。L27 簇内，同词元条件下低频成员没有一致额外收益。去重后的全局 L27 低频激活位置贡献了总 NLL 降幅的 36.18%、25.63%、21.35%。 [逐簇结果与 KV 机制讨论](teacher_cluster_loop_comparison_cn.md) · [共同位置复核](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/teacher_clusters_20261207/shared_alignment_and_outlier_check.json)

### 2026-12-07 逐轮 QKV 参数谱干预

研究者要求写明假设，再按教师 SAE 高中低频 feature 测每处相邻分叉中 Q/K/V 参数谱的作用。用 30k、41k、51k 两臂冻结终点，单轮、单矩阵、单谱段减弱 25%，配每位置同幅随机对照，按同词元与原始 NLL 同时评分。AI 跑前预测为强段主要支撑通用匹配，额外一轮 V 的中弱段可能带来低频上下文的特异预测收益。竞争解释是各组共同依赖强方向，循环通过再次加工已有状态改善预测。输入、面板、门槛和判据见协议。 [假设与协议](qkv_parameter_spectrum_protocol_cn.md) · [Anchor](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md)

#### 执行与判据

严格检查 DCLM 冻结数据 `dclm_gpt2_loop_exp1_bins_20261205`、教师频率标注 `annotation_loop_exp1_teacher_sae_frequencies_20261207` 和六个终点资产。运行本机 H100 MIG 冻结前向，全部六个冻结权重 SHA-256 与既有 replay 收据一致。最初两次 smoke 的 FP32 SVD 在重组断言处失败，改 FP64 SVD 通过。随后词表头验证比较了不同 GEMM 形状，BF16 舍入使逐位置断言失败，改用同 logits 直接比较融合损失和原生交叉熵，并让基线和干预共用相同形状。六次的原生结果与已有回放逐位平均绝对差均小于 2.4e-7。 [资产检查](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/asset_check.json) · [FP32 SVD 复试](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/smoke_fp32_svd_retry.log) · [词表头核对重试](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/smoke_head_shape_retry.log) · [通过的 smoke](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/smoke.log) · [全量前向](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/full_run.log)

三对共 15 个轮次，135 个单谱段方向干预及 135 个同幅控制。Q/K 的强段在所有组中承担主要预测作用。三个新增轮的 V 中段同词元低频相对惩罚依次为 −0.00280、−0.00267、−0.00397。在 51k 的 R=4 中，V 中段在第一轮为 +0.00857，在第四轮为 −0.00397。同时区间分居零两侧。45 个弱段低频减高频对照的同时区间均跨零。序列分组与支持度、原始 loss、配对差、奇异值和读写算子都已落盘。 [结果与说明](qkv_parameter_spectrum_results_cn.md) · [评分输出](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/score.log) · [追加读写算子](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_parameter_spectrum_20261207/score_and_write_operators.csv)

### 2026-12-07 同步数、同轮号的 QKV 复核

研究者要求把比较固定在 30k、41k、51k 的同一步数，用两臂的同号轮次作配对。Q、V、K 分图读取各频率组的惩罚改变量，跨分叉折线使用三个分叉共有的第一轮，低频减高频作为相对依赖的读数。谱头重叠用两个终点同一权重矩阵的前 32 个输入与输出奇异方向分别计算，检查秩 8、16、64、128 与强段全秩 342 的敏感性。有效秩沿用平方奇异值归一化的熵秩，另画一图。复用已保存的冻结干预回放和教师标签，对六个终点权重重算几何。

前一轮结果暗示第一次分叉的 Q/K 强谱重排较大。本站检验该差异在统一口径下的具体幅度，并看后续谱头重合提高时，第一轮和两臂共有的后续轮是否仍改变预测依赖。跨阶段折线的相邻改变量使用同一留出序列的协方差。 [Anchor](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [原冻结干预协议](qkv_parameter_spectrum_protocol_cn.md)

#### 执行与读数

本地 CPU 用 `plot_qkv_matched_steps.py` 复用原冻结回放，严格检查 DCLM bins、教师频率标注与六个终点资产。所有 checkpoint SHA-256、步数和训练轮数与 replay 收据一致。FP64 SVD 与此前前 32 维重叠、有效秩以及冻结干预存档奇异值交叉核验通过。第一次绘图校验发现 Matplotlib 收到的单点不对称误差为一维数组。修正为两行一列后，完整复算并导出六张 300 DPI PNG 与矢量 PDF。 [资产检查](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/asset_check.json) · [首次绘图记录](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/first_render_attempt.log) · [复算回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/geometry_receipts.json) · [通过的制图日志](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/render.log)

30k 的第一轮 Q/K 强段低频额外惩罚的加轮减固定差为 −0.03274／−0.03200。41k 的两臂共有第二轮，Q/V/K 对低频的强段差为 +0.01489／+0.01229／+0.01581，51k 的共有第三轮仍有 +0.00311／+0.00282／+0.00291。谱头输入重叠从 30k 的 Q/V/K 0.092／0.133／0.332 升至 51k 的 0.922／0.875／0.930，有效秩在后两处分叉中并非一起下降。第一轮 Q/K 的跨阶段改变量对同一留出序列配对，30k 到 41k 的变化通过同时区间，41k 到 51k 的变化区间跨零。 [六图与分析](qkv_same_step_comparison_cn.md) · [同轮号读数](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/same_step_feature_effects.csv) · [跨分叉变化](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/qkv_matched_step_review_20261207/first_pass_cross_fork_differences.csv)

### 2026-12-07 汇报与论文图复绘

研究者要求汇总两类已有结果。全量 NLL 图保留主轨迹及同分叉固定或加轮的三组比较，另标出分叉后同样 10k 更新的参照。教师 feature 图只用 30k、41k、51k 的已验收终点，保持 16 个冻结频率档的组内等特征权重、原始收益和同目标词元中心化收益。以双栏尺寸输出英文矢量 PDF 和 300 DPI PNG。 [Anchor](../../problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [配对记录](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/pairwise_review_20261207/paired_eval_nll.csv) · [频率记录](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/teacher_feature_16_bands_20261207/frequency_band_losses.csv)

使用冻结产物重绘。34 个配对评估点及分叉后 10k 步的三组收益与验收表逐项相符。三个终点的 48 档读数与原逐档文件一致，全部原始收益的同时区间在零以上。三个最低档减最高档的同词元差分别为 −0.2004、−0.0080、−0.0055 nats/token。两张 PDF 均为 178 mm 宽的纯矢量图且嵌入 TrueType 字体，PNG 验证为 300 DPI。 [双语结果段与英文图注](/data/250010109/Research_System/daily_research_reports/1207/meeting_report/loop_paper_results_cn.md) · [图 1](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_paper_figures_20261207/fig1_loop_loss.pdf) · [图 2](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_paper_figures_20261207/fig2_feature_frequency.pdf) · [数值回执](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_paper_figures_20261207/figure_statistics.json) · [绘图日志](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/artifacts/loop_paper_figures_20261207/render.log)
