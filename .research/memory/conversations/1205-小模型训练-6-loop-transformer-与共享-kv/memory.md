# Conversation Memory — 1205-小模型训练-6-Loop Transformer 与共享 KV

Conversation name: 1205-小模型训练-6-Loop Transformer 与共享 KV
Conversation ID: `01a24458-1c26-7fe0-b7bc-3fec2ad2d5f4`
Processed by: Codex (harness: Codex desktop, model: unknown)
Created at: 2026-12-05T03:58:03Z
Latest update at: 2026-12-05T11:32:04Z
Continues from: none
Environment: `repo=/data/250010109/Research_System` · `exec=/data/250010109/MoE_Router` · `attachments=/root/.codex/attachments`

## 2026-12-05T03:58:03Z — 核对 Experiment 1 参数与待验证问题

- Summary: 用户准备在本组服务器复现 LiShang 的 Experiment 1，想从中理解增加循环和共享 KV 的作用。本轮先同步报告和代码、核对首跑参数，并建立续接记录。
- Current work: 协作仓 `Projects/small_model` 的 `main` 已快进到 `b04cb3ab8c8ed92ca9f20eb74ac09a7979293493`。以脚本默认模型在 PyTorch meta 设备复核，共 119,709,696 个参数，其中循环块的六个矩阵共 12,582,912。实验固定单个 next-token 输出头，按留出损失平台增加共享块的执行次数。每轮用更新后的残差状态重算 K/V。蓝图的多词元预测和生成期单缓存复用仍待验证。上游仓记录了小型 CPU 测试，本轮训练未启动。
- Next action: 收到服务器复现指令后，按项目实验流程确定 Anchor、数据来源和运行预算。第一个比较从同一 R=1 平台检查点分叉，比较继续 R=1 与增加到 R=2 的等 token 留出损失和耗时，查清两支学习率的差异。共享 KV 的科学问题是各轮的历史 K/V 能否由同一份替代。上游 SVD 可描述各轮方向的重合程度，功能判断需用固定权重和同一批前缀比较逐轮 K/V 与单份 K/V 的预测损失及缓存量。
- References: [Experiment 1](../../../../Projects/small_model/users/LiShang/experiment-1-single-token-looped-layer.md) 记录模型、训练与对照；[架构蓝图](../../../../Projects/small_model/users/LiShang/blueprint-one-looped-layer-one-kv-cache-multi-token-prediction.md#the-one-kv-cache) 记录生成期缓存方案；[图](../../../../Projects/small_model/users/LiShang/figures/model-and-training.svg) 与用户附件对读；[训练脚本](../../../../Projects/small_model/users/LiShang/looped_layer/experiment1.py) 拥有实际默认值、前向实现与记录方式；[项目索引](../../../../Projects/README.md) 标明协作仓位置。

## 2026-12-05T04:06:09Z — 命名校正与会议解读

- Summary: 依首次会话日期和小模型训练系列惯例核实标题，迁移同一份记录，原路径可继续访问。12 月 5 日会议 04:18、10:03–10:48 提出逐步增加循环、上下文、预测距离和专家，11:12 决定先验证稠密循环模型。
- Current work: 本轮是转写与代码的解读。首跑只改变循环轮数。第一轮的历史 K/V 来自词嵌入和位置，后续轮的历史 K/V 可以带上前缀信息。权重共享和生成缓存可替代是两个待分别判断的问题。导师提出的早期共有、后期细化是科学假说。
- Next action: 拿到检查点后，先比较同起点、同数据和学习率调度下 R=1/R=2 的配对留出 NLL，同时读同质量耗时与多步依赖样本的收益。冻结权重后，用同一批真实前缀替换历史 K、历史 V 或两者，按文档配对读损失变化及分桶，决定是否值得试单份缓存或局部保留。若要判断拆分权重，另做同预算共享与后轮局部独立对照。
- References: [12 月 5 日会议转写](/root/.codex/attachments/cbf10e98-c60c-4143-8488-dfd47dd23113/1205-小模型训练6-loopTransformerIdea-转写稿.md)；[Experiment 1](../../../../Projects/small_model/users/LiShang/experiment-1-single-token-looped-layer.md)；[缓存蓝图](../../../../Projects/small_model/users/LiShang/blueprint-one-looped-layer-one-kv-cache-multi-token-prediction.md#the-one-kv-cache)；[已有的同轮共有/细节对照](../../../../research/small-model-moe/main/explore/1205_rankone_detail_qk/protocol_cn.md)。

## 2026-12-05T08:04:42Z — 等待两节点 H100 Spot 分配

- Summary: 研究者授权跑完 LiShang 稠密首跑与固定 R=1 对照并交付图。R=1 训到平台才加轮，等新增轮数的改善不足就停。保留最后与前一平台检查点，再由研究者决定 RankOne、SAE、MTP 等下一轮容量干预。
- Current work: 四卡 `pt-314hz13u` 提交满一小时后仍因 GPU 不足而 Pending，已按研究者条件授权停止并核实 SUSPENDED。后备 `pt-oilj183d` 两节点各一张 H100 80GB Spot 已提交，当前已核验两 worker 仍 Pending，调度记录显示 `nvidia.com/gpu 1` 不足。没有正式更新或最终曲线。准备了约 110 亿个训练材料词元和 1024 个独立留出序列。实际代码冻结在 `/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/release_02_slim/experiment1.py`。两 rank CPU 验证精简前后损失与学习率一致。主窗口由同会话下 tmux `loop-layer-exp1-monitor` 监督。
- Next action: 继续检查同一 Job ID 和挂载回执。启动后核对独立两节点和实卡、NCCL、完整恢复测试、真实数据冻结及正式日志。主跑依上游停止规则，配对对照匹配 R=2 阶段同 token 与 LR 调度，验证完整终态后交付两张图、结果和实际脚本。Spot 驱逐仅按平台及持久状态证据恢复本轨迹。
- References: [Anchor](../../../../research/small-model-moe/main/problem_anchors/05_looped_layer_capacity/anchor_cn.md) · [协议](../../../../research/small-model-moe/main/explore/1205_looped_layer_capacity/protocol_cn.md) · [执行日志](../../../../research/small-model-moe/main/explore/1205_looped_layer_capacity/log.md) · [执行证书](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/execution_certificate.md) · [监控快照](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/monitor.jsonl)。

## 2026-12-05T11:32:04Z — 本地 H100 MIG 已进入正式 R=1 训练

- Summary: 研究者改为本地先训练。排队的两张 H100 Spot 作业 `pt-oilj183d` 已确认 SUSPENDED，且没有集群训练更新。本地 H100 MIG 3g.40gb 在相同全局批和 4096 上下文下接手唯一正式轨迹。先从 R=1 跑到平台再加轮，新增轮数的平台改善不足时停，随后才判断 RankOne 等方案。
- Current work: 真数据资格检查验证微批 4、累积 16、每步 262,144 个有效目标，R=2 断点恢复有有限更新。正式完整数据清单为 20,094,785,769 个材料 token、4,905,875 条训练序列和 1024 条留出序列。首次评估因前缀补丁的评估无梯度装饰器错配失败，修复后从第 900 步继续，在第 1000 步通过全量评估。到 2130 步仍为 R=1，2000 步总体 NLL 5.0195513，低频 NLL 10.1079855（80,176 个目标），最新核验检查点为第 2100 步。实际训练版本 `release_local_02/experiment1.py`，独占本地 tmux `loop-exp1-local-training`。
- Next action: 每阶段按实际留出 NLL 平台推进，继续维护单轨迹。若宿主中断则先查 tmux、进程、GPU 和最后完整检查点，同设备类型按 `receipts/local_train.sh` 恢复；活跃时严禁重复启动。等主跑终止，固定 R=1 从首个平台检查点以同样的后续 token 数和 LR 续训，最后核对两支终态、平台权重、完整图。其间的图为阶段进度。
- References: [协议](../../../../research/small-model-moe/main/explore/1205_looped_layer_capacity/protocol_cn.md) · [执行日志](../../../../research/small-model-moe/main/explore/1205_looped_layer_capacity/log.md) · [实际脚本](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/release_local_02/experiment1.py) · [本地启动入口](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/receipts/local_train.sh) · [主跑指标](/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/main/log.jsonl)。
