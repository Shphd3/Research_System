# E06 程序、数据与证据

[协议](protocol.md) · [项目问题](../../../problem_anchors/03_spectral_attention_training/anchor_cn.md) · [执行时间线](../../../explore/1203_attention_encoder_split/log.md) · [架构与损失口径](../../../explore/1203_attention_encoder_split/method_cn.md)。本轮由研究者授权广泛合成及真实语料训练；本文记录执行条件与证据，研究者尚未裁定问题已闭合。

## 原始输入与复现

输入注册 ID 为 dclm_pair_v1、dclm_token_bins_global01、tokenizer_qwen3_0p6b_base_official_a5。每个模型从零初始化，输入与词表头绑权重。每个长 128 的完整因果窗口提供 128 个下一词目标。经验训练频率仅用该模型真实拟合的前缀计算。训练、标准验证及额外干预的窗口按各自清单索引；数据源使用 little-endian uint32。从一台机器查看相同的训练文件不能充当跨语料复现，另一个长实验选不同原始分片。[三个资产的检查](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/receipts/source_assets_strict.json) · [训练/验证原文件哈希](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/receipts/paired_data_preflight.json) · [正式评估分母](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/receipts/formal_eval_preflight.json)

正式比较为 seed 17、29、43；每批 2,048 个目标，512 步；十个初定臂在运行前增加为十三个。CPU 检验 13 臂共有/分路等价起点、因果性、共享存储与梯度；现有本地 H100 MIG 用实际全词表做短程前向、反传和检查点。主训练按原 39 条清单分配独立卡。原单节点 Reserved 请求从未分配、挂起后才创建四个独立车道；每个车道各自持有一组唯一的模型种子。[CPU 核对](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/receipts/cpu_smoke/model_checks.json) · [GPU 冒烟](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/receipts/train_smoke.json) · [冻结作业清单](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/config/plan.json) · [分卡收据](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/receipts/single/)

真实训练采用全词表交叉熵、AdamW、BF16 计算和 FP32 主权重，学习率上界 .001、最多 32 步预热，余弦降至峰值的 25%。路由器从可见因果前缀计算，无未来答案或 SAE 教师强制信号。固定哈希臂的每词路由不可学习，专家权重可学习。选中负载、K 的原始/中心化谱与分支置零 NLL 记录于各终点。每一有效预测目标在单模型计数一次。[训练实现](../../../../../../Projects/small-model-moe/code/1203_attention_encoder_split/train.py) · [对齐与运算估计](../../../../../../Projects/small-model-moe/code/1203_attention_encoder_split/summarize.py)

## 独立核对

| 证据 | 测量与保留的偏差 | 可重放入口 |
|---|---|---|
| 四套 SAE 与 YOCO 材料 | 在附件内独立读取 CSV、JSON 和 NPZ；按词频匹配后比较不同词形的同类共激活。原 Qwen3-8B 与 10 层 YOCO 的证据分开。 | [脚本](../../../../../../Projects/small-model-moe/code/1203_attention_encoder_split/yoco_audit.py) · [结果](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/yoco_audit/results.json) |
| 源端 rank-one 与补空间 | 第三个模型面板在分片 00000002 直接改变 K、V 个头的首方向；八个真实终点及哈希可复核。计算与四卡独立。 | [训练结果](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/producer/) · [实际检查点清单](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/producer/checkpoint_manifest.json) |
| 已知长尾规则的检索 | 首轮值对划分依赖键顺序；校正划分后的新种子、固定槽阳性对照、正确/错误分组同负载的补充均单列。 | [三面板逐种子结果](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/knowledge/summary/by_seed.csv) · [严格配平组织实验](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/knowledge/organization/paired_organization.csv) |
| 更长的 DCLM 对照 | 分片 00000003，种子 97/109，每模型 419 万个预测目标，按 256 步评分，阅读 65,536 个留出目标；资源为既有 H100 MIG 3g.40gb。 | [训练清单与哈希](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/long_local/receipts/preflight.json) |
| 正式与长训练的有限步干预 | 匹配最后两层共有 Q 与 O 的 65,536 个参数。训练外窗口估计头/尾梯度，独立留出验证对称有限步扰动。长训练由其真实前缀定义尾类；该次 97 个头与 97 个尾目标用于梯度。 | [短程干预清单](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/interference/samples.json) · [长程清单](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/interference_long/samples.json) |

完整学习指标、同质量门槛和程序均可从[执行根目录](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/)复查。工程完成与研究者采纳另行记录。

## 正式终态与效率账

4 个单卡 Reserved 作业在北京时间 11:45:50 前全部成功。共计 39 次拟合、19,968 次有限更新、351 次固定样本验证、40,894,464 次训练预测曝光。所有模型均有单独的模型、优化器与 RNG 状态和哈希。每一条曲线的全部目标来自一段有 1,048,576 个目标的共同训练前缀。平台累计 828 GPU 秒，四作业从首次启动至末个退出经历 246 秒；累计同步更新计时 233.37 秒、验证 115.38 秒、终点诊断 13.90 秒，余下含进程启动和文件读写。0.230 卡时只覆盖正式 39 次训练的四个作业。窄稠密、宽稠密、前置四专家的单卡更新吞吐中位为 19.43 万、18.72 万、16.83 万个目标/秒。全词表投影约占估计矩阵运算量的 94%–96%。softmax、优化器、访存、路由 gather/scatter 与算子内部分块重算等不能由矩阵账恢复。[每卡资源和终态](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/receipts/single/execution_certificate.json) · [39 份检查点的 SHA 与状态核验](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/receipts/checkpoint_manifest.json)

每步门槛按同种子基线的首次达标作分母，筛选总体和低频 NLL 同时达标。现有代码可重新产生全部 CSV 与图。39 份正式与 12 份独立长程最终权重都经过真实 GPU 逐窗口重放，与原留出各指标的最大差为零。报告的损失表用均值，效率表用中位数。final_by_arm.csv 的终点损失为中位数，均值请用 curves.csv 的终点按种子求平均或直接用逐窗配对表。[同数据量曲线](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/analysis/curves.csv) · [全部门槛](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/analysis/first_hits.csv) · [正式重放](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/official_paired_windows/replay.json) · [长程重放](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/long_local/paired_windows/replay.json)

另有 12 个 419 万词元的拟合和 8 个 26 万词元的源端 rank-one 拟合。三个面板合计训练 59 条从零轨迹、93,323,264 次预测曝光，取自三个不同 DCLM 分片前缀，共 5,505,024 个不同的训练位置。这些 LMs 并未各看 9332 万个词元。离线梯度干预、语义验证、逐窗重放和合成规则检索另计。新检查点系列 checkpoint_e06_remote_dclm_20261203、checkpoint_e06_long_dclm_20261203、checkpoint_e06_producer_split_dclm_20261203 已登记并通过严格资产读取检查。[正式](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/receipts/single/strict_checkpoint.json) · [长程](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/long_local/receipts/strict_checkpoint.json) · [源端](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/producer/strict_checkpoint.json)

来源包括研究者给定的[1202 主推导](chatgpt-conversation://6b0fe55f-75e0-83ea-b128-d21afb4ea652)与[分支](chatgpt-conversation://6b1004a6-8f30-83e9-bd0b-e7365290c9dd)、[新直觉转写](/root/.codex/attachments/5f89fdf5-9994-478d-b04c-53117dc838bf/1202-小模型讨论5-新intuition-转写稿.md)、[SAE 语义关系转写](/root/.codex/attachments/5f89fdf5-9994-478d-b04c-53117dc838bf/1202-小模型讨论5-sae语义关系-合并转写稿.md)、[旧 rank-one 算法压缩包](/root/.codex/attachments/b9ec956a-9c2e-4b61-999f-766de74b4ca7/qwen3_rankone_0p6b_direction_gbs4_no_gap_20261108.zip)和[YOCO 资料](/root/.codex/attachments/f3c20a0a-1d6d-4501-8c81-20aa466a30d2/yoco资料.zip)。两个录音按文字转写阅读。[E06 研究报告](summary_cn.md)

## 匹配起点的续训与总训练量

另外从同种子前置四专家终点派生 3 对续训。每条使用分片 00000000 中训练与干预之外的 8,192 个窗口（首个绝对窗口 12,288），新增 512 步、1,048,576 个预测目标。原语料卷、每种子权重哈希、模型/优化器/RNG、窗口顺序和固定验证分母均可复核。两组各有 3 个完整的 1,024 步终点，起点留出指标复算的差为零。加上这一轮，真实语料共 59 条从零拟合及 6 条续训，合计 99,614,720 次预测目标曝光，覆盖三个不同训练文件的 6,553,600 个不同目标位置。每个模型的实际曝光仍按其自身曲线计算。checkpoint_e06_conflict_continuation_20261203 为续训资产系列。[输入与源码哈希](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/conflict_train/preflight.json) · [逐种子、计时与算术](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/conflict_train/summary.json) · [严格资产核验](/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/conflict_train/strict_checkpoint.json)
