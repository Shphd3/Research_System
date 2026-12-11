# 跨轮语境的 FFN 路由对照

[Anchor](../../problem_anchors/09_history_readout_routing/anchor_cn.md) · [Protocol](../../experiments/09_history_readout_routing/E01_ffn_router_context/protocol.md)

## 2026-12-11 · 启动与跑前预测

研究者要求按所附实验指令训练缺失的模型，逐组使用本机 H100 MIG 或一张 H100 Reserved。跑前预测为 A1 的总体、低频及弱远程语境下的留出预测优于 A0，并优于等容量 A2。若仅胜零支路，归因仍开放。H2 比较不同轮次的可读性、历史槽读取和专家干预，位置、词频、局部词面或模板是竞争解释。

源代码固定至 `b4afee2a1c06f825197bf43f1b03447432534a6f`。上游历史结果 3000 步、总体 3.6225584、尾桶 7.7466092、窗口差 0.4080997。原槽频分桶、实际优化器及依赖继续核查。 [上游 JSON](https://github.com/memxlife/small_model/blob/b4afee2a1c06f825197bf43f1b03447432534a6f/users/HengjieCao/code/loop/results/K1_moe_v3_lateAllKV_lishangK4.json) · [本轮执行目录](/data/250010109/MoE_Router/experiments/1211_history_readout_routing)

研究者明确接受按上游配方重建同源 DCLM 数据。原路径 `/root/tree_moe/lm/data` 在本机不存在，上游已检索到制备源程序与指标 JSON。重建将沿用 Gemma 词元、保留 16,383 高频 ID 加未知词、512 长度、2048 留出行与固定训练抽样。不同分片和词频映射无法支持原始数据的严格复现。

第一轮制备尝试的两份 DCLM 分片在过滤后只有 150,520 篇。追加相邻第三片后制得 160,000 篇，训练 66,624,000 词元，另用独立 global10 留出 2,048×512 词位。9 个数据负载散列复算一致，训练与留出没有完全相同的截断文本或完整序列。资产 `history_routing_gemma16k_dclm_reconstruction_1211` 通过严格检查。尾桶有 10,369 个有效留出目标。A2 优先在成批序列内循环平移半批，若碰到同一训练行或可能共文档的相邻行则选第一个合格循环平移。两种子预演各 6,000 个微批，各一次切换，全部可配。训练采样序列按原 NumPy 随机读取保留。

原始 `FastGroupedSwiGLUMoE` 源码和原检查点未找到。以同仓公开 H 轮 SwiGLU 数学为准重实现成 Torch 2.8 BF16 grouped GEMM，三个条件共同使用。按 K1 实际源码分配参数和初始化。原模型的非嵌入参数量 21,683,200，与历史 JSON 相同。四轮矫正支路每轮 16,384 个权重，共加 65,536。CPU 与 H100 MIG 均通过小形状状态与梯度对照，CUDA 初始 logits 最大差为零，原跨槽核相对显式全局 softmax 的输出最大绝对误差 4.77e-7。A0 的 W_c 梯度为零，A1/A2 仅更新权重入口，十轮前缀路由在未来词替换后逐值一致。模型等价测试的原 K1 参考同样使用重实现的 MoE。

[数据验收](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/prepared_data.validation.json) · [配对检查](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/donor_preflight.json) · [CUDA 回执](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/engineering/parity_cuda.json) · [固定发布散列](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/release/release_sha256.txt)

完整形状的 A2 工程回放在本机半卡上实际经过 4 个更新，输入 131,072 词元，有效下一词目标 130,816，末步 NTP 9.79509，最终 loss 和梯度有限。平台首次提交在创建前被旧版客户端的 `service_time_expression` 字段解析拒绝。复用现有兼容模块，核对唯一任务后重试成功。A0 单 H100 Reserved 作业 `pt-0d2h7dck` 已创建，首查 `STARTING` 尚未分配资源。[提交回执](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/submit-history-readout-s0-a0-20261210T172257Z.json) · [执行证书](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/certificate-a0.md)

正式 A2 之前修正配对策略。半批移位容易形成二环，接收方的早一轮状态可以通过供体查询折回。新版要求四跳内原始序列行皆与接收行不相同且不相邻，优先固定顺序的循环移位，必要时采用一个预先固定的乱序再移位。已核查 seed 0 和 1 各 6,000 微批及 64 个验证批次。A0/A1 的路径和全部原训练采样均不变。正式 A2 单独冻结 release_a2，改动只影响供体索引。 [四跳验证](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/donor_preflight_four_hop.json)

A0 在北京时间 01:26:30 获得一张完整 H100 80GB，发布散列全部通过。首个更新含 32,704 个有效目标，总目标 13.23215，下一词 CE 9.79306，裁剪前梯度范数 7.95083，均为有限值。训练与验证写入独立运行目录。[首步回执](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/first-update-a0.json)

01:27 后 A0 卡在第 46 步。容器内外均只看到 45 个完成的更新，累计 1,471,680 有效目标，末步 NTP CE 8.11996。GPU 进程保持 99% SM 忙而显存带宽为零，Python 主线程等待。01:30:01 停止该作业。首个预定检查点在第 500 步，因此这批记录只用于排障。按相同数据顺序在本地 H100 MIG 加入同步定位，后续重试独立归档。 [终止回执](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/a0-stop-stall.log) · [45 步原始记录](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/a0-stall-45-steps.jsonl)

本地同步排障回放在 43 步后停滞。捕捉到 32 个专家中有零行的情况，原始日志留存。修复后的 grouped GEMM 只送入非空专家。对捕捉到的 65,536 路输入和 31 个空专家的极端输入，分别与标准批量矩阵乘的输出、输入梯度和三组权重梯度逐值一致。相同初权和数据的本地半卡 A0 工程回放完成 128 步，累计 4,186,112 有效目标，末步 NTP 5.48133。三组正式重跑共用同一份 `release_active`，A2 使用四跳供体映射。首次 A0 已确认 SUSPENDED 并保留原目录内容。 [同步排障](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/engineering/stall_replay.log) · [128 步回执](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/engineering/active_expert_replay/seed0/A0/metrics.json) · [重试散列](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/release_active/release_sha256.txt)

01:35 重试 A0 获得作业号 `pt-doy1sc11`。这一组由原始共同初权重新开始，未接续首次作业的 45 步。等该作业终止后才提交下一组。 [重试回执](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/submit-history-readout-s0-a0-r1-20261210T173515Z.json) · [执行证书](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/certificate-a0-r1.md)

A0 重试于 01:36:12 获得一张完整 H100 80GB。运行配置和首次更新可核查。新任务越过此前停滞点。 [重试首步回执](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/first-update-a0-r1.json)

A0 第 500 步正式检查点和固定面板逐行指标已写入。累计 16,352,000 个有效下一词目标，固定 512 行面板总体 CE 4.052630，尾桶 CE 9.249016。 [里程碑指标](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/seed0/A0/curve.jsonl)

重试 A0 在第 1,000 和 2,000 步的固定监测面板总体 CE 分别为 3.795976 和 3.604642，尾桶分别为 8.386894 和 7.847302。相应有效训练目标数 32,704,000 和 65,408,000。512 行监测面板固定包含 261,632 个有效评价目标，其中尾桶 2,598。 [逐里程碑记录](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/seed0/A0/curve.jsonl)

A0 重试在 01:58:29 正常结束。已核账 3,000 步、98,304,000 输入词元、98,112,000 个有效训练目标及四个里程碑。最终全量留出总体 CE 3.533028（1,046,528 个目标），尾桶 CE 7.725962（10,369 个目标）。512 行面板的 ctx16→512 差 0.414112。训练步和最终评估完整性校验通过。 [A0 完成指标](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/seed0/A0/metrics.json) · [重试终态](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/state-a0-r1.json)

A0 作业终止并验收后，提交单卡 A1 `pt-zydvdxwk`。A1 的四个语境矩阵从零开始，使用同一初始权重、训练采样、留出顺序和修订后专家内核。 [A1 提交回执](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/submit-history-readout-s0-a1-20261210T175859Z.json) · [A1 执行证书](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/certificate-a1.md)

本地 H100 MIG 用 A0 第 3,000 步检查点完成 D1 与 D2。耗时 40.9 秒。自然主题读出 L0 18.0%、L9 43.0%，固定同一中性后缀的主题读出两端均为 24.2%。L9 屏蔽 KV3 的 CE 增量 0.04797，屏蔽 KV6 为 0.00509。槽概率质量分别为 14.3% 和 47.3%。32 条互不共享原始文档的序列共有 16,352 个有效目标。A0 的第一批 32×512 次词元完整前向在本机半卡用 CUDA 事件测得 90.12 ms 中位数。 [冻结诊断回执](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/diagnostics/receipt.json) · [执行命令](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/diagnostic_receipts/a0_diagnose.sh)

A1 在 02:06:40 获得单张完整 H100。首步 CE 9.79306，梯度范数 7.95292，有效训练目标 32,704。核对运行配置、数据谱系和初权散列，与 A0 匹配。 [A1 首步](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/first-update-a1.json)

A1 于 02:28:41 正常完成。终点总体 CE 3.531956、尾桶 7.692835。A1 减 A0 的总体差为 −0.001072，32 行供体批重采样 95% 区间 [−0.002464, +0.000244]。尾桶差为 −0.033127，区间 [−0.052617, −0.013461]。两臂完整性核账通过。A2 的受控比较等待终点。 [A1 指标](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/seed0/A1/metrics.json) · [A1 终态](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/state-a1.json)

A1 完成验收后提交唯一单卡 A2 `pt-k8j2gg6f`。使用同一份 `release_active` 及四跳非自配对供体策略。 [A2 提交回执](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/submit-history-readout-s0-a2-20261210T182922Z.json) · [A2 执行证书](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/certificate-a2.md)

本地半卡已用 A1 最终检查点完成 D3。32 对同后缀样本中，改用错配远端语境后，四轮平均 Top-4 重合率在 91.4%–96.1%，锚点 CE 的四个区间均跨零。保持四个原排名权重、替换为不重合专家后，L6 锚点 CE 增加 0.13461（[0.02196, 0.25894]），L9 增加 0.14245（[0.05838, 0.22655]）。A1 的半卡 B32×512 前向中位 80.17 ms。 [D3 冻结回执](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/diagnostics/receipt.json) · [D3 原始指标](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/diagnostics/A1/d3_router_intervention.csv)

A2 在 02:36:41 获得单张完整 H100，监测到有限的首个更新。训练配置、数据、初权散列和专家计算版本与 A0/A1 匹配。运行配置记录同位置四跳供体约束。 [A2 首步](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/first-update-a2.json)

A2 于 02:58:42 正常完成。三组配对验收通过。A2 总体 CE 3.532976，尾桶 7.713810。A1 减 A2 尾桶 −0.020975，32 行供体批重采样 95% 区间 [−0.040985, −0.000154]。总体差 −0.001020，区间 [−0.002365, +0.000275]。三组在 512 行监测面板上首次同时达到外部历史参考的两个数值均在第 3,000 步。 [三组配对 JSON](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/paired_seed0.json) · [A2 终态](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/state-a2.json)

按已授权方案启用 seed 1 配对复核。预测仍是 A1 尾桶低于 A0 和 A2，重点检验 A1 减 A2 的符号、量级和总体 CE 是否接近零。保留同一发布、数据和训练预算，三个条件只在 seed 1 内共享初始条件和抽样顺序。

03:05:16 锁定 seed 1 的同谱系独立达标参考。按方案取独立 seed 0 A0 的第 3,000 步固定 512 行面板，阈值为总体 CE 3.5312835531421882、尾桶 7.700017673512268。锁定时 seed 1 的首组曲线文件已存在，本次门槛选择未读取其中的评分。A1 与 A2 的复核运行尚未提交。三组同看 500/1,000/2,000/3,000 步，首次同时达到两个阈值的里程碑才纳入达标比较，未达标记录为右截尾。 [门槛锁定回执](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/threshold_seed1.json)

seed 1 的 A0 `pt-4wdr2nn9` 于 03:22:38 完成。全量总体 CE 3.535008、尾桶 7.715414。其固定 512 行终点 CE 为 3.530120 和 7.696466，首次在第 3,000 步同时达到两项独立门槛。四个检查点、全量留出和训练轨迹均通过验收。随后提交 A1 `pt-d7s0f0c2`。 [复核执行记录](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/seed1_execution.md)

seed 1 A1 `pt-d7s0f0c2` 于 03:53:28 完成。全量总体 CE 3.536905，尾桶 7.723319。A1−A0 总体 +0.001897 [0.000553, 0.003214]，尾桶 +0.007905 [−0.012911, +0.028519]。独立门槛在 A1 的 3,000 步监测面板上只达到了尾桶标准，整体 CE 3.534609 高于 3.531284。A1 的共同质量达标时间按已观察点右截尾。A1 完成验收后，单卡提交 A2 `pt-rs5s10ff`。 [复核执行记录](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/acp_receipts/seed1_execution.md)

本机半卡以完全相同的冻结采样复核 seed 1 A0、A1。D1 重现六个语义槽 V 的有效秩均高于 K，KV6 仍保留更高的当前词元读出。D2 重现 L6 屏蔽 KV6 的代价 +0.04807；L9 的 KV3 相对 KV6 的屏蔽代价差从 seed 0 的 +0.04288 转为 seed 1 的 −0.00209。D3 第一次 A1 重放的 h 漂移 0.0010456 超出 0.001 验收线，保留了失败日志。确定性重试的 12 个干预输入差均为零，原始 128 行基线偏差约 0.000015 nats。换远端语境的四轮预测区间仍跨零。等数替换专家在 L6 的预测代价约 +0.1321，接近 seed 0 的 +0.1346。 [复核验收](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/diagnostic_receipts/seed1_a0a1_checks.json) · [冻结重复测量](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/diagnostics_seed1)

seed 1 A2 `pt-rs5s10ff` 于 04:16:44 正常完成。全量总体 CE 3.533965、尾桶 7.732158。A1−A2 的总体差 +0.002940 [0.001529, 0.004351]，尾桶差 −0.008839 [−0.031737, 0.014955]。同谱系质量门槛仅 A0 在第 3,000 步达标。A1 与 A2 在四个监测点未同时达到两项标准。A2 的同位点冻结回放已合入 seed 1 回执。 [Seed 1 配对结果](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/paired_seed1.json) · [冻结回执](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/diagnostics_seed1/receipt.json)

最终验收确认六个正式作业均成功、24 份里程碑检查点均可从 CPU 读取、两个种子内的数据 RNG 状态在里程碑分别成对一致。报告中的链接和五张 SVG 通过检验，项目入口检查 156 项通过。研究者可审核稳定性判断和 L6 的后续验证切口。 [实验报告](../../experiments/09_history_readout_routing/E01_ffn_router_context/summary.md) · [详细记录](../../experiments/09_history_readout_routing/E01_ffn_router_context/detailed.md)
