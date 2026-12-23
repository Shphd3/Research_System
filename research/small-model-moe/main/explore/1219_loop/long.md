# 同样写五次 KV，融合历史 V 能否改善预测

[问题 H02](../../problem_anchors/10_loop_mechanisms/H02_kv_factorial/anchor_cn.md) · [缩小版配对](log.md) · [恒杰原代码](../../../../../Projects/small_model/users/HengjieCao/code/loop/train_d3_v6_ceiling.py) · [运行目录](/data/250010109/MoE_Router/experiments/1219_v6_long/)

## 2026-12-19 22:08 北京时间，训练前约定

研究者明确要求用一张 H100 Spot 启动恒杰架构与一个对照，目标约 10B，除可调隐藏维度以外保留架构。这里两组各看同一份 10B 输入，单个作业，单张卡轮流执行。保留宽度 640。只做这两条训练，结果回到本工作空间。无额外卡、额度重置或自行切换资源。

小模型上融合相对只读最近一次 V 有收益。AI 预测在原宽度和更长训练后，原版最终验证 NLL 仍更低。如果原版末步 NLL 等于或高于对照，该预测在本次配对上不成立。中途同进度曲线只用来看方向是否持续。若数据、优化进度或评估集不同，则无法判定。暂不分析路径或增加训练组。

- 本次 full 对应旧实验 v6。沿用 D3_v6_d640_iso440m，10 轮，L0/1/2/4/6 刷新，8 Q 与 4 KV 头，头宽 128，224 选 3，原 SWA、三段共享专家、V0 旁路和输出门均保留。latest 只在刷新后改用当前 vt。参数形状和初始化保持，latest 融合门不再影响预测。两组 KV 存储相同。
- 即使原版获胜，也只说明该种子整套融合有利。V0 旁路系数初值为零，原版主路从 L1 已能读到 V0。它可能解释收益，不能单独归功于中间层或宣称缓存压缩率提高。若有收益，优先用匹配权重复评只保留 V0 和最近 V 的冻结干预。
- 复用 dclm_gpt2_loop_exp1_bins_20261205 与 dclm_gpt2_loop_exp1_source_20261205。[访问凭据](/data/250010109/MoE_Router/experiments/1219_v6_long/reuse.access.json)和[数据整理](/data/250010109/MoE_Router/experiments/1219_v6_long/receipts/stage_input.py)。按原顺序取前 81 个文档数与 EOT 数一致的完整分片，逐片核验 SHA256，短于 64 字符剔除，EOT 移至文末。采用已有 GPT‑2 编码，词表补齐至 50304。沿用原首 4096 × 1024 留出和累计质量五桶。数据扩至约 10B，不循环原 2B。分片和编码实现并非原作者逐字节复刻。沿用首段连续切分，边界处一篇文档可能跨训练和留出。
- 两组 seed 42，单进程 bf16，随机排列，128 × 1024 输入，微批 8 累积 16 次。只预测后 1023 位，NTP 总损失等于逐有效目标交叉熵的均值，每步 130944 个目标。共 76294 步，即各 10000007168 个输入和 9990241536 个预测目标。沿用 AdamW 与 Muon 2 倍、梯度裁剪 1、峰值 0.0006，预热 200 步，原 6000 步余弦周期延至总步数。第 250 步、此后每 500 步评估前 1024 段，最终评估 4096 段。
- 采用 h100-1-spot 和默认 shphd-lite-0911 镜像，沿用 1205 已有 PyTorch 2.8 cu128 依赖层。通过同一 ACP 作业内的首步门再继续。按[训练记录契约](../../../../../docs/training_observability_contract.md)核对事件、同起点同批次、有限损失和梯度、计数及恢复。未过门则停止。保存滚动状态和约每 2B 的权重。Spot 恢复须保留原作业记录与两组优化进度，不重复提交。监看负责人为当前主会话，先查启动与首步。

## 22:10 首次提交前

恒杰[Qwen3 配置](../../../../../Projects/small_model/users/HengjieCao/code/loop/train_d3_qwen3_showdown.py#L612)包含单独的 6000 步等输入对照，另保留 3000 步版本。这里按同一步和同一批做机制对照，配对训练不另开 Qwen3。保留 250、500、1000、3000、6000 步权重以提前测量。第 6000 步处在延长的余弦日程中，不能直接对照原报告终点。

实际数据 [dclm_gpt2_v6_long_20261219、v6_d640_train_upstream_20261219](/data/250010109/MoE_Router/experiments/1219_v6_long/inputs.access.json) 通过 strict。共 10086828553 个可用训练 token，原顺序前 81 个符合条件的分片逐一验哈希，剔除 41 篇短文。主模型原样，辅助 train_attn_exp.py 的旧导入路径改指本次词频桶。CPU 实例化 485399134 参数，其中非嵌入 453204574。Sol 负责[训练程序与测试](../../../../../Projects/small-model-moe/code/1219_v6_long/)，本会话负责输入整理、运行和验收。[五项测试](/data/250010109/MoE_Router/experiments/1219_v6_long/receipts/tests.log)均通过。通过修正后的 share 工作区兼容服务 18087 使用默认模板，[预览](/data/250010109/MoE_Router/experiments/1219_v6_long/receipts/dry.txt)与[启动清单](/data/250010109/MoE_Router/experiments/1219_v6_long/receipts/release.sha256)。SCO 原生容错请求最多三次重试，实际以平台回执为准。先跑单次双臂首步检查，通过后原地长训。

## 作业 om-cko436cs

[提交回执](/data/250010109/MoE_Router/experiments/1219_v6_long/receipts/submit-kv6-pair-1219a-20261219T141047Z.json) · [运行与恢复记录](/data/250010109/MoE_Router/experiments/1219_v6_long/receipts/certificate.md) · [首批复算](/data/250010109/MoE_Router/experiments/1219_v6_long/receipts/expected_first.json)

22:10:54 提交一次。平台确认单卡 Spot 和容错上限 3 次。首查为 STARTING。按两组共同进度比较，第 250 步为第一处验证和配对权重，32,736,000 个有效目标。只用于观察早期方向。

22:14 等待调度期间，在本地 CPU 以原投影及 bf16 自动混合精度检查 PyTorch 2.8。原 RMSNorm 与 RoPE 后 Q、K 为 fp32，V 为 bf16，触发相同类型要求。在两组进入 FlexAttention 时将 Q、K 转到 V 的 dtype。保留 V 和注意力掩码、GQA、softcap，原类和参数不改。原始运行快照的[启动清单](/data/250010109/MoE_Router/experiments/1219_v6_long/receipts/pre_compat/release.sha256)已保留。在没有 pod 输出和训练状态时更新同一作业的依赖与校验清单。[适配器](../../../../../Projects/small-model-moe/code/1219_v6_long/compat.py)与[梯度/形状单测](/data/250010109/MoE_Router/experiments/1219_v6_long/receipts/test_compat.log)通过 CPU 检查。此兼容改动不能保证与原作者 GPU 内核逐位相同。

22:15:58 北京时间，约五分钟启动观察结束。[平台作业](/data/250010109/MoE_Router/experiments/1219_v6_long/receipts/141552-job.json)为 STARTING，重试 0。[唯一 worker](/data/250010109/MoE_Router/experiments/1219_v6_long/receipts/141552-workers.txt)为 Pending，尚未分配主机，未见 pod 日志或第一步。保留原排队任务。没有 GPU 吞吐或完成时间估算。[实际投影的 CPU 接口复查](/data/250010109/MoE_Router/experiments/1219_v6_long/receipts/compat_real.log)通过 128 与 256 两种 V 宽度检查，GPU 内核、优化器首步和实机恢复仍待验证。后续首先核对同一 ID、run/smoke.json、两条日志和首批哈希。

## 22:18 按研究者要求改为两张单卡 Reserved

[原 Spot 已停止](/data/250010109/MoE_Router/experiments/1219_v6_long/receipts/141815-after-stop.json)。停止前排队，停后 SUSPENDED，worker Deleted，未发生更新，无进度可迁移。原宽度计划至此终止。研究者明确要求降宽并使用 Reserved，允许两臂各一张 H100。本次选 h100-1-reserved × 2，两个独立单卡运行。两组均从零开始，不另开第三组。

沿用上面的同位历史融合问题和判据。仅将 d_model 设为 384。每组 291350366 个参数，仍用 10 轮、8/4 头、头宽 128、五次写入、224 选 3、V0 旁路与原优化器。对照只替换融合输出。两组继续用同一份分片和相同顺序、固定 seed、目标数、日程。单臂单独通过首步门再继续，对账两臂初始权重和首批数据哈希。新增 100 步权重，250 步验证。进度只按共同完成步数比较。宽度与原版不同，不能外推至 640。

[数据复核](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/input_check.json) · [参数与首批复核](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/shape.log) · [执行根目录](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/)

排队前粗估取[恒杰 V7 基线](../../../../../Projects/small_model/users/HengjieCao/code/loop/results_v7/B_base_1500.json)的 4532.75 秒 / 1500 步，双卡转单卡若完美线性为 6.04 秒/步。按原作者理论计算量比 0.4002 / 0.6057 缩放为 3.99 秒/步。对应 3.52 或 5.34 天。上述两种情景用来排时间，硬件、带宽和实际实现不同，实测优先。

### 两个独立 Reserved 作业

| 条件 | 作业 | 记录 |
| --- | --- | --- |
| 原版融合 | om-a9ik0tdi | [提交](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/submit-v6d384-mix-1219a-20261219T142015Z.json) · [平台](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/142028-om-a9ik0tdi.json) |
| 最近 V | om-zxqopdp4 | [提交](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/submit-v6d384-latest-1219a-20261219T142015Z.json) · [平台](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/142028-om-zxqopdp4.json) |

[运行记录](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/certificate.md) · [训练入口](../../../../../Projects/small-model-moe/code/1219_v6_long/single.py) · [输入与代码校验](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/release.sha256)。上限 3 次原生故障重试。两臂独立写出，每组约 10B 输入目标不变。实验结束前不因某一步的验证结果提前停止。

22:25:21，提交后约五分钟。[融合组](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/142518-om-a9ik0tdi.json)和[worker](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/142518-om-a9ik0tdi.txt)、[对照组](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/142518-om-zxqopdp4.json)和[worker](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/142518-om-zxqopdp4.txt)均在等待资源。两组重试次数均为 0，尚未见 pod 输出和首步。保留这两个已排队的作业。启动后优先核验首步参数与批次哈希、事件和断点，再从两边共同的第 100 步权重开始测量。

## 22:43 保留失败并按原条件重提

[融合故障](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/144305-om-a9ik0tdi.json)与[对照故障](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/receipts/144305-om-zxqopdp4.json)均为 FAILED，三次自动重试已结束。两组各四份 [pod 记录](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384/acp_receipts/pod/) 都在第一个微批 backward 编译失败。Triton 需要 246784 字节，H100 片上上限 232448 字节。没有参数更新，没有可续断点。原目录保留。

研究者授权修复后重提。仅对 256 维拼接 V 的 FlexAttention 反向使用 32 × 32 块与两级流水。前向、掩码、精度、参数、采样、有效批量与假设及停止规则均沿用上文。新的 [reserved384b](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384b/) 复用同一批已校验输入和原初始 seed，两个 h100-1-reserved 各从 0 开始。技术预期为通过反向和首步门、断点读回及两组初始权重和首批哈希一致。未过门不作科学解读。

22:44 重提 [full om-ti7aiii5](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384b/receipts/submit-v6d384-mix-1219b-20261219T144407Z.json) 和 [latest om-lm1fv5fv](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384b/receipts/submit-v6d384-latest-1219b-20261219T144407Z.json)。见[执行记录](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384b/receipts/certificate.md)和[反向适配](../../../../../Projects/small-model-moe/code/1219_v6_long/h100_compat.py)。

22:51:26 启动复查。[融合组](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384b/receipts/145122-om-ti7aiii5.json)和[worker](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384b/receipts/145122-om-ti7aiii5.txt)、[对照组](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384b/receipts/145122-om-lm1fv5fv.json)和[worker](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384b/receipts/145122-om-lm1fv5fv.txt)均为 STARTING / Pending，未分配主机。重试次数均为 0，未见首步。维持队列，尚未验证 H100 上的反向编译。

23:21 启动复核。[融合首步](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384b/run_full/smoke.json)与[对照首步](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384b/run_latest/smoke.json)均已通过，两个初始参数哈希、首批输入哈希及索引逐项相同，首批哈希匹配独立预期。首步回读通过。两组 [平台查询](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384b/receipts/) 为 RUNNING，但 [pod 输出](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384b/acp_receipts/pod/)与 worker 实时流及分段 JSONL 分别停在第 18 步与 15 步，均已超过 20 分钟未更新，无法确认持续推进。未见第 100 步研究权重，未重提或改动运行中的作业。首步门不等同于训练完成。

## 23:45 卡住后的恢复判据

[H02](../../problem_anchors/10_loop_mechanisms/H02_kv_factorial/anchor_cn.md)。原配方和训练范围沿用。两臂再查仍为 RUNNING，分段日志约 45 分钟无更新，各节点 GPU 忙 100%，功耗约 112 / 120 W，训练进程主线程等待。下一批在工作空间可读。cuda-gdb 未返回有效 kernel 名。PyTorch 2.8 中分组乘的零长度归约存在[同类故障](https://github.com/pytorch/pytorch/issues/152668)，原专家路由直接累加 counts，空专家可能产生重复末索引。此为候选根因。若补齐空组后在旧停点附近看见空专家并持续完成更新，支持排查方向。若仍停滞，查新栈，不根据 GPU 利用率判定成功。

只停止原两个卡住的作业，保留失败、原断点、JSONL。两个新进程分别恢复同一组第 1 步全状态，舍弃未存盘的 17、14 步。输入、采样器、训练目标、精度和锁不变。运行时给专家矩阵乘加虚行，结果移除虚行，路由统计不变。补充看门狗，600 秒无进度时留栈并退出，由原生重试最多三次接管。验收看两个作业各自越过旧停点、完成第 100 步权重及全状态回读、后续继续更新。运行中的第 250 步首次验证用于排查。不能事先保证平台长期可用。

## 23:55 两组越过旧停点

[提交和配置核验](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/receipts/certificate.md) · [Sol 交接](../../../../../.research/runtime/collaborative-coding/CC-2CEEE5F64C/handoff.md) · [运行适配](../../../../../Projects/small-model-moe/code/1219_v6_long/h100_progress.py)。两张 Reserved H100 各一组，宽 384，76,294 步，预期每组 10,000,007,168 个输入词元。融合 om-fsjq7wfx、对照 om-nxds8k0q。未改模型、训练目标、真实计数与采样顺序。

两组实际重新加载了第 1 步，补行前统计的空专家峰值在第 2、3、4 步，融合为 1、1、2，对照为 3、2、1。二者均继续训练到第 80 步以上。空组存在且处理后能跑，旧作业没有设备栈，不能把空组认作唯一确定的原因。分组乘保留原算子，每个专家增加一行零输入，丢弃这一行的输出，真实行映射一一对应。分块和舍入可能改变训练轨迹。原日志留作工程证据，不将未落盘的重复步骤再计入有效训练量。

[隔离进程的超时检查](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/receipts/watchdog-check.txt)中把时间临时缩为 2 秒，按时刷新 5 次存活，模拟停滞后成功留栈、以非零码退出。生产配置仍为 600 秒，未人为中断生产作业测试平台重试。

[运行环境回归](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/receipts/regression-worker-env.txt) 11 项通过。本机默认 protobuf 破坏旧版 TensorBoard 导入，保留[两项初次失败](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/receipts/regression.txt)。随后按生产启动器原有的 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python 重跑，未改生产任务。

## 23:56 两臂通过第 100 步后的恢复验收

[读回结果](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/receipts/resume-read.log) · [校验逻辑](../../../../../.research/runtime/1219_write/resume_check.py) · [权重目录清单](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/receipts/step100.catalog.json)。各自权重 139 个模型条目与全状态断点逐元素相等且有限，Adam 状态步数均为 100，Muon 缓冲各 37 份，采样游标均 12800，前 12928 个行索引及采样随机状态相同。初值和首批哈希相同。读回时融合已连续更新至第 115 步，对照第 107 步。最近 30 步中位每步 2.375、2.352 秒。照此速度每组总训练约 50 小时，未计评估、存盘、资源和重试。核验后继续运行。训练结果需在共同步数和固定验证集比较。

可直接测量的权重为 [融合](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/run_full/weights_000100.pt) 和 [最近 V](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/run_latest/weights_000100.pt)。下一次共同里程碑为 250 步。当前不根据训练损失裁定架构。

## 12 月 20 日 00:03 两组完成首次验证，存盘后继续训练

[第 250 步读回](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/receipts/resume-read250.log) · [同一步权重目录清单](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/receipts/step250.catalog.json) · [融合日志](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/run_full/full/) · [对照日志](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/run_latest/latest/)。

共同训练 32768000 个输入、32736000 个有效目标。验证均为相同 1024 行、1047552 个目标，频次桶计数逐项相同。历史融合 5.497900，最近 V 5.533830，差 −0.03593 nat/词。首个验证点、单种子，不裁定架构。两个第 250 步权重与当时的全状态模型逐项相等，优化器步数与采样器游标 32000 匹配，读回时已达第 259、255 步，继续执行到原目标。下个共同验证步为 500。

## 12 月 20 日 01:56 第 3000 步的共同起点和断点复核

两张原 Reserved 作业继续，无新申请。第 3000 步每臂训练 393,216,000 个输入，392,832,000 个下词目标。相同验证集 1,024 行 × 1,023 目标，桶分母一致。V6 为 3.632738，Latest 为 3.659722，差 −0.026984 nat。共用的 250、500、1000、1500、2000、2500、3000 七个检查时点方向一致。各为同一条训练轨迹，不作七次重复。

[在跑状态和共同验证记录](../../../../../.research/runtime/1220_kv/health/175637.json) · [独立身份与来源](../../../../../.research/runtime/1220_kv/assets/weights_003000.catalog.json) · [访问](../../../../../.research/runtime/1220_kv/assets/weights_003000.access.json) · [断点复查](../../../../../.research/runtime/1220_kv/restore3000.log) · [检查程序](../../../../../.research/runtime/1220_kv/restoreproof.py)。每臂第 3000 步完整恢复状态与导出权重逐张量相同。相同起点摘要和 sampler 排列。两条实际日志来自第 1 步恢复后的第 2 步起，连续到此快照。两臂分别保留 98、90 组 Adam 状态，各有 37 组 Muon 状态。模型张量同为 139 项，不表示有效计算量和有梯度参数相同。两项作业持续以原计划到总计 10B 输入。

<a id="snapshot-1220"></a>

## 12 月 20 日 06:56 北京时间，分析暂时固定，训练继续

按星宇的指示只读两份持续写入的训练日志。06:54:25 至 06:56:21，V6 从 10,342 到 10,390 步，Latest 从 10,387 到 10,433 步。第二次读取时分别已处理 1,360,508,160 和 1,366,138,752 个有效预测目标。两条日志均有新的训练行。以下数值属于该次快照，不是训练终点。

| 原 Reserved 任务 | 训练日志 | 第 10,000 步验证 NLL | 6000 步权重 | 滚动恢复文件 |
|---|---|---:|---|---|
| V6 历史融合 · om-fsjq7wfx | [run_full](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/run_full/full/from_000001_81d6e8a2d1614e91920efc2080a86a93.jsonl) | 3.409002 | [权重](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/run_full/weights_006000.pt) | [checkpoint.pt](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/run_full/checkpoint.pt) |
| Latest 最近 V · om-nxds8k0q | [run_latest](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/run_latest/latest/from_000001_1d5347f9d8a94b42a7b075c6d4e528b7.jsonl) | 3.426669 | [权重](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/run_latest/weights_006000.pt) | [checkpoint.pt](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/run_latest/checkpoint.pt) |

共同第 10,000 步每臂已读 1,310,720,000 个输入，1,309,440,000 个有效目标。验证同为 1,024 行 × 1,023 个目标，合计 1,047,552 个，五桶分母相同。V6 减 Latest 为 −0.017667 nat/目标。这是一对训练轨迹的原生验证，不能当成低位压缩试验或门重排预测的验证。这里的 full 是五写点 V6，与 d160 的逐轮 Full 不同。

两组各一张 Reserved H100，维持既有 [76,294 步计划](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/run_full/config.json)。本次没有停止、重提、恢复或改动作业。6000 步仅核到两份发布文件存在，未加载、未验收、未做机制干预。滚动文件会继续变化，不能拿当前滚动状态追认第 6000 步。最后做过同一步完整状态逐项核对的是上面的第 3000 步。[分析冻结点与恢复入口](../1220_kv/log.md#freeze-1220)。

## 2026-12-20　星宇确认暂停两臂，保留断点

两组均 SUSPENDED，worker 删除。[V6](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/om-fsjq7wfx.stopped.json) 记录至 31,618 步，[Latest](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/om-nxds8k0q.final.json) 至 31,742 步。可恢复点分别为 [31,600](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/retained_1220/full.pt) 和 [31,700](/data/250010109/MoE_Router/experiments/1219_v6_long/reserved384c/retained_1220/latest.pt)，各自保留完整状态的硬链接，原滚动文件及各里程碑未删。未落盘的 18、42 步不作为恢复进度。两个断点均已读取，检查模型、Adam 和 Muon 有限性、步数、随机状态字段及采样位置。此次未重启旧训练。[资产](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/stop.catalog.json) · [访问](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/stop.access.json) · [复核输出](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/stop.verify)。

共同验证第 31,500 步，每组已训练 4,124,736,000 个有效目标，在相同的 1,047,552 个验证目标上 V6 为 3.245928，Latest 为 3.259900，差 −0.013973 nat/目标。两组都保留 V0 直读，Latest 只把融合支路改为最新写入值。结果只适用于当前种子和 0/1/2/4/6 刷新日程。[替代计划](../1220_unet2/log.md)比较两组 V7，不继承这些断点。
