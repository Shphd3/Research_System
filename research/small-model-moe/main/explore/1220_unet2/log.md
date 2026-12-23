# V7 A unet2 在 d384 的训练对照

[H13](../../problem_anchors/10_loop_mechanisms/H13_kv_grain/anchor_cn.md) · [V6 和 Latest 的同预算长训](../1219_loop/long.md) · [恒杰的实现](/data/250010109/Research_System/Projects/small_model/users/HengjieCao/code/loop/v7_arch.py) · [双卡训练入口](../../../../../Projects/small-model-moe/code/1220_unet2/train_v7.py)

## 2026-12-20 运行前约定

星宇选定单个 V7 A unet2，双 H100 Reserved，与已有 d384 对齐。此为 H13 的训练延伸，既有 E13 冻结判断保持原口径。冻结模型的相邻位置共享可能损害读取。如果模型从头适应中段的粗位置，跳接仍可传回全长细节。AI 假设为同训练词元下，unet2 终点验证 NLL 低于 V6。高于或持平即不支持这一严格方向。先对齐同一步原生验证，主差为 unet2 减 V6，Latest 作第二参照。中途结果只记趋势，单种子不判普遍性。缺同源配置、相同分母或有效训练量时不裁定。

L0–L3 全长，L4 前每两个相邻的隐藏状态取均值，L4–L6 半长，L7 只回填已完成的块并加回跳接。写点 0/1/2/4/7。与 V6 的 0/1/2/4/6 相比，同时改变刷新位置、投影组、深度混合路径和专家处理行数。它检验整套架构。单独归因需有相同刷新位置的 stride=1 组，本次未开。中段行数不代表端到端常驻缓存、延迟或算力收益。

沿用相同初始化、语料、顺序、全局 128 行、每行 1024、每步 130944 有效目标，种子 42，纯下词 CE、AdamW 与 Muon ×2、峰值 0.0006、预热 200 步、余弦、裁剪 1。76294 步，10000007168 输入，9990241536 有效目标。每卡 8 行累积 8 次，合并梯度后裁剪，每次更新后平均两卡的使用率与专家偏置。单卡 V6 串行处理 16 个微批，路由缓冲和浮点轨迹有差异。第 250 步及随后每 500 步比较相同验证前 1024 行的 1047552 个目标。末步均取 4096 行。仅比较原生窗口，分桶核分母。吞吐另计 GPU 数。

执行采用 acp，按用户指定双卡扩展已有 h100-2-reserved-hier-teacher 的本次适用范围，shphd-lite-0911，沿用 PyTorch 2.8 cu128 层。[预览](/data/250010109/MoE_Router/experiments/1220_unet2/d384/receipts/dry.log) · [输入](/data/250010109/MoE_Router/experiments/1220_unet2/d384/receipts/inputs.access.json) · [代码](/data/250010109/MoE_Router/experiments/1220_unet2/d384/receipts/release.sha256) · [协作](/data/250010109/Research_System/.research/runtime/collaborative-coding/CC-E5524E604F/handoff.md) · [测试](/data/250010109/MoE_Router/experiments/1220_unet2/d384/receipts/tests.log) · [初始化与首批](/data/250010109/MoE_Router/experiments/1220_unet2/d384/receipts/init.log)。实际资产 dclm_gpt2_v6_long_20261219、v6_d640_train_upstream_20261219 和 loop_v7a_unet2_source_20261220 已 strict。宿主默认 torch 缺少 FlexAttention，改用原 d384 依赖层复核。

本主会话看启动。单次提交内首步检验双进程、损失与梯度有限、双优化器更新、计数、TensorBoard 与完整断点回读，失败不绕过。每 100 步和里程碑写滚动断点，额外留存 100/250/500/1000/3000/6000 步及每约 2B 权重。平台故障重试上限 3，恢复核对数据、配置、游标与两卡 RNG。日志为 run/unet2，TensorBoard 为 run/unet2/tensorboard。只交这一组，不改动既有训练。

## 作业 om-b89bcz1u

[提交与复查](/data/250010109/MoE_Router/experiments/1220_unet2/d384/receipts/certificate.md) · [同一步比较程序](../../../../../Projects/small-model-moe/code/1220_unet2/compare.py) · [V6 与 Latest 对照快照](/data/250010109/MoE_Router/experiments/1220_unet2/d384/receipts/matched.csv)。两组同窗口对照的第 250 步 NLL 为 5.497900、5.533830，分母均为 1,047,552。第 30,500 步分别为 3.251917、3.266207。保留原任务 om-fsjq7wfx 与 om-nxds8k0q，不把对照间差异记作 V7 收益。

12:52:59 UTC，[调度记录](/data/250010109/MoE_Router/experiments/1220_unet2/d384/receipts/125259-job.json) 仍为 STARTING，[双卡 worker](/data/250010109/MoE_Router/experiments/1220_unet2/d384/receipts/125259-workers.txt) 等待分配。原两组已共同完成 [31,000 步验证](/data/250010109/MoE_Router/experiments/1220_unet2/d384/receipts/matched-update.csv)。V7 待首步，尚无验证结果。下次先查同一 ID 与持久化日志。

## 2026-12-20　V7 A base 对照运行前约定

星宇指定 base 使用单机两张 5090 Spot，实测调好显存后才提交长训。沿用[原问题](/data/250010109/Research_System/research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H13_kv_grain/anchor_cn.md)和本页训练约定。[恒杰 LoopA](/data/250010109/Research_System/Projects/small_model/users/HengjieCao/code/loop/v7_arch.py) 的 base 和 unet2 都在 L0、1、2、4、7 写入，base 全程保留 1024 个位置，其余采用 unet2 的 d384 模型设置。AI 预期若中段减半造成信息损伤，即使从头适应，相同训练词元下 unet2 的验证 NLL 也会高于 base。若相同或更低，不支持该方向。差值记 unet2 减 base，主判据为终点 4096 行，早期从第 250 步同一验证子集开始。该对照包含中段计算、历史路径和回填的联合变化。卡型、浮点路径及可能的微批差异限制归因，不能直接比较墙钟速度。

沿用同一 DCLM、训练顺序、初始化、128 行全局批、单步 130944 目标、峰值学习率、优化器及 76294 步日程。双卡均从每卡 8 行累积 8 次开始，验证每批 8 行，按有效目标汇总。若余量不足先减小微批，保持全局批次并如实记录路由状态更新频率的变化。[严格输入检查](/data/250010109/MoE_Router/experiments/1220_v7base/d384/receipts/inputs.access.json)沿用上文三个资产 ID，默认镜像加同一 torch 2.8 cu128 层，已查编译架构含 sm_120。平台 acp，5090-2-spot，shphd-lite-0911，主会话看启动，不操作 unet2 等原任务。

独立测试做 2 步全量更新，存盘重启恢复第 3 步，含全长原生验证前 32 行、两卡梯度合并和优化器状态。每卡峰值保留量须低于总量 90%，设备余量至少 10%，损失与梯度有限、目标计数正确、首批和初始化对齐、断点恢复成功。若不通过，停止正式提交并调整后再测。通过后仅提交一条从头长训，独立目录，不计入测试步，保留 100 步滚动和原里程碑权重，按 Spot 的原始断点恢复。

### 5090 Spot 独立资格测试

[协作与验收](/data/250010109/Research_System/.research/runtime/collaborative-coding/CC-F913615E08/handoff.md) · [对照入口](/data/250010109/Research_System/Projects/small-model-moe/code/1220_v7base/train_base.py) · [本地回归](/data/250010109/MoE_Router/experiments/1220_v7base/d384/receipts/regression.log) · [初始提交](/data/250010109/MoE_Router/experiments/1220_v7base/d384/receipts/submit-v7base384-smoke8-1220-20261220T130624Z.json) · [核验规则](/data/250010109/Research_System/Projects/small-model-moe/code/1220_v7base/qualify.py)。2026-12-20 13:06:27 UTC 已提交测试 pt-dot4mooz，单机两卡、微批 8。该任务最多 3 步，不会自行变成长训。长训另从第 0 步开始，使用相同源码和测试通过的微批。

[当前阶段和资格判断](/data/250010109/MoE_Router/experiments/1220_v7base/d384/receipts/stages.md) · [执行与恢复](/data/250010109/MoE_Router/experiments/1220_v7base/d384/receipts/certificate.md)。此前 8 行测试排队，已在本地启动仅用于这一组的条件提交。若微批 8 显存不足则测 4，只有达到预定条件才允许长训。缺测不报通过。

## 12 月 20 日 · 星宇改为两组单卡 H100 Reserved

本段覆盖此前 unet2 双 H100 与 base 双 5090 的计划。旧 [unet2](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/om-b89bcz1u.final.json) 和 [5090 测试](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/pt-dot4mooz.final.json) 在排队阶段停止，本地条件提交进程退出，均无训练步。按星宇确认，[V6](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/om-fsjq7wfx.stopped.json) 与 [Latest](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/om-nxds8k0q.final.json) 停止并保留断点。详见[停止核验](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/stop.verify)。

[H13](/data/250010109/Research_System/research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H13_kv_grain/anchor_cn.md) 的训练延伸。沿用上文 unet2 减 base 的主比较。AI 预测中段减半若损伤预测，前者的同训练量验证 NLL 将更高。两者持平或更低则不支持。二者都用恒杰 LoopA，在 0/1/2/4/7 融合，配置只差 stride 1 与 2，检验整个中段缩短与恢复路径。V6 对 Latest 比较 L6 日程下的历史 V 融合。V7-base 对 Latest 同时改变融合与刷新日程，不能单独识别 V7 上的融合效应。

执行采用 acp、h100-1-reserved、shphd-lite-0911，每组独立一张，沿用 V6 的 torch 2.8 cu128 层、单卡每批 8 行累积 16 次、验证每批 16 行和原生窗口。种子 42，d384、1024 词、全局每步 128 行，76294 步约 10B 输入，优化、损失与保存计划同上。两组从共同初值独立训练，首步核对损失、梯度、更新、TensorBoard、计数与断点，失败不越过。主会话检查启动，故障重试上限 3。上文双卡路由同步方案及 5090 显存条件均由本方案替代。[严格资产检查](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/inputs.access.json)核对前述三个输入，[本地验证](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/models.log)核对实际模型参数及首批哈希，[代码](/data/250010109/Research_System/Projects/small-model-moe/code/1220_pair/pair_single.py)及[协作验收](/data/250010109/Research_System/.research/runtime/collaborative-coding/CC-F380A355B5/handoff.md)。[base 预览](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/base.dry) · [unet2 预览](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/unet2.dry)。

[单卡提交及复查](/data/250010109/MoE_Router/experiments/1220_pair/d384/receipts/certificate.md)。Base 为 om-6s6pdxbf，unet2 为 om-h3rkfn8v。平台分别确认单 H100 Reserved。两组 291,350,366 个参数，CPU 初始化和首批哈希一致。运行状态以回执中的最新检查为准。

## 12 月 20 日 · V7-nomix 运行前约定

星宇指定 computing_cluster_01g_02 验证能否加一组单卡 V7-nomix。[H13](/data/250010109/Research_System/research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H13_kv_grain/anchor_cn.md) 的增量对照固定 V7-Base 的 L0/1/2/4/7 写点与全长输入。沿用旧 Latest 的定义，只把同一位置的历史加权和换成本次写出的 V，在两次写入之间沿用。保留 V0 直读、Q 门和隐藏状态混合。slot_gates 仍在模型内，但融合支路不再给它们梯度。AI 假设是历史融合有助于这一日程下的预测。主差取同训练目标下 nomix 减 Base 的验证 NLL，终点差值非正则不支持。第 250 步起对齐中途趋势。单种子结果不能直接判定其他刷新策略。

[工作区绑定](/data/250010109/MoE_Router/experiments/1220_nomix/d384/receipts/binding.json)和[资源表](/data/250010109/MoE_Router/experiments/1220_nomix/d384/receipts/worker_specs.json)确认可选单卡，空余量未知。沿用本页单卡设置，acp / computing_cluster_01g_02 / shphd-lite-0911，单卡 Reserved，实机 H100 核验后才运行。同 d384、全局 128、1024 长度、微批 8、累积 16、种子 42、76,294 步、首步检查和保存计划。原 V7 两组不变。[输入](/data/250010109/MoE_Router/experiments/1220_nomix/d384/receipts/inputs.access.json) · [最小改动生成器](/data/250010109/Research_System/Projects/small-model-moe/code/1220_nomix/nomix.py) · [协作验收](/data/250010109/Research_System/.research/runtime/collaborative-coding/CC-CD732CC673/handoff.md) · [预览](/data/250010109/MoE_Router/experiments/1220_nomix/d384/receipts/dry.log)。主会话查启动。

[提交与复查](/data/250010109/MoE_Router/experiments/1220_nomix/d384/receipts/certificate.md) · [V7-nomix 任务 om-0commqeq](/data/250010109/MoE_Router/experiments/1220_nomix/d384/receipts/submit-v7-nomix-d384-1220-20261220T132826Z.json)。配置、数据顺序、初值与 V7-Base 在 CPU 核验相同。Base 和 unet2 均已经通过实机首步，[原任务快照](/data/250010109/MoE_Router/experiments/1220_nomix/d384/receipts/controls.json) 分别达到 119、100 步。不能把不同步训练损失当成对照结果。
