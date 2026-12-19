# 同一位置的中间轮 V 值得单独保留吗

[H02](../../problem_anchors/10_loop_mechanisms/H02_kv_factorial/anchor_cn.md) · [上一轮](log.md) · [执行目录](/data/250010109/MoE_Router/experiments/1219_loop/micro/) · [V6 模型与训练器](../../../../../Projects/small-model-moe/code/1219_loop/)

## 12 月 19 日 10 时 32 分　跑前约定

用户要照图尽快在小模型上对比。按恒杰 d640 源码和昨晚的 Sol 实现，缩至 d64，保留十轮、A/B/C、L0/1/2/4/6 写、V0 旁路、TokMix、局部 256 和全局窗口、原路由更新。四个查询头、两个 KV 头、头宽 16。8 选 3，路由和共享专家宽度分别 96、48，门低秩宽 8。昨晚 d160 在 L6 逐源删 V1、V2、V4 各比删 V0 或 V6 影响小，但中间来源也许互相补偿。AI 提出的最小变化为每次写入只让第一份和最新 V 进入主融合并重新做 softmax。比较恒杰完整融合 v6、两端融合 ends、主支仅用最新 latest。其余参数表与初始化逐种子同哈希，门屏蔽未物理删参。新对照训练全程限制来源。比单次删源更直接回答学习时能否适应，两端方案未修改跨位置注意力。先不扩展配方。

预测在短训练内 ends 低于 latest，且接近 v6。若 ends 高于 v6 且三颗同向，中间 V 可提供两端难以替代的收益。若 ends 和 latest 都能胜过 v6，优先查训练进度。若 v6 和 ends 互有胜负，不称等价。看三个种子的逐对符号和均值，首颗可快报，最终以 128 步为准。不依观测改步数或挑种子。

只在本机 MIG 运行，约定 1213、1214、1215，3×3 训练。先用各一两步检查尺度、遮罩、有限值、日志与起点。由 Sol CC-D0713D2D1B 对现有 train.py 加入口。按同一行序读 DCLM，原始 16384 词表，16 行 × 511 个预测 × 128 步 = 1046528 个训练目标。每 32 步及起点用前 128 验证行共 65408 个目标，损失为 nat/目标。AdamW 预热 7 步、峰值 0.0006、余弦至 10%、矩阵衰减 0.1、裁剪 1。按已有训练器记录 TB、学习率、梯度、更新、目标数和五个快照。数据 history_routing_gemma16k_dclm_reconstruction_1211 [严格检查](/data/250010109/MoE_Router/experiments/1219_loop/micro/inputs.json)及[哈希](/data/250010109/MoE_Router/experiments/1219_loop/micro/inputs.sha256)。约定完成九次及核验即停，最长 30 分钟，不开远程训练，不重置额度。若起点不匹配或检查出错，保留现场后修复重试。这里只能判断小预算学习曲线，不能判 d640 上限。

三个模型各 2 步短测通过，初始哈希相同。另在 263 位输入上验证未来遮罩和非均匀权重下的被屏蔽梯度为零。按原约定转正式。

## 10 时 35 分　补充冻结读数

第一颗 d64 128 步时 Latest 最低。回读原有 d160 训练曲线，256 步和 1024 步 V6 相对 Latest 的平均差由 +0.01257 转为 −0.02028。为避免跨宽度归因，单独利用既有模型检查同一训练中来源的作用能否变化。事后提出，非 d64 跑前假设。仅复用 Sol 的 micro.build_model(arm, cfg) 和 train.evaluate，按原验证第 1–256 行、batch 32、BF16，分别对 1213–1215 的 d160 完整融合 256 和 1024 步参数原样、主支只留两端、只留最新。每臂独立严格载入同一份训练状态。原样与对应训练的验证差若超过 0.001 先查原因。AI 预测晚期删中间的损失会比早期大，若不成立则不能用中间来源逐渐重要解释训练排序翻转。只比较训练后立即切换读法，不把切换与从头训练混用。原表的[早期](/data/250010109/MoE_Router/experiments/1219_loop/micro/early_access.json)和[末步](/data/250010109/MoE_Router/experiments/1219_loop/micro/ref_access.json)输入 ID 为 loop19_v6_{seed}_step_000256 及 001024。不新增训练。

## 结果与限制

[离线图与实测](../../../../../daily_research_reports/1219/loop_micro/index.html) · [验证损失](../../../../../daily_research_reports/1219/loop_micro/results/eval.csv) · [成对差值](../../../../../daily_research_reports/1219/loop_micro/results/paired.csv) · [冻结数表](../../../../../daily_research_reports/1219/loop_micro/results/d160_frozen.csv)。

九次训练各 128 步达到预定终点，每个模型 1290774 个登记参数。三种子 V6 7.41714，Ends 7.42425，Latest 7.41739。Ends 减 Latest 三次分别 +0.01175、+0.00174、+0.00710，违背两端会胜出的预测。Ends 减 V6 为 +0.00044、+0.02172、−0.00082，均值 +0.00711 由 1214 主导。完整相对最新仅 1214 赢，暂保留两者。独立只读复核时前两颗已完成，第三颗的符号改变说明三颗必须分列。

宽 160 的后验冻结分析重新载入同一权重，用相同原生通路验证的最大偏差小于 0.000002。改两端的增量从 +0.01348 到 +0.09889，三颗均扩大。改最新从 +0.09385 到 +0.63227。干预发生在各次写入，区别于先前只动 L6。门重分配、多个写入点及后续状态变化仍混在一起。AI 解释仅为晚期权重对原生读取方式更敏感。不能推出任何长期训练都必须保留中间 V。后续建议单写入点对照，尚未执行。

[Sol 训练入口](../../../../../.research/runtime/collaborative-coding/CC-D0713D2D1B/handoff.md)与[汇总](../../../../../.research/runtime/collaborative-coding/CC-E583224D2C/handoff.md)复用同一会话。按 [源码哈希](/data/250010109/MoE_Router/experiments/1219_loop/micro/code.sha256)核对版本。测试 10 项通过，独立审查定量口径、未来遮罩和梯度。[审查记录](/data/250010109/MoE_Router/experiments/1219_loop/micro/audit.log)覆盖九个 TB 标量坐标和数值、各步有限梯度、同起点、45 个状态逐个严格加载。[清单](/data/250010109/MoE_Router/experiments/1219_loop/micro/checkpoints.catalog.json)中 micro19_{arm}_{seed}_step_{六位步数} 全部[可读](/data/250010109/MoE_Router/experiments/1219_loop/micro/checkpoints.access.json)。并用本机 MIG，不统计效率。未重置额度。

复算在 Projects/small-model-moe/code/1219_loop 运行 micro.py。参数 --arm v6、ends 或 latest，--steps 128 --batch 16 --eval-every 32 --eval-rows 128，--seed 1213 至 1215，--data 为前述资产目录，--out 为新目录。micro_results.py --root 指向含 train 的执行目录，--out 为全新目录。冻结对照以各 step 配置 cfg 和 micro.build_model(arm, cfg) 加载原始 V6 state_dict，并调用 train.evaluate。
