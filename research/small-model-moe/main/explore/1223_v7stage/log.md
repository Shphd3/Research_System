# 12 月 23 日　V7 每段首写

[H19](../../problem_anchors/10_loop_mechanisms/H19_stage_write/anchor_cn.md) · [测前预测](protocol.md) · [构建程序](../../../../../Projects/small-model-moe/code/1223_v7stage/) · [训练根目录](/data/250010109/MoE_Router/experiments/1223_v7stage/)

星宇本轮明确授权一组 h100-1-spot。原用户任务清单无该训练。此前 V7-Reuse 改的是 V0 注意力读出，写入表仍有 L2。当前沿用原训练内首步检查。提交前原池的 Spot 汇总空闲 0，规格和 AFS 挂载核验通过。主线作业和其他对照均不变。

北京时间 00:45:35 创建单卡 H100 Spot 作业 om-vdivs1cu。已核对平台所有者、命令、单卡、配额和故障重试，初查 STARTING / Pending，尚无开跑时间。[凭证及提交回执](/data/250010109/MoE_Router/experiments/1223_v7stage/receipts/certificate.md) · [读者逐层核验](/data/250010109/MoE_Router/experiments/1223_v7stage/receipts/verify.log)。158 个入口检查通过。

## 组会判断所用的原始结果复核

[只读复算代码](../../../../../Projects/small-model-moe/code/1223_v7stage/check_overlap.py) · [原始结果与完整曲线至 6000 步](/data/250010109/MoE_Router/experiments/1223_v7stage/receipts/overlap-check.txt) · [原干预](../1222_stage_write/effects.csv) · [配对差](../1222_stage_write/comparisons.csv)

**新增几何核对。** 仅复核原有投影，未调用模型。V7-Base 61036 步，按 MMLU 题干前 32 词元 512 题及不重复的前 24 词元 256 题分别复算。每头取 RoPE 后、未中心化 K 的 8 个右奇异方向，双方基交叉矩阵元素的平方和除以 8。按原顺序每四科一组，组名是数据代理。每题保持 K2 不变，改与另外一道同科题、同组其他 3 科各 1 题、其他 12 科各 1 题的 K1 比较。异题只测几何。同题、同科异题、同类异科、跨类的均值百分比分别为 68.54、50.69、49.24、48.90，复核 68.98、50.56、48.80、48.30。题目配对依赖、词面相似、位置与题型未排除。不可把差值当语义信息占比。

**真实换键。** 上述同题数值逐题与 H19 表一致。只把 L2 读的 K2 换为 K1，保留 Q2、F2 及后续原缓存，题干末 8 个目标的损失差与重合度的 Spearman 相关为 +0.0951、−0.0405。未观察到能复现的反向排序。没有做答题准确率或学习长尾的检验。另在两批网页中，L2、3 同时改读 F1 的增损为 0.11268、0.09039，改读 K1 为 0.01403、0.01844。联合换读相对进一步从后续候选中撤去 V2 的差额约 0.00150、0.00105，复核区间包含零。条件效应不能外推到单独去掉历史 V2 或重训。

**训练中间观察。** 三条训练日志的实际初始化、首批、数据摘要与训练参数已比对。种子 42，第 6000 步累计 785664000 个有效训练目标，验证均计 1047552 个目标。加写位置 L2、L5、L8 的目标均值 NLL 为 3.494875、3.492282、3.507183。1500 到 6000 每 500 步均为 L5 低于 L2，L2 低于 L8。不同检查点相关，这不是跨种子结论。新首写对照尚无得分。固定写入总数时，选择位置会同时改变后续可见 V 与全局或局部读取范围。

在仓库根目录可用下方命令读取原存档，核验口径。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B Projects/small-model-moe/code/1223_v7stage/check_overlap.py /data/250010109/MoE_Router/experiments research/small-model-moe/main/explore
```

00:50:29 北京时间复查，平台 [任务](/data/250010109/MoE_Router/experiments/1223_v7stage/receipts/165029-stage.json) 为 STARTING，[worker](/data/250010109/MoE_Router/experiments/1223_v7stage/receipts/165029-stage.workers) 为 Pending。尚未分配设备，启动时间未知。

## 09:01　StageFirst 第一次人工续训

原作业 om-vdivs1cu 于北京时间 06:11:03 失败，worker 已删除。四段 pod 记录与最多 3 次平台重试相符。末段第 972 步损失有限，无可见 Python 报错，平台未给出终止原因。检查滚动 checkpoint 元数据为第 900 步，包含采样器与随机状态。星宇授权再用一张 H100 Spot 从本组断点续训，901–972 重算只计一次。原 [H19](../../problem_anchors/10_loop_mechanisms/H19_stage_write/anchor_cn.md) 和 [测前对照](protocol.md) 不变。若同进度首写组追平 Base，削弱 L2 必需解释。若落后，需再比同写入数的 L5、L8，才能判断位置。沿用原清单，输入及断点 [核查](/data/250010109/MoE_Router/experiments/1223_v7stage/receipts/resume01/check.log)，[命令](/data/250010109/MoE_Router/experiments/1223_v7stage/receipts/resume01/stage.dry)。

09:01:49 北京时间单卡 H100 Spot 续训 om-5de4vvtv 创建，09:01:58 启动。实际加载到 900，写入新段，已过第 910 步。重算首步在新卡上有小幅数值差异，详见[续训证书与回执](/data/250010109/MoE_Router/experiments/1223_v7stage/receipts/certificate.md)与[新段训练记录](/data/250010109/MoE_Router/experiments/1223_v7stage/run_stage/stage/from_000900_94cff084fd4d43d49554436d6bf0cecc.jsonl)。旧段保留作诊断。其他 V7 作业未修改。

09:09 启动复核结束。已实际越过原失败位置并验证、保存到第 1000 步。记录见[续训凭证](/data/250010109/MoE_Router/experiments/1223_v7stage/receipts/certificate.md)。同一验证集上首写、加 L2、加 L5、加 L8 的 NLL 依次为 4.026370、4.009617、4.010842、4.024776。此处仅确认早期进度，不能用来替代 61000 步主比较。
