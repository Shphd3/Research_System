# E01 共享 Attention 公共分差与长尾更新重叠的执行记录

[Protocol](protocol.md) · [Anchor](../../../problem_anchors/08_common_tail_attention_overlap/anchor_cn.md) · [日期日志](../../../explore/1210_common_tail_attention_overlap/log.md)

## 证据口径

本轮估计已训练共享 Attention 在真实事实检索上的公共分差与参数重叠，并用有限扰动检验两个量能解释哪些行为。主秩为 8。所有答案损失都是教师强制下的首目标词元 NLL，单位为 nat。成对重采样以同一组两个 Wikipedia 页为单位，每组有两个问题，每题各有两种候选顺序。

PopQA 的 Wikidata 关系与答案用于选取原始 Wikipedia 句子。每个主体页面最多贡献一条事实。关系线索、主体字符串和答案文字同时出现才进入候选。每类按主体月访问量分别取最高与最低四分位数，再在同一关系和热度组配对两个答案首词元不同的主体。面板保留作者、导演、体裁、编剧四组。频率权重为确切匹配的低热度候选池计数，分别为 296、284、158、133。粗筛可留下含有多种事实的句子。高频与低频是这一来源内的热度分层。[PopQA](https://huggingface.co/datasets/akariasai/PopQA) · [Wikipedia 原文快照](https://huggingface.co/datasets/ryannoonan/popqa-wikipedia-contexts)

四个用途的页面完全分开。稳定公共候选要求正确首词元在两种顺序都排在配对干扰答案首词元之前。每个状态的实际公共目标由基线筛出。A0 三个阶段共用 37B 选定的公共题目，因此早期状态的公共 NLL 反映对同一批题的真实表现。各模型的梯度和 Q/K 方向从各检查点重新拟合。[面板清单](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/panel/manifest.json) · [逐提示数据](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/panel/panel.jsonl)

## 实际条件

- **读取。** 在选中层的最后一个查询词位取原生 Q、K，逐头拟合未中心化公共方向。每个候选的首答案位置用于算 \(A\)，证据答案跨度内所有词元的注意力权重之和用于算证据质量。只在该查询行替换分数，保持候选、V、掩码和后续模型固定。完整分数回放、公共分数删除和三次同秩随机删除使用相同计算路径。
- **重叠。** 对选中层的 Q/K/V 联合权重，从公共样本逐目标梯度构造未中心化 Gram 矩阵。从独立低热度事实算关系簇内平均梯度。分别报告构造更新的样本和独立长尾样本的 \(\kappa\)。随机参照是同秩各向同性参数子空间。读数表里的 \(\kappa\) 区间是在固定公共基下对长尾文档对重采样得到的。
- **更新。** 每个长尾簇各构造原始 SGD 方向、同学习率的投影方向和等位移范数的原始方向。原始扰动的相对权重范数为 \(5\times10^{-5}\) 和 \(10^{-4}\)。每簇各用自己的梯度范数换算步长。v1 的 \(1-\kappa\) 对应各簇等步长的小步一阶比例。实际有限步比较在簇内固定步长，并额外校验独立留出梯度给出的一阶预测。更新通过 QKV 线性层输出的 \(X\Delta W^\top\) 加项实现，每次结束恢复原生前向。

## 环境、来源与修订

执行使用单张 H100 MIG 3g.40gb、Torch 2.3 NVIDIA 与本地 Transformers 4.53.3。Qwen3-0.6B 与 A0 使用 FP32 前向，Qwen3-8B 使用原生 BF16。三种模型的 tokenizer JSON 散列一致。模型身份、状态路径、逐层原生回放误差、直接反传核对、零扰动恢复、耗时和峰值分配在各运行回执。[输入检查](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/assets_inputs.json) · [派生面板检查](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/assets_panel.json) · [冻结散列](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/frozen_inputs.json)

首次下载超时后用原修订续传，最终文件通过上游散列和 PopQA 样本 ID 对齐。A0 的部署预检发现 checkpoint 不含非持久化的路由统计缓冲区，改在 CPU 实例化原生骨干之后再严格装载权重。修订前后散列已记录。这一修订只涉及 A0 加载。[加载修订回执](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/a0_loader_amendment.json) · [代码目录](../../../../../../Projects/small-model-moe/code/1210_common_tail_attention_overlap)

## 原始读数与复算

各运行目录保留 `qualification.json`、逐题分差与注意力权重、联合梯度 Gram、各秩 \(\kappa\)、两种剂量的逐题损失和恢复证据。汇总从保存的逐题读数核对 \(A>0\) 比例与 NLL 配对均值，并由 Gram 复算留出一阶量和 \(\kappa\) 的条件重采样范围。部分 \(\kappa\) 的百分位范围受有限样本的平方均值估计影响，整体偏离点估计。它用于展示敏感性，跨模型和阶段用同秩点估计作描述性比较。[Qwen3-0.6B](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/qwen06) · [Qwen3-8B](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/qwen8) · [A0 37B](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/a0_37b) · [A0 19B](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/a0_19b) · [A0 0.5B](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/a0_05b)

首轮证据适用于所选的热度分层、关系、层和候选配对。架构训练后的同质量词元数仍待测。研究者的机制裁定待讨论。

[结果汇总](summary.md) · [逐层结果与区间](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/review/results.json) · [SVG 图](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/review/a_and_kappa.svg)
