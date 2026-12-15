# Round 1 长程推理与中层 Attention 谱桥接

## 2026-11-30 · 阶段 0 资产与接口门禁

所属 [长程推理 Anchor](../../problem_anchors/02_long_range_reasoning/anchor_cn.md)。本轮接续 [1130 讨论](../1128_feature_grouping/log.md#1130-中层-attention-拆分与长程组合学习)。用户授权资产审计、冻结前向、PCA/SVD 和离线探针。运行地点为本机。数据缺口暂停依赖阶段。

**跑前预测（AI 提案）。** 真前提在匹配距离、跨度和词形之后，仍能在部分中层 head 获得更多注意力。若谱拆分反映关系分工，剩余谱分量应对匹配后真实边的优势更大，并在独立题族复现。若长度、位置和词汇匹配后差异消失，或保留下来的只有 BOS、句首连接词和标点偏好，表面线索足以解释原差异。假设判据见 Anchor。

**执行。** 本机运行目录为 [`round1_stage0`](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_stage0)。对目录中选中资产运行 `tools/check_assets.py --strict`，用 [权重审计脚本](../../../../../Projects/small-model-moe/code/round1_long_range/audit_weights.py) 重算 SHA256 和读取 safetensors header。输入 ID、解析后的路径与文件散列见运行清单。两套数据的本地具名缓存均未找到，依赖样本的阶段暂停。使用本机 H100 MIG 对已审计的投影矩阵做无样本 SVD，并以 Frobenius 能量守恒核对切片。该运算只测权重谱的基线。[谱脚本](../../../../../Projects/small-model-moe/code/round1_long_range/projection_spectrum.py)

**重试。** 首次调用使用默认 CUDA 单精度 SVD，Qwen3-0.6B L9 的 \(W_Q\) 能量相对误差为 \(2.32\times10^{-4}\)，触发校验退出，未写出 CSV。重试使用 FP64 和 CUDA `gesvd`。

**结果。** 重算 47 个文件的散列，确认 24 层 Qwen-Scope 元数据，核验 A22、E16 和 A17 归档成员的散列。Qwen3.5-2B 中层选 L11/L15 的全注意力，L7/L19 作深浅对照。静态 SVD 通过 56 个矩阵的能量校验，最大相对误差 \(2.69\times10^{-15}\)，得到 168 行。两套数据缓存均未找到，Round 1 面板前向为 0，H1–H5 和真实依赖边均未测。可独立从首先取得合格缓存的面板恢复。[资产审计](asset_audit.md) · [阶段报告和判决](round1_long_range_report.md)

## 2026-12-01 · 恢复 Round 1 冻结面板

用户明确授权检索并下载本轮指定数据。沿用 [长程推理 Anchor](../../problem_anchors/02_long_range_reasoning/anchor_cn.md) 的冻结前向和离线分析范围。分别钉定官方数据仓库修订、分片散列、question 或 trace ID、模板族和字符偏移。运行仍在现有本机 H100 MIG。

**追加跑前判据（AI 提案）。** 把「局部低秩」「已见原语的路径新颖」「留出读出」与「注意力切片偏向」作为依次收紧的预测。关联读数先排查模板、词汇、距离和候选格式。H1 配平家族样本数，H2 只对已见原语判断组合，H3/H5 优先采用同文档同距离非边，近距离容差作为灵敏度。Attention 用结论出现前的因果查询，首先比较两个切片的真前提相对匹配非边优势，并记录完整原生与混合项。H4 待定义，逐步错误以可核验结论的候选判定记录。

**运行约定。** 面板、主对照、秩扫描、因果 query 和重放校验写入 [E01 Protocol](../../experiments/02_long_range_reasoning/E01_frozen_edge_spectrum/protocol.md)。ProofWriter 下载和面板通过 scoped strict 校验，面板含 150 道问题、511 个二元结论探针、1,202 条结构化金标边。[数据和面板清单](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_data/proofwriter/manifest.json)

**工程校准与正式回放。** 单题校准定位 A22 保存字典键、Qwen3.5 RMSNorm 字段与 NumPy 整数的 JSON 序列化问题。修正后以原生 SDPA O 投影输出验重算，逐层相对误差门限 3%。本机 CUDA 路径为 Torch 2.8.0+cu128、Transformers 5.3.0、tokenizers 0.22.2、safetensors 0.7.0，模型加载仅本地。两个 ProofWriter 正式回放分别写入 `round1_runs/proofwriter/qwen06` 与 `qwen35`。[冻结回放程序](../../../../../Projects/small-model-moe/code/round1_long_range/run_frozen_panel.py) · [回放日志目录](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_logs)

**第二面板恢复。** OpenThoughts 的统一字长上限给不出符合依赖要求的代码和物理面板。保留非相邻依赖与可审查重用证据，将字长上限按领域设为 6,200／9,500／12,500 字符，并覆盖 Markdown/LaTeX 和普通等式。面板落盘为 30 条、928 个步骤、140 条规则提取边。46 个算式结论可用原轨迹前缀定位，仅 6 个带本规则找到的直接入边。另有 8 个独立数学结论读出、10 个代码测试读出，分别记为独立提示。两个模型从数据 strict 通过后启动，写入 `round1_runs/openthoughts/{qwen06,qwen35}`。[面板清单](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_openthoughts/panel_manifest.json) · [规则边逐条审阅](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_openthoughts/edge_review.csv)

**完成与证据。** 四组冻结回放均正常退出。每模型完整读取两块面板，验证模型专用 token 偏移和候选 NLL 有限。17 个唯一模型层各在两个面板提取，共 34 个表征文件，Attention 2,520 份逐样本逐层数值核验达标。完成 10,644 行表征指标、58,240 行 Attention 效应表、逐步 NLL、失败位置、字典能量与 3 份图（PNG/PDF）。ProofWriter 205 个留出探针中，0.6B 和 2B 各错 55 与 43 处，29 处共同出错。原生模型的控制重放最大相对误差 0.5792%，原生 Q/K 固定分母的四项 logits 最大加和误差 2.10e−5。[执行核验 JSON](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_results/execution_checks.json) · [Summary](../../experiments/02_long_range_reasoning/E01_frozen_edge_spectrum/summary.md) · [Detailed](../../experiments/02_long_range_reasoning/E01_frozen_edge_spectrum/detailed.md)

**认识更新（AI 解读）。** ProofWriter 的 3-hop 新颖率在两模型上都比距离组内置换低约 29–31 pp，说明该面板中的多步连缀具有可复现的结构。局部状态簇与边簇仍有高复用。两模型在严格远端同距对照上的剩余谱优势均未跨过支持门槛，功能词方向反转。0.6B L13 的大部分 PC1 投影能量来自首 token。原文算式续接在自然面板上饱和，失败桥接留空。后续判别聚焦替换真前提相对匹配非边的行为差。[认识更新与判决](round1_long_range_report.md)

**小模型资产查找。** Qwen-Scope 官方最低覆盖 Qwen3-1.7B-Base。社区提供现用同名 0.6B-Base 的 L14/L21 与 0.8B-Base 的 L5/L11/L17，前者训练范围窄，后者 L11 是全注意力层。已检查模型卡和配置，作为后续选型依据。[小于 1B 的查找记录](asset_audit.md#2026-12-01-小于-1b-的逐层-sae-查找)

## 2026-12-01 · Round 2 远端前提因果定位

本机运行。不复跑 Round 1 已归档比较。用户授权两台 Base 的冻结前向、推理期补丁及自然面板离线检验。[Anchor](../../problem_anchors/02_long_range_reasoning/anchor_cn.md) · [E02 Protocol 与跑前预测](../../experiments/02_long_range_reasoning/E02_causal_circuit/protocol.md)

**实际执行。** 本机 H100 MIG 复用已审计的两个基座与固定数据分片。无训练、权重改写或新模型下载。ProofWriter 先获 25 个候选共同错位，经完整多词 foil 复核排除 2 个，两模型正式回放为 23 个共同错位、25 个正参照。两模型完成所有原生全注意力头扫描、联合与随机补丁、12 个头内谱和随机对照及精确距离角色复核。三角内核等价试验在真实模型上未通过分数一致性核验，正式回放仍用原生 Torch。OpenThoughts 首轮脚本散列类型修正后完成 90 条面板与 49 个双模型候选。记录代码、数据、运行偏差和回执见 Detailed。

**结果。** 少数核心头联合补丁转移全题翻转的比例接近 100%。0.6B 触发 2A，OV Top 30% 比同维随机多恢复 17.12 pp，2 倍放大将原错题平均 log-odds 提高 0.442 nat，救回 2/23，随机救回 3/23。2B 三分支未触发。自然面板仅一处 0.6B 原文约束错误，完整因果反事实未成立。规则图 H2 高局部复用，2-hop 超额新颖区间跨零，3-hop 留出路径两条。[E02 Summary](../../experiments/02_long_range_reasoning/E02_causal_circuit/summary.md) · [E02 Detailed](../../experiments/02_long_range_reasoning/E02_causal_circuit/detailed.md) · [运行目录](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round2_causal_circuit)

## 2026-12-01 · Round 3 无词面重合与跨层因果追踪

[Anchor](../../problem_anchors/02_long_range_reasoning/anchor_cn.md) · [E03 Protocol 与跑前判据](../../experiments/02_long_range_reasoning/E03_nonlexical_mlp_trace/protocol.md)。本机 H100 MIG，冻结模型，沿用 E02 归档。首先对实际筛选面板做词干、分词距离与逻辑真值核验。

**执行和恢复。** 本机复用冻结权重和已有两套数据。补齐只读前向所需的 Python 依赖。原 150 题提供的独立题源不足以匹配 30 对正负参照，遂从同一 OWA 发布测试集扩展，最终选出 60 个不同原题。自然数据先审查原题格式，清理示例答案、单变量同一整数内的数字编辑和过易收尾，再按 Yes／No 平衡选出 30 道。独立溯源脚本初次导入同名 R2 文件失败，修正模块路径后从原始分片复核全部 30 条。原生 2B 批次变化导致一处自然错题打平及接近门槛的分母变化，据此新增同批 FP32 最终读出和等批次无操作对照。

**结论。** 全模型逐头扫描和逐层混合器／MLP 双向补丁均完成。0.6B 旧头恢复 44.4%，进入中间区；2B 为 83.9%，在 7 个合格间接桥接错题上保留高响应。无重合面板下游救回均为 0/30。历史 2B L19 救回 8/23 对 2/23。自然面板在高精度同批比较中两模型均无达到 0.25 nat 的错题，跨语料复用未定。保留阴性和临界结果。[E03 Summary](../../experiments/02_long_range_reasoning/E03_nonlexical_mlp_trace/summary.md) · [主报告、案例与数据](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round3_nonlexical_mlp_trace/round3_report.md)

## 2026-12-01 · E04 首位置能量

[Anchor](../../problem_anchors/02_long_range_reasoning/anchor_cn.md) · [跑前判据](../../experiments/02_long_range_reasoning/E04_first_token/protocol.md)。用户授权冻结前向与首词交换。AI 预测 0.6B 多数普通词在第 0 位出现强投影，位置编号与前驱内容的解释用固定 ID 的编号平移／遮掉前驱拆分。两语料固定 PCA，2B 作模型对照。

**第一次定位与追加判据。** 平衡交换已指向 0.6B L2 MLP。在相同 15 个发现词上按绝对平均 PC1 写入贡献选择一个 MLP 内部通道，再在另 15 个词的互异前缀上把该通道首位归零、或将首位激活移植给次位。与八个固定种子的随机通道以及同写入范数的随机通道方向比较。此项为见到模块定位后的追加检验。

**结果。** Qwen3-0.6B L13 的首位／不同前驱次位 PC1 能量中位比为 18,148 倍（ProofWriter 基）或 27,228 倍（OpenThoughts 基），30/30 个普通词同向；Qwen3.5-2B L12 为 3.59／6.34 倍。重复同一 ID、整段 position_ids 平移和显式自注意遮罩拆清了 0.6B 的位置效应。追加在 15 个留出词上检查多通道与限定层的前驱遮罩；L0 屏蔽将次位从 2,491 推至 41,768,980，继续归零 L2 的 8 个选定通道则降到 1,926，等数随机通道不起这一作用。三组原始资产严格检查及新发现集张量资产检查通过，输入张量有 SHA256。新环境先恢复只读 Python 依赖；部分包源连接重试后安装验证通过。[E04 Summary](../../experiments/02_long_range_reasoning/E04_first_token/summary.md) · [主报告](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round4_first_token_mechanism/first_token_report.md)
