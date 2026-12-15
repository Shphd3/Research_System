# E02 · 实际执行、对照与产物

[问题 Anchor](../../../problem_anchors/02_long_range_reasoning/anchor_cn.md) · [Protocol](protocol.md) · [运行日志](../../../explore/1130_long_range_reasoning/log.md#2026-12-01--round-2-远端前提因果定位) · [Summary](summary.md)

## 运行身份

- 本机 H100 MIG 3g.40gb，Qwen3-0.6B-Base official 与 Qwen3.5-2B-Base。无训练和权重写入。0.8B 缓存未找到，本轮未下载。
- Strict 输入为 model_qwen3_0p6b_base_official_a5、tokenizer_qwen3_0p6b_base_official_a5、model_qwen35_2b_base、sae_qwenscope_qwen35_2b_base_top50、round1_proofwriter_owa_test_9be2d7b 以及两个 dataset_openthoughts114k_metadata_bd093c39 分片。SAE 通过访问检查，未进入未触发的 2B 头增益分支。
- 实际回放使用 Transformers 5.3.0、Torch 2.8.0+cu128、BF16 SDPA。全注意力以外采用原生 Torch GatedDeltaNet 路径。三角求解的加速试验在真实模型上改变候选 log-odds 至多 0.125 nat、头补丁 log-odds 至多 0.250 nat，试验独立保存，正式回放沿用原生路径。
- 首版反事实对象解析把两个 multiword foil 的 bald eagle 误成 eagle。复审验证完整短语后，从正式面板剔除这两条并重算题族外交叉选头和谱回放。首版逐头谱试跑单列为诊断。正式表按 proofwriter_verified.jsonl 过滤。
- OpenThoughts 挖掘首脚本的散列参数是字符串而接口要求字节。修正后完成两分片 SHA256 复核、90 条面板、49 个候选双模型回放及 90 条的两套 H2 原生残差。

[模型访问回执](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round2_causal_circuit/model_access.json) · [ProofWriter 回执](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round2_causal_circuit/proofwriter_access.json) · [OpenThoughts 回执](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round2_causal_circuit/openthoughts_access.json)

## 复算顺序

代码位于 Projects/small-model-moe/code/round2_causal_circuit。环境 PYTHONPATH 包含 /tmp/round1-transformers 和 /data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages。HF_HUB_OFFLINE=1。所有脚本默认使用 run 目录中的冻结输入。

1. proof_cases.py 枚举反事实，再用 --reaudit 保存正式可用历史回放交集。frozen.py 的 --mode base 与 --mode scan 收集行为及双向逐头结果。0.6B 和 2B 逐头扫描的 batch 分别为 16 和 6。
2. measure.py 以正式资格集汇总并按题族留出选择核心头。spectra.py --joint 在相同 48 个位置上做冻结头组谱补丁。joint.py 收集独立的原生整头联合补丁。roles.py 重算位置 0 之外同距角色谱，汇总后 gate2.py 应用分支规定。
3. 0.6B 用 rescue.py qwen06 --branch 2A。2B 的角色分离条件未满足，未执行分支动作。rescue.py analyze 按失败标签和尺度输出配对区间。
4. natural.py、verbal.py、natural_audit.py 分别生成自然面板、约束候选和可验算分支，frozen.py 完成候选回放。natural_h2.py 在 0.6B L13、2B L11 分别采样、后处理并对保距保频置换作比较。
5. casebook.py 与 figures.py 读冻结文件，生成案例和三个 PNG/PDF 单图。

[代码目录](/data/250010109/Research_System/Projects/small-model-moe/code/round2_causal_circuit) · [归档报告及指标](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round2_causal_circuit/round2_causal_report.md)

## 精度和解释约定

原生 Q、K 归一化和 rotary 保留，2B 的写回按实际 sigmoid 门控。单头原生注意力 replay 与 O 投影前向量最大相对误差为 0.267% 和 0.386%。谱切片用 QR 与小矩阵 SVD 保存有效奇异子空间。QK 随机向量等 score 变化能量，OV 等每头 residual 写入能量。两台模型跨题族做精确 query-to-key 距离角色匹配，另保留同题无关改动的实际距离偏差。2B 只扫描原生全注意力层，其他层本轮无 head 扫描热力图值。原生固定词表模型的候选对内金标概率和目标 token 词表概率分别保存。

自然候选包含匹配的替代词提案，真错结论只采用有数学或任务定义核验的误选。49 处仅检出一处，距明确的区间复述超 50 token。未找到保持前缀和金标都一致的三条件对，缺 OpenThoughts 因果与跨数据复用结论。H2 是规则图的发现／留出比较。路径覆盖、聚类遮罩、边标签数和置换以外的信息一并归档。
