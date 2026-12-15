# E01 实际执行与证据索引

[问题 Anchor](../../../problem_anchors/02_long_range_reasoning/anchor_cn.md) · [Protocol](protocol.md) · [逐日执行日志](../../../explore/1130_long_range_reasoning/log.md) · [Round 1 阅读报告](../../../explore/1130_long_range_reasoning/round1_long_range_report.md)

## 输入与运行

两块数据各自冻结，使用不同 split 和题族。下载、源版本和 SHA256 在资产审计与数据清单中。ProofWriter 的原标注经规则实例和图深度校验，抽样单位是原问题。OpenThoughts 从 metadata 的分片 00/11 按上限、显式复用规则和题族筛选。物理代表本面板科学组。图、步骤和原文具有逐条字符偏移，模型前向记录各自 tokenizer 的 token IDs 与偏移。[资产审计](../../../explore/1130_long_range_reasoning/asset_audit.md)

本机 NVIDIA H100 3g.40gb MIG，Torch 2.8.0+cu128、Transformers 5.3.0、tokenizers 0.22.2、safetensors 0.7.0。运行入口与日志按面板和模型一一映射。原生输出和候选打分均经过冻结词表头。Qwen3.5 的 GatedDeltaNet 在本机用 Torch 回退实现。[回放记录目录](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_logs) · [激活与逐样本回放产物](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_runs)

同一文件包含原生层、候选分数和 Attention 匹配跨度。Attention 分支概率以自己的 RMSNorm 和 softmax 计算。另存原生 RMS 分母下的四项加和误差和混合项 RMS。原生回放用 SDPA 的实际输出校验。匹配精确同距、近距、同 query 与不同距离箱均保留，主图使用精确同距远端。

## 复算入口

在 Research_System 根目录，通过版本固定的 Python 环境调用下面命令。把 RUN_OUTPUT、PANEL、MODEL_KEY 换成相应的输出路径、固定面板和 qwen06 或 qwen35。

~~~sh
ROUND1_CODE=Projects/small-model-moe/code/round1_long_range
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python "$ROUND1_CODE/run_frozen_panel.py" --panel "$PANEL" --model "$MODEL_KEY" --out "$RUN_OUTPUT"
python "$ROUND1_CODE/representation_analysis.py" --panel "$PANEL" --features "$RUN_OUTPUT" \
  --dataset "$PANEL_NAME" --model "$DISPLAY_MODEL_NAME" --domain-layers "$PRIMARY_REP_LAYER" \
  --threads 2 --output "$REP_OUTPUT"
python "$ROUND1_CODE/decoder_energy.py" --run "$RUN_OUTPUT" --panel "$PANEL" --output "$DECODER_CSV"
python "$ROUND1_CODE/attention_behavior_analysis.py" --input "$RUN_1" "$RUN_2" "$RUN_3" "$RUN_4" --out "$ATTENTION_OUTPUT"
~~~

ProofWriter 为 round1_data/proofwriter/panel.jsonl，OpenThoughts 为 round1_openthoughts/panel.jsonl。原生表征覆盖 0.6B 十层和 2B 七层。结果阅读的中间层为 0.6B L13 和 2B L12，分别保留均值与末 token，并报告 Attention 的全注意力层。各 .npz 都以面板顺序排列。Qwen-Scope 的投影坐标、激活 feature ID 与值、解码合成范数和偏置前的交叉项可逐层复算。A22 用全 14 层残差联合编码，独立保存被读出的 L9/L11/L13/L15/L17 贡献权重所形成的重构状态，末层 E16 使用 MLP 输入。

## 统计与资格

使用任务族而非 token/head 作 bootstrap 采样单位。表征读数用 1,000 次，Attention 与候选行为 4,000 次，字典能量为 2,000 次。每层、控制条件、操作、聚合口径与覆盖分母都能在 CSV 检查。只在发现集学习 PCA、聚类与线性分类器。随机子空间与主成分秩 1/4/16/64 对齐。去 PC1 与去 Top1 共用同一个实际投影。0.6B Top16 的自然域中结论和操作是基于规则的标签，需要结合作品原文阅读。人类科学裁定待后续记录。

[表征指标、匹配与簇案例目录](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_representations) · [行为、Attention 与 SAE 能量目录](/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round1_results)
