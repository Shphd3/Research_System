# 共享 Attention 的公共分差与长尾更新重叠

[Anchor](../../problem_anchors/08_common_tail_attention_overlap/anchor_cn.md) · [E01 Protocol](../../experiments/08_common_tail_attention_overlap/E01_uncentered_v1_measurement/protocol.md)

## 2026-12-10 · E01 跑前预测与授权

研究者确认使用未中心化 SVD，并要求编写 Protocol 后开始执行。助理按 v1 保留逐公共目标的梯度行，在计算长尾投影能量前先求关系簇内平均梯度。选用 PopQA 热度与有修订 ID 的 Wikipedia 原句建立配对。热度代理、冻结模型层位、对照和判据已写入 Protocol。使用本机现有 H100 MIG。

预测是在位置交换后，部分低热度事实仍出现正公共分差。若公共分数构成读取障碍，删除后应提高证据权重并降低答案损失，且变化优于同秩随机对照。若保留公共预测构成更新约束，投影应减少公共预测损伤，同时减弱同学习率的长尾下降。等范数原始方向用于检验变化来自步长还是方向。实际方向和强度待测。

### 0.6B 本地工程校验

2026-12-10 23:34 CST 开始读取官方 Qwen3-0.6B-Base 和对应 tokenizer。使用 `qualify.py`、`config.json`、本地 Torch 2.3 和 Transformers 4.53.3。实际 GPU 为 H100 MIG 3g.40gb。L19 两条合成校验输入通过。原生透传与零权重位移的 NLL 差为 0，显式注意力回放最大差为 3.81×10⁻⁶ nat。Q/K/V 梯度重构相对误差分别为 5.18×10⁻⁸、6.56×10⁻⁸、6.44×10⁻⁸。峰值分配约 2.36 GiB。[资产检查](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/assets_smoke.json) · [校验回执](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/qwen06_qualification/qualification.json)

公开语料首次下载在 50 秒超时，保留两个部分文件并对原固定版本续传。PopQA 的 TSV 已下载，Wikipedia 压缩快照续传中。以原始文件 SHA-256 和 ID 顺序通过校验作为进入数据构造的条件。


### 真实配对与 0.6B 结果

两份公开输入完整下载。Wikipedia 压缩快照 SHA-256 与上游一致。按 PopQA 的 14,267 行 ID 顺序连接后，资格筛选得到 4,708 个唯一页面，冻结面板保留 540 页、1,080 个提示，对应作者、导演、体裁、编剧四种关系。页面在公共拟合、公共留出、长尾更新与长尾留出之间互不重叠。记录了上游修订号、配对和正文匹配。已按注册 ID 核对原始来源、模型及派生面板。首次 0.6B 运行以面板内容散列校验绑定派生输入，派生面板的目录注册追加在首轮运行开始后。[输入检查](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/assets_inputs.json) · [面板检查](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/assets_panel.json) · [面板清单](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/panel/manifest.json) · [冻结散列](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/frozen_inputs.json)

23:39 CST 启动 0.6B 真实面板。L19 使用 128 个公共拟合目标、128 个公共留出目标，长尾更新和留出分别为 160 个目标。秩 8 的 \(A\) 中位数为 −0.398，37.9% 的查询头读数为正。移除公共分数后，证据注意力质量下降 4.54 个百分点，长尾首词元 NLL 增加 0.676 nat。秩 8 的留出 \(\kappa=0.692\)。主剂量下原始更新使公共／长尾留出 NLL 分别下降 0.0352／0.1080 nat。投影更新时分别下降 0.0043／0.0251 nat。等范数比较也显示原始方向对公共与长尾有益。这个检查点上的平均结果与跑前预测相反。[实际运行回执](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/qwen06/receipt.json) · [读取干预](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/qwen06/L19/a.json) · [梯度重叠](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/qwen06/L19/kappa.json) · [单步验证](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/qwen06/L19/one_step.json)

### 8B 启动与 A0 加载修订

23:40 CST 启动 8B，同一物理 GPU 顺序使用。固定 Block24、Block28。已加载五个权重分片。Block24 真实面板的梯度重构相对误差约 0.17%，原生透传误差和零位移误差为 0。[8B 执行日志](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/models/qwen8.log)

A0 的部署预检发现，原始按 meta 设备构造的加载法会给 40 个未写入 checkpoint 的路由运行缓冲留下 meta 张量。改为原生构造器在 CPU 初始化后，再严格加载原检查点。变更只作用于 A0 加载分支。面板、模型权重、测量与对照保持同一方案。发现时尚未观察 A0 结果。[原运行模块](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/code_before_a0_loader_fix/runtime.py) · [修订模块](../../../../../Projects/small-model-moe/code/1210_common_tail_attention_overlap/runtime.py)


### 全部测量完成与复核

23:49 CST，Qwen3-0.6B L19、Qwen3-8B L24/L28、A0 0.5B/19B/37B 的 L7 共六个层位完成。A0 19B 和 0.5B 从已归档的只读挂载权重加载。各层通过原生注意力与梯度核对，也通过真实单步后恢复原生输出的校验。三组同一轨迹的 A0 留出 \(\kappa\) 依训练词元顺序为 0.671、0.612、0.660。8B L24、L28 去公共分数导致的答案 NLL 改变量分别为 +0.165、−0.081 nat，证据权重在两层都下降。主剂量在六个层位上均出现原始长尾更新同时改善公共和长尾留出均值。结果支持在目前数据上将读取效果和更新方向的作用按层位判断。科学裁定待研究者。[汇总](../../experiments/08_common_tail_attention_overlap/E01_uncentered_v1_measurement/summary.md) · [完整证据](../../experiments/08_common_tail_attention_overlap/E01_uncentered_v1_measurement/detailed.md) · [所有读数](/data/250010109/MoE_Router/experiments/1210_common_tail_attention_overlap/review/results.json)
