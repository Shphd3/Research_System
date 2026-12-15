# 32 位置自然语言合成检索

[Anchor](../../problem_anchors/08_common_tail_attention_overlap/anchor_cn.md) · [E04 Protocol](../../experiments/08_common_tail_attention_overlap/E04_natural_retrieval/protocol.md)

## 2026-12-11｜执行前

研究者授权执行附件中的 32 位置任务。显式区分公共分数、重叠干预和分离训练。预计公共姓氏同时可能干扰职业检索和帮助联合筛选。竞争解释是公共层拟合方向含职业信息，去分数会同时影响两种题型。训练上预计局部平均可能带来显著收益。S 对 M-G 是同分母的隔离证据，M-Rand 对照参数容量。

先做数据及前向校准，再过公共开发集门槛。使用本地一张 H100 MIG，Qwen3-0.6B-Base 仅编码缓存。将 E02 双位置当作独立复现和公式端点，E01 未中心化 SVD 与反事实路径供诊断复用。分支训练结果以相同质量门槛比较。

## 2026-12-11｜输入谱系与基础复算

核对 12-09 报告的 32 位置合成规则。恒杰仓库 b4afee2 现有的 Softmax 脚本是 Loop KV 诊断，与报告的 32 候选生成器不同。自然语言任务依据已明确的样本规则实现。用 E02 原 reference.py 重算历史各条件，10,415、5,221、14,915 和 577 步均复现。V3 精度的分差也给出 14,915 步。严格资产校验确认 Qwen3-0.6B Base 文件可读，载入仍以运行回执为准。[来源清单与复算](/data/250010109/MoE_Router/experiments/1211_natural_retrieval/source_manifest.json)

## 2026-12-11｜公共门槛决定与配对诊断

Qwen3-0.6B Base 缓存完成。模型文件散列对应官方 Base 快照。第一次加载遇到已知 Protobuf 描述符冲突，用 Python Protobuf 路径恢复，训练未受影响。以实际缓存做逐类型风险校准，32 位置公式及两位置特例和独立随机码实测对齐。

自然语言公共预训练 2,500 步用完预算，开发风险 0.645738、Top-1 28.71%，未建立共同公共起点。独立配对的 4,096 条公共样本用训练查询和训练记录模板时达到 81.15% Top-1，只换记录模板降至 30.93%，只换查询为 74.05%，两者都换为 26.61%。未达标自然语言模型仅进入开发诊断。正交表征 8 步通过公共门槛，风险 0.001679、Top-1 100%，开始正式增量对照。[数据清单](/data/250010109/MoE_Router/experiments/1211_natural_retrieval/data/data_manifest.json) · [配对诊断](/data/250010109/MoE_Router/experiments/1211_natural_retrieval/public_template_cross.json)

频率对照登记。5% 主比较后的补充沿用正交共同点，采用同一配对训练种子 20261209 和 SGD 0.03，在 2%、20% 长尾频率分别运行 S、M-G、M-L，批量 256，每个条件最多 2,048 步。另保留主比较中选定的 M-L 0.24 作为固定速率诊断。读取开发集，使用原质量门槛。该设计检验局部平均相对全局分母能否减轻频率变化造成的步数差。数据比例扩展维持单次诊断，完整主训练的确认仍用 5%。

## 2026-12-11｜E04 完成约定阶段

自然语言组保留失败轨迹、配对模板检查及未达标开发点的 A、κ、投影、恢复和噪声诊断。正交阶段完成三种子、两优化器、四路由及固定与短程调优矩阵。48 个条件标签中 9 个调优结果复用固定步长轨迹。固定 SGD 仅 M-L 三个种子确认达标，分别用 311,296、344,064、311,296 全局样本。固定 AdamW 的 S、M-G、M-L 样本计数逐种子相同。调优 AdamW 的 M-L 对 S 配对效率为 1、1、1.25。M-Rand 无联合确认种子。补充正交 2% 与 20% 的单种子开发试验完成。重放验证了正交对照第 64 步公共分差的变化。

[报告及单图](../../experiments/08_common_tail_attention_overlap/E04_natural_retrieval/summary.md) · [证据账](../../experiments/08_common_tail_attention_overlap/E04_natural_retrieval/detailed.md) · [汇总](/data/250010109/MoE_Router/experiments/1211_natural_retrieval/train/aggregate_training.json)
