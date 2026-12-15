# 5B 检查点 K Common 加回审计

[研究 Anchor](../../problem_anchors/04_independent_qk/anchor_cn.md) · [执行日志](log.md)

冻结第 19076 步、有效训练词元 50 亿检查点。对 L2–L5 的细节路从原生残差前向缓存实际 Q、V、K Residual、共享路输出和 K Residual 的逐词元逐 KV 头 RMS 分母，保留融合系数。对各层用该分母线性映射 K Common 再应用原生 RoPE。候选 Key 为原生残差、残差加回 Common、完整 K 减等能量随机方向。三个预定随机种子用逐头固定正交旋转匹配删除项的逐 Key 向量能量，保留该组件在同一头内跨词位的几何，随后做原生位置旋转。在逐层源定位中使用同一 clean Q/V。输出端并行干预四层，冻结各层共享路读出及细节 Q/V，允许残差流、前馈与后续原生层传递结果。联合干预估计这个固定读出条件下的直接效应。

检索复用原有固定人名 16 对自然语言角色交换题。两候选名字及词位不动，角色词互换；读最后一个查询位置。按原顺序配对角色词和名字，由两者之间的闭区间定义最短证据 span。主读数为正确前提和干扰 span 占比、两者之差、对应名字位置注意力和最后答案二选一 NLL。完全保留未答对题。按成对 prompt 重采样，层与种子敏感性并列。

留出词元按训练使用的 1024×2048 EVAL，最低非零 SAE 频率十分位 567,585 次正激活。按 1024 序列配对 bootstrap 2000 次。正式 residual 重放必须复核分母与归档 NLL，并检查 Q/V 固定复算和随机能量匹配。输入 ID 为 dataset_teacher_routing_dev_eval_20261109、representation_teacher_routing_sparse_codes_20261109、analysis_teacher_routing_frozen_clusters_20261109、tokenizer_qwen3_0p6b_base 和 analysis_qwen35_l14_qwenscope_clusters_20261204。当前 5B 检查点用同目录完成回执和全文件 SHA256 钉住。仅用本地 H100 MIG 冻结前向，主训练不介入。

角色面板原生双向答对率低后，追加两个探索性前向对照。64 条双候选短查表题在提示中展示表项和作答格式，角色交换保留名字与位置。真实语料补充 96 个 literal repeat，每篇至多一个，查询前缀最后四个词元在此前出现过两次，后继词元不同，且两处来源位置差不超过 32 token。当前真实后继词元对应正例，另一个为干扰项。同一干预、同样的成对重采样，literal repeat 的标签衡量前文词项回取，角色与逻辑泛化判据保留在原面板。
