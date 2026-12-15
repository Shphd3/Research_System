# 同一段事实里，哪个读取操作能改变答案？

[问题 07](../../problem_anchors/07_frozen_context_kv/anchor_cn.md) · [前次观察](../1212_representation_geometry/log.md#owner-item) · [本次 Protocol](../../experiments/07_frozen_context_kv/E02_qkv_interchange/protocol.md)

## 2026-12-13 · 设计与执行范围

研究者要求先在本地运行成对表征替换，监督出结果，再讨论压缩。沿用冻结的 Qwen3-0.6B-Base，授权包含实现、小批核对和完整推断。无训练、无实际缩短缓存。前次观察用过这类材料，因此新抽故事用于同模板重复，不能称完全未知的任务。

**AI 跑前预测。** 上次只比两处时 L19 第 4 号头换人接近全对，同一人换物品对原词敏感。这次先改两处权重的比例、换答前 Q，再把物品名交换的 K 与换柜色的 V 分开移植。若比例能传递答案，目标干预比无关和同幅对照更有效。若只在原词题出现，应收窄为词面辅助读取。若规则本身未通过对照，只报告诊断。若换物品时 K 强、换柜色时 V 强，支持局部分工。反之保留混合编码解释。主比较、预定对照和不足分支见 E02。
## 运行记录

- 15:04（北京时间）核验本地资产，执行前将 E02 v1 复制至 [快照](/data/250010109/MoE_Router/experiments/1213_qkv_interchange/snapshots/protocol.md)，SHA-256 为 `c5bce1022a27692e5cdc5ac7ae59fe40049be886addf1fddc0cf70477eff7447`。四个独立工程故事、固定例和正式 128 个故事通过词位、词面差异与旧权重散列检查，见 [输入清单](/data/250010109/MoE_Router/experiments/1213_qkv_interchange/inputs/manifest.json)。
- 15:06 首次工程样本在首个重放层发生越界。原生 RoPE 的等长位置表只有一行，按样本索引造成失败。保留 [错误日志](/data/250010109/MoE_Router/experiments/1213_qkv_interchange/smoke01.log) 和 [失败代码](/data/250010109/MoE_Router/experiments/1213_qkv_interchange/snapshots/run_attempt01.py)。修正单行广播后从头重跑。工程样本和固定例的整段前向核验均通过，最大分差误差分别为 0.0000725 和 0.0000573。未改假设、输入和判据。
- 15:07–15:08 正式 64 批写完，[前向回执](/data/250010109/MoE_Router/experiments/1213_qkv_interchange/full/receipt.json) 与 [第一次汇总](/data/250010109/MoE_Router/experiments/1213_qkv_interchange/results/summary.json)。事前主头通过三项比较。逐头扫描看到 L19 第 5 号头效应更大，L22 第 7 号头反向。原模型在规则反转的成对题上未过门槛。

### 看结果后追加的实现复核

AI 复核提案。L22 方向与 L19 相反，先排除标注方向或增量重放出错。对原词全部 512 问，从原文解析两件物品颜色，独立构造供体，逐题整段前向，检查 L19、L22 全 Q、全头比例和第 4、5、7、9 号头比例的输出。要求同一题分差与记录相差不超过 0.005，核对正负号、开放词表和逐位置排名。若不符，暂停相关解释并查错。若吻合，只能排除这一实现问题。样本相同，无法把扫描发现升级为独立确认。同时复核规则题原有颜色 K/V 是否逐项一致。
### 结果与判断更新

- 15:11 在相同 512 个问题上整段运行完成。[实现复核](/data/250010109/MoE_Router/experiments/1213_qkv_interchange/audit/receipt.json) 最大分差误差 0.000081，7,168 个输出的全词表首选全部一致。规则前 36 个词元的 K、V 逐项相同。按独立重算，L19 全 Q 替换的最小 D 为 +0.016，L22 最大 D 为 −0.102。排除了以往缓存重放和标签对齐失误造成的反向。
- **AI 对照预测。** [E02 主检验与判读](../../experiments/07_frozen_context_kv/E02_qkv_interchange/detailed.md) 支持第 4 号头在原词题上的定向作用。相邻头接收同一差向量也有效，主头的特异增量小于它相对无关位置的效应。换用途的效果仍在，完全依靠重复物品名的解释变弱。规则题行为门槛未通过，不能断言模型理解并应用任意关系。K、V 的交叉方向符合预期，但人名交换削弱了单靠两处 K 就能分组的解释。第 5 号头和 L22 为扫描后的线索。
- **影响范围。** [问题 07](../../problem_anchors/07_frozen_context_kv/anchor_cn.md) 已更新。对长程关系研究，只确定短模板的这一步读取能影响输出。对循环计算、共享历史和长尾学习，仍没有跨轮复用或学习效率证据。计划中的下一步是用控制位置的 V 差异回填分辨按人分组的价值，待研究者裁定。没有在运行的模型任务。

[两次实验合读](../../experiments/07_frozen_context_kv/README.md) · [E01 跑前和事后记录](../1212_representation_geometry/log.md) · [主结果](../../experiments/07_frozen_context_kv/E02_qkv_interchange/summary.md) · [数据目录](/data/250010109/MoE_Router/experiments/1213_qkv_interchange/)
