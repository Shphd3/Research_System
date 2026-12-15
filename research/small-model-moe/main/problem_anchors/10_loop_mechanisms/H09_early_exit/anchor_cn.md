# 连续两轮状态变化小能否作为逐词早停信号

[总 Anchor](../anchor_cn.md) · [Protocol](../../../experiments/10_loop_mechanisms/E09_early_exit/protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md#h09)

## 1. 研究问题

连续两轮状态变化小能否作为逐词早停信号？本题服务于一个决策。在引入新的 Loop 记忆或专家分工前，确定哪个信息或训练路径对预测有用。

## 2. 来源

尚老师在《Loop架构设计》第一段 16:46–25:39、第二段 00:07 提出逐词可变深度，并问稳定时是否仍可能错误。

[V3 原报告](/data/250010109/Research_System/Projects/small_model/users/HengjieCao/docs/12-10-Looped_Transformer_V3架构突破与全系列实证总结报告.pdf) · [12 月 8 日会议转写目录](/root/.codex/attachments/e374f0da-cfb2-4dfa-b1fd-c33f55b35c2d)

## 3. 假设与竞争解释

状态相近有时只意味着相邻轮更新小。校准后的置信度或分布变化可能在等覆盖率下更可靠。

## 4. 决定性比较

K1 和 R4 每轮残差使用同一末端头。独立 DCLM 开发与测试文档。以余弦、相对更新、分布变化和置信度校准 25% 与 50% 退出，比较随机、同一轮全退及全深度。计入稳定但仍错、被后轮救回和尾桶。

## 5. 样本与测量

冻结比较保持输入文档和目标词位。合成统计按初始化与数据种子配对。样本、分母和指标见 Protocol 与运行回执。

## 6. 裁定条件

等覆盖率报告相对最终的正确率和 CE 及配对区间。阈值看不到测试真值。

## 7. 适用范围

同构 K1 与独立 R4 各自判断。原作者 V3 权重待取得后可重放。实际数据效率与推理耗时需要相应端点。

## 8. 当前决定

2026-12-12 · AI 复核。相邻状态变化小的词仍可能被下一轮纠正。评价早停应在相同退出覆盖率下统计错过的纠正和损失变化，单看状态相似度无法定阈值。

[实验 Summary](../../../experiments/10_loop_mechanisms/E09_early_exit/summary.md) · [综合报告](../anchor_cn_final_report.md)
