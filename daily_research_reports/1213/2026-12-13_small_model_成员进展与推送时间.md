# small_model 成员进展与推送时间

2026 年 12 月 12 日至 13 日，北京时间，核对至 [`ee4cca0`](https://github.com/memxlife/small_model/commit/ee4cca0979781e3bff0787df065df79d02732d08)。本地 `main` 已与远端同步。[下载时间表 CSV](2026-12-13_small_model_成员进展与推送时间.csv) · [本次全部变更](https://github.com/memxlife/small_model/compare/7cb2e83...ee4cca0)

**GitHub 记录的仓库最近一次推送为 2026-12-13 17:37:44。** 两天内主分支新增 8 条提交，涉及 6 个文件，全部位于尚老师的 `users/LiShang/looped_layer` 目录。六层架构对照已经收尾，接下来的实验研究哪些词需要继续计算，以及能否从内部状态判断预测是否可靠。

## 推送与提交时间

| 日期 | 可核实的仓库推送时间 | 当日主分支提交 | 涉及目录 |
|---|---|---:|---|
| 12 月 13 日 | 17:37:44，仓库最近一次 | 8 | LiShang |
| 12 月 12 日 | 未取得当日事件记录 | 0 | 无新增提交 |

[仓库元数据](https://api.github.com/repos/memxlife/small_model)中的 `pushed_at` 只记录最近一次推送。本次未取得[逐次推送事件](https://github.com/memxlife/small_model/activity)，无法据此计算推送次数或确认实际推送账号。下表按 12 月 13 日的 Git 提交时间倒序排列，GitHub 的签名验证时间另列。8 条提交的 Git 作者均为 Claude。成员按改动目录归属。

| Git 提交 | GitHub 验签 | 变更 | 研究与工程进展 |
|---|---|---|---|
| 17:37:42 | 17:37:45 | [`ee4cca0`](https://github.com/memxlife/small_model/commit/ee4cca0979781e3bff0787df065df79d02732d08) | 更新实验看板，按缺口长度显示补词损失、正确率和状态距离的区分能力 |
| 17:13:16 | 17:13:19 | [`2859431`](https://github.com/memxlife/small_model/commit/28594312a61fa132d48cd58d5dd7d3e1de380a63) | 增加 diffuse 双向补词实验，比较不同遮挡长度下的逐层表征 |
| 11:33:15 | 11:33:18 | [`b074969`](https://github.com/memxlife/small_model/commit/b074969adad9af48283904f9ba946e320d7ee0f8) | 增加 empty_place，在同一词位比较预测状态与看到真实词后的状态 |
| 10:40:32 | 10:40:35 | [`8f6a058`](https://github.com/memxlife/small_model/commit/8f6a058341918a5a1dd537c6b889d43d5ec98d2d) | 固定留出段落，逐词记录各层答案、损失、计算深度和状态误差 |
| 10:31:20 | 10:31:23 | [`59cc2cd`](https://github.com/memxlife/small_model/commit/59cc2cdbd7d15788fbc72f67cfeb9dc9ccc2d8ae) | 增加 stop_before，检验预测正确的词能否再少经过一层 |
| 10:24:01 | 10:24:04 | [`954f441`](https://github.com/memxlife/small_model/commit/954f4414d707f47d5a42db88f6cb466072b6c3bd) | 修复混合精度下计算停层决策可能导致解码器丢失梯度的问题 |
| 10:14:31 | 10:14:34 | [`f331a20`](https://github.com/memxlife/small_model/commit/f331a20a90b02342558f24ada68f4b270cbaa432) | 发布八组六层模型的收尾报告，更新动态停层实验说明和看板 |
| 10:05:45 | 10:05:48 | [`ea37331`](https://github.com/memxlife/small_model/commit/ea37331ad0028ad14a3cfb449e63a5c6a152c3c1) | 增加 stop_known 和不停层对照，研究已预测正确的词是否还需进入深层 |

## 六个成员目录

| 目录 | 两日提交数 | 目录最近提交时间（北京） | 最近一项工作 |
|---|---:|---|---|
| [LiShang](../../Projects/small_model/users/LiShang/) | 8 | 12-13 17:37:42 | 六层实验总结、按词停层、同位置预测、双向补词 |
| [ruijunHuang](../../Projects/small_model/users/ruijunHuang/) | 0 | 12-11 12:26:33 | Common/Tail 分离和表征重叠推导 |
| [HengjieCao](../../Projects/small_model/users/HengjieCao/) | 0 | 12-10 20:38:02 | Looped Transformer V3 报告及实验 |
| [YiDing](../../Projects/small_model/users/YiDing/) | 0 | 12-10 16:40:21 | 21 篇推导、认识总结和文档索引 |
| [XingyuDeng](../../Projects/small_model/users/XingyuDeng/) | 0 | 12-10 14:10:49 | 共享与分离注意力的长尾学习效率 |
| [zdhuang](../../Projects/small_model/users/zdhuang/) | 0 | 12-02 02:11:51 | PPU 环境与指标工具 |

零提交只说明两天内没有新改动进入该目录。此次核对不覆盖个人未推送工作。

## 哪些判断有了新证据

**六层 U-Net 的对照结果。** [收尾报告](../../Projects/small_model/users/LiShang/looped_layer/RESULTS_six_levels_final.md#L11)在第 22,000 步比较同一批量、同一数据和学习率的模型，层宽 1,024，每步 262,144 个输入词元。下表是留出集损失，越低越好。各组训练用时不同。

| 模型 | 第 1 个词元 | 第 6 个词元 | 第 10 个词元 |
|---|---:|---:|---:|
| 标准 Transformer，只训练下一词 | 3.566 | 未报告 | 未报告 |
| 标准 Transformer，训练多步 | 3.809 | 6.389 | 6.586 |
| U-Net，固定融合 | 3.819 | 6.385 | 6.575 |
| U-Net，逐词元融合 | 3.831 | 6.384 | 6.573 |
| U-Net，逐词元融合并监督浅层 | 3.904 | 6.377 | 6.564 |
| U-Net，逐词元融合并共享窗口起点 | 3.828 | 6.419 | 6.600 |
| U-Net，无融合 | 3.881 | 6.433 | 6.618 |

在多步训练中，固定融合版的下一词损失落后标准模型 0.010。对逐词元融合版增加浅层监督后，下一词损失上升 0.073，第 10 个词元损失下降 0.009。报告未提供多种子波动。深层额外循环组在第 5,000 步加入第 6 个预测位置时显存不足，因而缺少第 22,000 步对照。仅单步标准模型完成 40,000 步，其余仍运行的组于 13 日约 10:15 结束。

**哪些词可以少算几层？** [停层代码](../../Projects/small_model/users/LiShang/looped_layer/experiment1.py#L1023)让第 ℓ 层在位置 t 预测下一个词。若与真实词相同，`stop_known` 让位置 t+1 在第 ℓ 层后停止，`stop_before` 还尝试跳过第 ℓ 层本身，第一层始终保留。`stop_never` 提供相同监督下的全深度对照。判定要用真实词，代码仍在整批张量上做掩码运算，实际速度收益要看同等预测质量下的吞吐量。

**状态距离能否预示猜错？** [同位置预测](../../Projects/small_model/users/LiShang/looped_layer/experiment1.py#L979)在目标位置先放入空白向量，只凭前文猜词，再把真实词放回同一位置，逐层比较两种状态。[双向补词](../../Projects/small_model/users/LiShang/looped_layer/experiment1.py#L926)允许读取左右文，每 64 个词元遮掉连续一段。评估分别测试 1、2、4、8、16、32 个词元的缺口，计算被遮位置的损失、正确率，以及猜错时状态距离更大的概率。双向补词与单向下一词预测的可见信息和损失分母不同，应分开比较。

[实验看板说明](../../Projects/small_model/users/LiShang/looped_layer/monitor_stop.html#L40)记载 `stop_before` 在 5,750 步停止，机器改用于 13 日 17:19 启动的双向补词实验。此次未连通实时 PPU 看板，仓库没有同步新实验的成套测量值。暂时无法判断停层能否实际提速、状态距离能否可靠区分正误，或这些做法能否提高长尾学习效率。
