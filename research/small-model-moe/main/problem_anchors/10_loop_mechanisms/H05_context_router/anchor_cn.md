# 什么时候应把上轮检索结果单独给路由器

[总 Anchor](../anchor_cn.md) · [Protocol](../../../experiments/10_loop_mechanisms/E05_context_router/protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md#h05)

## 1. 研究问题

什么时候应把上轮检索结果单独给路由器？本题服务于一个决策。在引入新的 Loop 记忆或专家分工前，确定哪个信息或训练路径对预测有用。

## 2. 来源

尚老师在《恒杰学长讨论》23:42–25:05 讨论粗模块选细专家，《Loop架构设计》11:31 和 30:37 讨论上一轮关注内容选择下一轮专家。V3 第 5–6 页使用多槽语义读取。09 研究跟踪 FFN 路由。

[V3 原报告](/data/250010109/Research_System/Projects/small_model/users/HengjieCao/docs/12-10-Looped_Transformer_V3架构突破与全系列实证总结报告.pdf) · [12 月 8 日会议转写目录](/root/.codex/attachments/e374f0da-cfb2-4dfa-b1fd-c33f55b35c2d)

## 3. 假设与竞争解释

只有在历史读出提供残差里缺乏的、与样本对应的信息时，单独给路由器才可能有稳定增益。替代解释是额外参数、固定位置或随机激活。

## 4. 决定性比较

冻结 K1 换远端前缀且固定后缀，比较末轮读出和原路由。用平衡合成多专家执行器分别训练真历史、错配历史、零历史，输入维度、初权、专家及优化匹配，交叉残差是否含历史，测错误率、负载和 CE。继承 09 如已完成的自然语言对照。

## 5. 样本与测量

冻结比较保持输入文档和目标词位。合成统计按初始化与数据种子配对。样本、分母和指标见 Protocol 与运行回执。

## 6. 裁定条件

真历史须优于零和错配，且增益应集中于残差缺历史的条件。冻结相关性不裁定真实语言训练增益。

## 7. 适用范围

同构 K1 与独立 R4 各自判断。原作者 V3 权重待取得后可重放。实际数据效率与推理耗时需要相应端点。

## 8. 当前决定

### 早期检查点的判断

典型条件下支持增量信息假设。残差缺历史时，合成真/错配/零输入的路由正确率为 100.0%/25.0%/25.4%。完整复制条件三组都为 100%。真实 A1 第 1,000 步的第 9 轮锚词路由历史置零会改变 Top-4，局部损失上升。真历史与零历史整体验证 CE 在该步相差 +0.0015 nat。当时尚待三组同预算端点。

[实验 Summary](../../../experiments/10_loop_mechanisms/E05_context_router/summary.md) · [综合报告](../anchor_cn_final_report.md)

### 跨实验复核

2026-12-12 · AI 事后复核。[问题 09 的三组训练](../../../experiments/09_history_readout_routing/E01_ffn_router_context/summary.md)已在两个种子上[完成验收](../../../explore/1211_history_readout_routing/log.md)。在重建 K1 中，单独提供历史没有稳定改善稀有词预测。还需要区分历史的来源、读取时刻和实际受益的词位。

**这里的“上轮语境”到底是什么？** [K1 实现](../../../../../../Projects/small-model-moe/code/1211_history_readout_routing/model.py)在第 t 轮从历史槽读取 `y_src`。一条路径经过门控和输出投影写进残差，形成专家输入。另一条路径把同一轮的 `y_src` 加工成额外路由分数。当前输入本来就能携带这条线索。直接把第 t−1 轮读出送给第 t 轮路由器，仍是另一个待检验的问题。

**为什么换专家代价大，换语境却可能没影响？** [路由计算](../../../../../../Projects/small-model-moe/code/1211_history_readout_routing/model_moe.py)先将两路分数相加，再取前四位。固定输入时，第五名想超过第四名，换语境给它带来的相对增分须大于原分差。其余候选同理。名单相同仍可能改变混合权重。强制换专家直接越过了分数竞争。

在 32 对同后缀样本中，L6 只换历史时，两个种子的 Top-4 分别保留 93.75% 和 90.63%，锚点损失变化区间都跨零。强制换掉四位专家则分别增损 0.1346 和 0.1321 nat。见[种子 0](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/diagnostics/A1/d3_router_intervention.csv)和[种子 1](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/diagnostics_seed1/A1/d3_router_intervention.csv)。[复核面板](../../../explore/1211_loop_mechanisms/log.md#2026-12-12--h05-口径复核)后发现，最低频目标只占 1/32。因此真实长尾上的选择机制仍未定位。

**AI 建议，未执行。** 先找近处后缀相同、远端事实改变时正确低频答案会翻转的样本。用独立数据核对当前残差、本轮及上一轮读出各自能提供什么线索。[合成对照](../../../experiments/10_loop_mechanisms/E05_context_router/summary.md)提示，当前残差缺线索的条件最有区分力。对已有支路固定专家输入，比较真历史、错配与置零。若真历史只在残差难读组稳定胜过两组，优先验证信息增量。若额外线索没有跨过分差且权重不变，查投影。若选择改变却没降损失，查专家输出。样本不足则先补覆盖，暂缓架构判断。
