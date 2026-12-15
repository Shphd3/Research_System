# 为什么跨槽共用分母与先分槽再平均会给出不同结果

[总 Anchor](../anchor_cn.md) · [Protocol](../../../experiments/10_loop_mechanisms/E04_slot_softmax/protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md#h04)

## 1. 研究问题

为什么跨槽共用分母与先分槽再平均会给出不同结果？本题服务于一个决策。在引入新的 Loop 记忆或专家分工前，确定哪个信息或训练路径对预测有用。

## 2. 来源

V3 第 5–6 页的 AttentionRes 与联合 softmax 对照。导师在《共享分开学习推导》02:31、05:06 区别 softmax 竞争与参数分工。

[V3 原报告](/data/250010109/Research_System/Projects/small_model/users/HengjieCao/docs/12-10-Looped_Transformer_V3架构突破与全系列实证总结报告.pdf) · [12 月 8 日会议转写目录](/root/.codex/attachments/e374f0da-cfb2-4dfa-b1fd-c33f55b35c2d)

## 3. 假设与竞争解释

若相关槽的证据强度随查询变化，槽内归一化会抹去可用于外层比较的分数水平。另一解释是固定槽权或门控能从额外线索推回正确分配。

## 4. 决定性比较

同一 K1 末轮和 Q/K/V/bias，逐位置 softmax 对照逐槽加 logsumexp 拼接、等权混合和仅用原槽偏置混合。测误差、下一词 CE、槽权。合成每槽有细地址且相关槽随机，以相同训练对比共享打分，追加槽选择线索直接可见的条件。

## 5. 样本与测量

冻结比较保持输入文档和目标词位。合成统计按初始化与数据种子配对。样本、分母和指标见 Protocol 与运行回执。

## 6. 裁定条件

等式要求误差在浮点容差内。其余结果检验补回 logZ 或额外槽线索能否恢复，结论限于可访问信息。

## 7. 适用范围

同构 K1 与独立 R4 各自判断。原作者 V3 权重待取得后可重放。实际数据效率与推理耗时需要相应端点。

## 8. 当前决定

2026-12-12 · AI 复核。槽内归一化丢掉了跨槽比较所需的总权重。讨论两级读取时，先核对外层还拿得到哪些槽间分数，再解释与全局归一化的差别。

[实验 Summary](../../../experiments/10_loop_mechanisms/E04_slot_softmax/summary.md) · [综合报告](../anchor_cn_final_report.md)
