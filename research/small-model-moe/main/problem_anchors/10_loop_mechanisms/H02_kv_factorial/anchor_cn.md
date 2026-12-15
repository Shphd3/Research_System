# 冻结后段读取需要新 Key、细节 Value，还是两者都需要

[总 Anchor](../anchor_cn.md) · [Protocol](../../../experiments/10_loop_mechanisms/E02_kv_factorial/protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md#h02)

## 1. 研究问题

冻结后段读取需要新 Key、细节 Value，还是两者都需要？本题服务于一个决策。在引入新的 Loop 记忆或专家分工前，确定哪个信息或训练路径对预测有用。

## 2. 来源

《恒杰学长讨论》07:03–09:48、15:30，《问题理解》第二段 01:36。V3 第 3、5–6 页区分语义档案与第 0 轮原词 Value。

[V3 原报告](/data/250010109/Research_System/Projects/small_model/users/HengjieCao/docs/12-10-Looped_Transformer_V3架构突破与全系列实证总结报告.pdf) · [12 月 8 日会议转写目录](/root/.codex/attachments/e374f0da-cfb2-4dfa-b1fd-c33f55b35c2d)

## 3. 假设与竞争解释

若位置匹配与取回内容承担不同功能，固定 Q 只换 K 或只换 V 会对损失产生不同影响。另一解释是任意跨轮置换的离分布损伤。

## 4. 决定性比较

R4 固定最后一轮 Q、残差、FFN、读头，独立换上一轮 K 和 V，并在原 K 下换第一轮 V。K1 固定末轮 Q、归一化、门控和路由计算，关闭原词支路，并用原词支路跨序列置换作参照。保存 DCLM 高频及末桶配对下一词 CE。

## 5. 样本与测量

冻结比较保持输入文档和目标词位。合成统计按初始化与数据种子配对。样本、分母和指标见 Protocol 与运行回执。

## 6. 裁定条件

原生前向通过数值复核后，分别报告 K/V 主效应和交互。K1 原词读取的证据要求关闭和错配均削弱预测。缓存节省和重训质量需另测。

## 7. 适用范围

同构 K1 与独立 R4 各自判断。原作者 V3 权重待取得后可重放。实际数据效率与推理耗时需要相应端点。

## 8. 当前决定

2026-12-12 · AI 复核。在 K1 中，保留检索位置而换走原词 Value 仍会损害预测，说明取回的内容有作用。若要判断能否复用缓存，先分开检查地址与内容的可替代性。

[实验 Summary](../../../experiments/10_loop_mechanisms/E02_kv_factorial/summary.md) · [综合报告](../anchor_cn_final_report.md)
