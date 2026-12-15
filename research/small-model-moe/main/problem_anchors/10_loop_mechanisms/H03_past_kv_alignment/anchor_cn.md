# 早轮 Query 能否读出历史词的后轮 Key 和 Value

[总 Anchor](../anchor_cn.md) · [Protocol](../../../experiments/10_loop_mechanisms/E03_past_kv_alignment/protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md#h03)

## 1. 研究问题

早轮 Query 能否读出历史词的后轮 Key 和 Value？本题服务于一个决策。在引入新的 Loop 记忆或专家分工前，确定哪个信息或训练路径对预测有用。

## 2. 来源

尚老师在《恒杰学长讨论》26:03–26:58 指向当前词查询对过去词使用更深 KV。《问题理解》第二段 01:36 讨论粗记忆和细位置对齐。V3 第 5 页保存多个语义快照。

[V3 原报告](/data/250010109/Research_System/Projects/small_model/users/HengjieCao/docs/12-10-Looped_Transformer_V3架构突破与全系列实证总结报告.pdf) · [12 月 8 日会议转写目录](/root/.codex/attachments/e374f0da-cfb2-4dfa-b1fd-c33f55b35c2d)

## 3. 假设与竞争解释

若天然坐标对齐，早轮 Q 借用后轮且只限过去位置的 KV，在同样位置数下能改善证据排序和答案。竞争解释是跨轮坐标失配，或得益于标签和位置泄漏。

## 4. 决定性比较

PopQA 真证据与同关系干扰证据采用两种顺序，用训练 tokenizer 重标跨度。R4、K1 第二轮只换历史位置 K 或 K/V，查询自身保留本轮 K/V。做词位打乱和同范数。用原末端头比较两候选答案并测证据注意力质量。追加有组线索和细节地址的合成任务，对比对齐与独立坐标。

## 5. 样本与测量

冻结比较保持输入文档和目标词位。合成统计按初始化与数据种子配对。样本、分母和指标见 Protocol 与运行回执。

## 6. 裁定条件

预测以答案对数优势和顺序稳健为准。交换损伤时，检查深 K 本身的可读性、同范数是否恢复及合成有监督对齐。

## 7. 适用范围

同构 K1 与独立 R4 各自判断。原作者 V3 权重待取得后可重放。实际数据效率与推理耗时需要相应端点。

## 8. 当前决定

2026-12-12 · AI 复核。先问早轮 Query 是否读得懂深层 Key。映射能在部分条件下恢复检索，直接替换失败也可能来自坐标不匹配。基线接近随机的任务无法裁定迁移收益。

[实验 Summary](../../../experiments/10_loop_mechanisms/E03_past_kv_alignment/summary.md) · [综合报告](../anchor_cn_final_report.md)
