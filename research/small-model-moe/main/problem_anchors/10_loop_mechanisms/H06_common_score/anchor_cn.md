# 公共 Key 方向会压过尾事实，还是帮助定位尾事实

[总 Anchor](../anchor_cn.md) · [Protocol](../../../experiments/10_loop_mechanisms/E06_common_score/protocol.md) · [实验日志](../../../explore/1211_loop_mechanisms/log.md#h06)

## 1. 研究问题

公共 Key 方向会压过尾事实，还是帮助定位尾事实？本题服务于一个决策。在引入新的 Loop 记忆或专家分工前，确定哪个信息或训练路径对预测有用。

## 2. 来源

《恒杰学长讨论》20:46–21:52，《共享分开学习推导》01:45–05:29。已有 E01 测量共享的六个层位，本题加入真实 Loop。

[V3 原报告](/data/250010109/Research_System/Projects/small_model/users/HengjieCao/docs/12-10-Looped_Transformer_V3架构突破与全系列实证总结报告.pdf) · [12 月 8 日会议转写目录](/root/.codex/attachments/e374f0da-cfb2-4dfa-b1fd-c33f55b35c2d)

## 3. 假设与竞争解释

公共分量可能提高干扰项的相对分数，也可能提高正确项的分数。竞争解释是投影只因减小分数或任意改动而损坏预测。

## 4. 决定性比较

PopQA 高浏览量 fit 页拟合证据 Key 的未中心化主空间，独立 test 页测 A 即公共投影带来的真与干扰分差。固定 V，比较去公共方向、同秩随机及按查询匹配分数改变量的随机方向。测证据质量和真实读头答案对数优势。

## 5. 样本与测量

冻结比较保持输入文档和目标词位。合成统计按初始化与数据种子配对。样本、分母和指标见 Protocol 与运行回执。

## 6. 裁定条件

检查正负 A 和去投影后的响应。只有答案后果和随机匹配对照共同指向干扰，才在相应域支持公共压制。

## 7. 适用范围

同构 K1 与独立 R4 各自判断。原作者 V3 权重待取得后可重放。实际数据效率与推理耗时需要相应端点。

## 8. 当前决定

2026-12-12 · AI 复核。公共方向也可能提供定位线索。若去掉它同时降低目标证据的权重，预测变差仍可由检索受损解释。应先区分任务所需的线索和竞争项。

[实验 Summary](../../../experiments/10_loop_mechanisms/E06_common_score/summary.md) · [综合报告](../anchor_cn_final_report.md)
