# 已有能力与低频组合的分发

[问题 11](../../problem_anchors/11_compositional_routing/anchor_cn.md) · [E01 待审方案](../../experiments/11_compositional_routing/E01_roster_routing/protocol.md) · [数据与实现](../../../../../Projects/small-model-moe/code/1214_compositional_routing/README.md)

## 12 月 14 日　先审核比较能否回答问题

研究者要求先比较理想、随机、学习、Dense，构造可读题，再共同定稿。本轮只准备样例和接口，训练 `NOT RUN`。QK/V 由分析对话负责。

`AI_PROPOSAL`　E07 的姓氏预热只说明一个筛选条件可能有用。新设计给四项能力独立位置。若总共只有两项，组合题永远调用两项，随机和理想会退化成同一种选择。

生成前约定，每表 16 行，四道单项题各选四行，六道双条件题各选一行且互异。只改题意或只改行序时，分别检查答案变人或只变行号。检查随机负载和答案隔离。若任一条件不成立，先修题面与接口。

训练前待审预测与反例见 [Anchor 第三节](../../problem_anchors/11_compositional_routing/anchor_cn.md#3-falsifiable-hypotheses)。先测第零步，避免把现成能力误算成加速。正式实验需在冻结后按同一 Protocol 登记。

## 12 月 14 日　审核材料自检

`review` 命名空间，生成种子 1214，随机选择种子 1215。首次生成于 2026-12-14 06:47 UTC 左右。6 张表，60 道原题。原句、改写和重排合计 72 条单项、108 条组合。[题面](../../../../../daily_research_reports/1214/compositional-routing/questions.jsonl)与[审核键](../../../../../daily_research_reports/1214/compositional-routing/audit.jsonl)逐行对应。完整哈希见[当日清单](../../../../../daily_research_reports/1214/SHA256SUMS)。

独立解析器逐题复核交集。每表六道双条件各有一名不同的正确人选。角色互换按预期换人。改写保持答案，换序后答案行号改变但仍是同一个人。故意混入标签和篡改答案都被拒绝。另用 288 张临时工程表检查三种取值划分。它们均未进入正式实验。

同表六种随机分配各一次。每个专家每表出现 3 次。36 道原始组合题中，随机路线与理想路线恰好相同 2 次。这个数字只描述样例中的抽签。未据此更换种子。正式比较必须另外报告偶合比例。

[交互名册](../../../../../daily_research_reports/1214/compositional-routing/index.html)的四种分发、三种变体和 60 道题共 720 种切换通过页面检查。图已按实际渲染核对。[接口自检](../../../../../Projects/small-model-moe/code/1214_compositional_routing/check_contract.py)仅用占位输入和关闭梯度的前向。检查了单项共用、禁止错误标签、换序、填充和损失归一化。[批次检查](../../../../../Projects/small-model-moe/code/1214_compositional_routing/batches.py)通过。未进行模型训练、指标选优或正式测试。
