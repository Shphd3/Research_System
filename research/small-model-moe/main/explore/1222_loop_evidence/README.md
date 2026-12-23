# H16　额外一轮如何利用同一份历史

[完整图文与三种讲法](../../../../../daily_research_reports/1222/loop_evidence/index.html) · [汇报稿](../../../../../daily_research_reports/1222/meeting_report/loop_evidence.md) · [Anchor](../../problem_anchors/10_loop_mechanisms/H16_loop_evidence/anchor_cn.md) · [主协议](protocol.md) · [带时间和失败记录的过程](log.md)

研究目标由星宇指定。以下为 AI 的阶段判断，待研究者确认。冻结模型验证已经结束。没有需要恢复的训练或新作业。

## 从哪个结果进入

| 对应判断 | 先看 | 再核对 |
|---|---|---|
| H1 逐头预测后 16/128 个方向保住九成读出和预测的联合门槛未通过 | [四块、错位、秩和浅层](base-15259_store_web.csv) | [另批](base-15259_store_hold.csv) · [新闻](base-15259_store_news.csv) |
| H1 的竞争解释得到支持。跨头结构能找回当前词写入 | [测前推导](p4.md) · [逐头与跨头](base-15259_struct_challenge.csv) | [两类误差](base-15259_struct_diag_challenge.csv) · [NoMix 反向](nomix-30518_joint_challenge.csv) |
| 缓存可恢复，是否还需要重读须另测 | [联合协议](p4_bridge.md) · [同一网页](base-15259_joint_challenge.csv) · [同一行为题](base-15259_joint_action_0.csv) | [全前缀长窗](base-15259_live_maxctx.csv) · [第二时刻](base-30518_live_maxctx.csv) · [真实字节](base-15259_stream_maxctx.csv) |
| H2 读取会选择不同细节，未证实特定剩余需求单调增加 | [同一接收层](p2.md) · [交叉](base-15259_bridge_web.csv) · [换问题及部件](parts.md) | [读出来源](base-15259_origin_web.csv) · [相同位置窗口](base-15259_matched_web.csv) · [同层换问题](base-15259_alloc_action_0.csv) |
| H3 有可传递的职业证据，未证实产生新绑定 | [能力前提](p3.md) · [行为结果](base-15259_gate.csv) · [语义](base-15259_sem_action_0.csv) · [线性可读](base-15259_probes.csv) | [交互](base-15259_cross_action_0.csv) · [状态交换](p7.md) · [原词](base-15259_carry_action_0.csv) · [留出的另一组职业](base-15259_carry_reserved_0.csv) |
| 旧读写回与专家加工有独立作用 | [钳住 L9](base-15259_down_web.csv) · [因子分解](base-15259_response_web.csv) | [TokMix 输入与路由](base-15259_parts_web.csv) · [连续复用](base-15259_distance_web.csv) |
| 个例与反例 | [选例依据](cases.md) · [索引](base-15259_case_meta.csv) · [八头](base-15259_case_heads.csv) · [150 行重放](base-15259_case.csv) | [主网页总体](base-15259_repeat_web.csv) · [另一批总体](base-15259_repeat_hold.csv) |

## 口径与来源

- [本地输入](assets.json)及[检查记录](/data/250010109/MoE_Router/experiments/1222_loop_evidence/access.json)。[权重](weights.csv)及[技术重放](replay.csv)。Base 两个时刻来自同一训练，NoMix 为另一训练，均为种子 42。
- [各数据分片](documents.csv) · [P6 新文章](heldout.csv) · [题组摘要](stimuli.csv)。DCLM 每篇取一个前缀，XSum 使用正文。相同历史中配对比较，再按文章或 24 个职业词对重抽。组内的 8 头、32 个词和不同问法不增加独立样本。技术样本不进入主评。
- [原始目录](/data/250010109/MoE_Router/experiments/1222_loop_evidence/)下的数值包见[逐文件哈希](arrays.csv)。例如[真实网页](/data/250010109/MoE_Router/experiments/1222_loop_evidence/base-15259_bridge_web.npz)、[干预同一题的状态](/data/250010109/MoE_Router/experiments/1222_loop_evidence/base-15259_carry_action_0.npz)、[长窗](/data/250010109/MoE_Router/experiments/1222_loop_evidence/base-15259_live_maxctx.npz)与[职业文本及反事实编号](/data/250010109/MoE_Router/experiments/1222_loop_evidence/action_0.json)。报告第 12 节附 254 份数值包的逐文件入口。
- 原始计算保留英文字段。est、lo、hi 为均值或比值及配对 95% 区间。loss 为干预减原生的负对数似然增量，越小越好。ce_G 为去掉细节减真实恢复的增损，越大越有用。m 是正确职业减竞争职业的 logit 差，I 是同一证据下问职业减问动物的 m。A/B/C/D/E 语义见[协议](protocol.md)。旧 S 系列的字母不能直接套用。
- [过程](log.md)保留测前改写、精度中断、键名与重算检查器修复。P4 及以后为看到早期结果后设立的新问题，范围以各自测前版本为准。[锁定摘要与前缀检查](frozen_checks.csv)和[独立点估计及区间](crosschecks.csv)可区分复核项目和未独立复算的探索项。

## 只读复核

从 Research_System 根目录运行。以下命令不训练，不再执行模型前向，不覆盖原始文件。

~~~bash
source Projects/small-model-moe/code/1222_loop_evidence/env.sh
python tools/check_assets.py --strict --catalog "$EV_LOG/assets.json"
python "$EV_CODE/audit16.py"
~~~

[审计代码](../../../../../Projects/small-model-moe/code/1222_loop_evidence/audit16.py)独立实现关键统计，不导入实验推理脚本。[本次输出](/data/250010109/MoE_Router/experiments/1222_loop_evidence/verification.log)包括 592 个效应、163 个独立重抽区间、前缀排重、权重和 254 份数组的摘要。原区间 5,000 次，复核 8,000 次。个别端点舍入不等于主判据改变。

若要复算逐头存储和状态交换的表格，用独立目录保存结果。

~~~bash
source Projects/small-model-moe/code/1222_loop_evidence/env.sh
review_dir=$(mktemp -d)
(
  export EV_LOG="$review_dir"
  python "$EV_CODE/analysis16.py" base-15259 web
  python "$EV_CODE/carry_stats.py"
)
printf '%s\n' "$review_dir"
~~~

后期统计保留 15 位小数，最早的表保留 10 位。比较字段与数值，不以文件逐字相同为要求。独立复算 9 张表，原始数值与区间最大绝对差小于 5×10⁻¹¹。

## 找到实际干预代码

[代码目录](../../../../../Projects/small-model-moe/code/1222_loop_evidence/)按阶段组织。[逐层重放](../../../../../Projects/small-model-moe/code/1222_loop_evidence/replay.py)使用[长训源码副本](/data/250010109/MoE_Router/experiments/1220_pair/d384/src/v7_arch.py)和[实际配置](/data/250010109/MoE_Router/experiments/1220_pair/d384/run_base/config.json)。

- P1 用 [fit.py](../../../../../Projects/small-model-moe/code/1222_loop_evidence/fit.py) 和 [store.py](../../../../../Projects/small-model-moe/code/1222_loop_evidence/store.py)。
- P2–P3 用 [bridge.py](../../../../../Projects/small-model-moe/code/1222_loop_evidence/bridge.py)、[parts.py](../../../../../Projects/small-model-moe/code/1222_loop_evidence/parts.py)、[qualify.py](../../../../../Projects/small-model-moe/code/1222_loop_evidence/qualify.py) 和 [semantic16.py](../../../../../Projects/small-model-moe/code/1222_loop_evidence/semantic16.py)。
- P4 的[多头求解](../../../../../Projects/small-model-moe/code/1222_loop_evidence/structure16.py)与[联合干预](../../../../../Projects/small-model-moe/code/1222_loop_evidence/joint16.py)分开。取左零空间基后，用基的转置作用在四头分块矩阵上。完整公式见教学稿第 5 节。
- P5 依次检查[后层响应](p5_response.md)、[交互](p5_cross.md)、[权重乘积](p5_product.md)、[区间粒度](p5_scale.md)、[连续复用](p5_distance.md)、[接收者](p5_receiver.md)和[同层换问题](p5_allocation.md)。每节报告均给代码与原始表。
- P6 [逐步实现](../../../../../Projects/small-model-moe/code/1222_loop_evidence/stream16.py)与[整段干预](../../../../../Projects/small-model-moe/code/1222_loop_evidence/live16.py)按[因果条件](p6.md)分开。
- P7 [状态交换](../../../../../Projects/small-model-moe/code/1222_loop_evidence/carry.py)与[单词回放](../../../../../Projects/small-model-moe/code/1222_loop_evidence/case16.py)。报告来自[绘图代码](../../../../../Projects/small-model-moe/code/1222_loop_evidence/charts16.py)和[内容及链接](../../../../../Projects/small-model-moe/code/1222_loop_evidence/report16.py)。

## 恢复时先做的判断

1. 目标为解释并改进真实架构时，先核目标宽度、键的总宽、融合门和实际窗口。当前 d384 的跨头约束不能按原式迁移到同键宽 d512。优先比较同一前缀的实际常驻、重算峰值、延迟与质量。没有据此改变训练。
2. 目标为关系形成时，先获得换人物归属仍能随题双向改答的材料或权重。只有通过这个能力门，才有理由继续拆绑定。当前没有启动额外训练或申请新资源。


## 原始锁定与阅读版

[首次核验表](frozen_checks.csv)的 current 指首次核验时的原件。四份测前原文已按原始字节保存到[原件目录](/data/250010109/MoE_Router/experiments/1222_loop_evidence/pre_docs/)，包括 [Anchor](/data/250010109/MoE_Router/experiments/1222_loop_evidence/pre_docs/anchor_cn.md)、[重建](/data/250010109/MoE_Router/experiments/1222_loop_evidence/pre_docs/p4.md)、[交互](/data/250010109/MoE_Router/experiments/1222_loop_evidence/pre_docs/p5_product.md)和[路径](/data/250010109/MoE_Router/experiments/1222_loop_evidence/pre_docs/parts.md)。现工作文件只调整了数学分隔符以及一处转置符号的重复转义。历史哈希未改。[前后摘要](format_checks.csv)和[格式核对程序](../../../../../Projects/small-model-moe/code/1222_loop_evidence/math_format16.py)逐字节检查允许的转换。审计先核原件，再核阅读版。[更新后只读检查](/data/250010109/MoE_Router/experiments/1222_loop_evidence/review_formatted.log)。

