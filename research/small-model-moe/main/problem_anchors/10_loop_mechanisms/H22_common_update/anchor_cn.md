# H22　同一轮更新能否只改已有方向？
[H21 语义](../H21_semantic_write/anchor_cn.md) · [测前协议](../../../experiments/10_loop_mechanisms/E22_common_update/protocol.md) · [执行与证据](../../../explore/1223_common_update/log.md)

## 1. Problem Definition
星宇批准对 V7 Base L3 做三项冻结检验。若模型用基本线索就能识别或解出一道新题，同一位置的 K 还需要保存哪些变化？这解释共享投影下写入的作用。承接[尚老师 23:33 的组合假设](../../../../../../daily_research_reports/1221/meeting_chat/meetings/1218_main.md#L234)及[给现有设计找依据的要求](../../../../../../daily_research_reports/1221/meeting_chat/meetings/1221_KV.md#L352)。
## 2. Physical Priors
L1、L2 共用投影。相同方向仍可有不同逐词系数。多个基础特征的组合可以落到新方向。常见题的主方向只是候选，几何集中也可能来自投影偏好。
## 3. Falsifiable Hypotheses
H1 基础题的 K1 主空间跨表达、跨学科保留高于随机的变化。若换题材后优势消失，H1 受损。

H2 在 L3，使用这组方向上的真实更新就能恢复大部分 K2 读取收益。若留下明显损伤，就应保留空间外更新。

H3 从旧缓存逐词预测剩余更新能恢复大部分 B 到 D 的差距。若只能降低张量误差或损害答案，此恢复路径未获支持。
## 4. Mathematical Model
每头位置旋转前的 k 用原归一化。P 是独立题组去均值后前八个右奇异向量张成的正交投影。Δ=k₂−k₁，B=k₁+PΔ，C=k₁+(I−P)Δ。真实旋转后供 L3 读取。D 读 k₂，A 读 k₁。式 B+C=A+D 只适用于向量。任务代价取负正确候选分差或网页 NLL。以 D 对 A 的优势为分母，检验 B 是否恢复 90%。训练目标见协议。
## 5. Computational Realization
同一词元的 K1、F1、V0 输入每头线性模型或小型网络预测 (I−P)Δ，输出再次投影到补空间。保留 F2 和后续原计算。B 需要真实更新。额外对照仅使用旧输入预测整个 Δ。每题看完整答案概率、两种措辞与条件翻转。
## 6. Minimal Falsification Tests
随机同维、等幅、原生回放、替换未来、配对重采样。先判能力和 A 对 D 的差，再解释分解。不以跨模型排名代替该干预。
## 7. Current Evidence
测前依据为 [E21](../../../explore/1223_semantic_write/log.md) 的局部 Query 干预不支持固定分工。新数据见执行记录。
## 8. Claim Boundary And Next Decision
只检验一处读取、一个检查点。空间外指相对当前投影。考点、算题、低频词与长尾学习分开判断。若旧输入有效，再查全段与成本。若仅重构有效，保留原模型。

### 补充问题　不同阶段怎样利用已有信息
星宇追加 E22 深度研究。[补充协议](../../../experiments/10_loop_mechanisms/E22_common_update/depth.md) · [执行记录](../../../explore/1223_common_update/log.md)。编号与原三项区分。深度 H1 预测独立 K、V 的逐词可读性下降。深度 H2 预测条件绑定能力增强。深度 H3 预测真实重配历史内容能够帮助恢复细节。每条的反证及竞争解释见协议。主判据是同一模型、同一阶段、同一读者的配对效应。

### E22 结果与下一判断

[Summary](../../../experiments/10_loop_mechanisms/E22_common_update/summary.md) · [Detailed](../../../experiments/10_loop_mechanisms/E22_common_update/detailed.md) · [过程](../../../explore/1223_common_update/log.md)

AI 判断，原 H1 只有几何支持。原 H2、H3 未通过预设恢复标准，证据不足以定等效。深度 H1 的统一下降被前词反例推翻，H2 的绑定行为未过门，H3 得到读出与局部预测的分项支持。下一步先验证同一预测任务中哪个词位需要 V0，避免用题干均值的上升直接解释预测收益。未启动改训。
