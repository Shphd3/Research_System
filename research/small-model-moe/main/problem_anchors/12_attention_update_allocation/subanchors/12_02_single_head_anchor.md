# 单头 Attention 里，常规更新经哪条路径干扰长尾例外？

[问题 12](../anchor_cn.md) · [E02 执行方案](../../../experiments/12_attention_update_allocation/E02_single_head/protocol.md) · [日期记录](../../../explore/1215_single_head/log.md) · [FEST 手算](../../../../../../daily_research_reports/1215/single_head_review/fest.html)

## 1. Problem Definition

研究者确认一起做前三阶段。逐一隔离第二层 Q、K、V、O 的完整更新，找候选公共方向，再分解梯度。目的是找到既能复用常规计算，又能保护稀有条件规则的参数分工。分块训练与自动学习路由留到后续。研究者保留科学判断。

## 2. Physical Priors

普通镇木工领锤子，Glen 木工领针。针既可以是裁缝的常规物品，又可以是木工的例外。输入有共同线索，两道题需要的输出修正可能相反。Q 和 K 改变寻找证据的权重。V 和 O 改变在给定权重下传递的内容。单头减少头间补偿，后续网络仍能抵消干预。

## 3. Falsifiable Hypotheses

AI 的预测是，强化同职业常规答案，比在相同来源镇强化其他职业更伤害例外。若条件冲突主要发生在 X，同职业的额外伤害应集中于 X，且超过同秩随机划分。若 H 或 Z 更强，或者随机也能找到同样多的冲突，就放弃 X 优先。若专家优势能靠缩步或换组重现，先查更新大小与门的通用稀释作用。

## 4. Mathematical Model

每个实验固定一块 $W_0$。共享组加一个可训练的完整矩阵。拆分组从四个零增量中选两个，各占一半。专家用二倍无动量 SGD 步长。同一笔梯度对自身的直接作用相同，对共用 $m$ 位专家的另一句只剩 $m/2$。这只对固定门、同一参数点和指定词位成立。

在同一个预热基底上，选定输入、输出投影 $P_i,P_o$。整块梯度按输出行与输入列分开。

$$H=P_oG,\qquad X=(I-P_o)GP_i,\qquad Z=(I-P_o)G(I-P_i).$$

常规题 a 更新后，例外 b 的一阶损伤系数是 $-\langle G_b,G_a\rangle_F$。正交性使它等于三块各自损伤系数之和。单个线性位置的 $X=[(I-P_o)\delta](P_i x)^\top$，$\delta$ 是损失对输出的导数。两道题 X 的内积等于公共输入的内积乘以其余输出误差的内积。多位置先加总梯度再计算，保留跨位置项。有限步长损失和整条训练轨迹不服从这个加法。

## 5. Computational Realization

常规预热确定各投影的四组八维候选基底。混训学过例外后，同一单头模型复制出共享和专家分支。只让一个投影的增量继续读常规文本。阶段二、三复用同一批起点，包含阶段一没有优势的矩阵。H、X、Z 在这一轮只作诊断。

## 6. Minimal Falsification Tests

在同一组常规来源镇换职业，检验额外冲突。再看例外换措辞后的同题帮助和普通批次的波动。比较共享全步、半步、互补分组及固定随机分组。保护需要普通更新确有伤害、起点合格、常规预测不退步。见 [E02 判据](../../../experiments/12_attention_update_allocation/E02_single_head/protocol.md#15-success--failure--insufficient-evidence)。

## 7. Current Evidence

[四头 E01](../../../experiments/12_attention_update_allocation/E01_attention_update/summary.md) 的 O 在固定门下只有 1/4 个世界支持拆 X。后续四头终点诊断发现，V 在 155/168 个规则实例中，同职业更新比换职业更有害。K 平均损伤差更大。来源为 1215 的 rank_results/conflict.csv。旧模型已经遗忘部分规则，只作提出假设的线索。

## 8. Claim Boundary And Next Decision

整块训练给出这套理想分组的净收益。局部梯度只能提名下一阶段值得直接干预的部分。若整体无效仍查异号抵消。不能据此推断真实语料上的数据效率、学习门收益或多头优劣。
