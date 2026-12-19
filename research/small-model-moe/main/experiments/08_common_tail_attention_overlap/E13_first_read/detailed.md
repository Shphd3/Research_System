# 首轮限制、跨表复用和语序干预

[问题 08.05](../../../problem_anchors/08_common_tail_attention_overlap/subanchors/08_05_first_read_anchor.md) · [主协议](protocol.md) · [交叉替换](crossed_read.md) · [常规变化](shared_change.md) · [换序](reword.md) · [位置](position_read.md) · [日期记录](../../../explore/1216_condition_loop/log.md) · [执行清单](../../../explore/1216_condition_loop/executions.md) · [摘要](summary.md)

## 1. 让问题和每一条记录先各自读条件

复用 [E11](../E11_condition_loop/detailed.md) 的合成英文口令任务。记录顺序随机，不指定要读哪一行。每种策略独立训练，初始参数相同。宽 96，前馈 192，单头，同一套参数用四次。每个普通模型 92,256 个参数。45 词前缀，训练目标仅一个答案位置，全 71 词。每次更新 64 问，训练 8,192 次，共 524,288 个答案目标。训练集每遍 65,536 问，直接提问过的低频格各 256 次，常规格各 5,376 次。

| 处理 | 只在哪一轮改动 | 口令词能看什么 | 整个问题的最后一词能看什么 |
|---|---:|---|---|
| J | 不变 | 全部因果前文和自己 | 全部因果前文和自己 |
| Rec | 1 | 本行分部、物品 | 全部因果前文和自己 |
| Ask | 1 | 全部因果前文和自己 | 所问物品、分部别名 |
| Both | 1 | 本行分部、物品 | 所问物品、分部别名 |
| Late | 3 | 本行分部、物品 | 所问物品、分部别名 |
| Filler | 1 | the、code | the、at |
| Novel | 1 | 本行分部、物品 | 所问物品、分部别名 |

只有 Novel 在训练中完全拿走目标的 32 个组合，改用边缘词频匹配的表。第一轮做限制时，原本表示当前口令的词没有丢失。即使不让它读自己，该词仍在残差路径中。这五个接收点以外都照常计算。记录端给每行的内容附上两个条件，提问端把所问条件放到末词。后面三轮仍需要头自己选择和读取。掩码来自模板的绝对位置。模型没有得到哪个口令才是正确答案。

## 2. 开发如何改变问题

[开发 pt-qz6ayp3z](/data/250010109/MoE_Router/experiments/1216_condition_loop/e13/dev/release/r01/certificate.json) 完成 4 个世界的 28 次训练。独立确认使用新世界，保留全部处理。开发读数不混入最终均值。这批的普通模型低频双对均值为 22.41%。Rec、Both、Novel 都为 100%。Rec 第二轮和第四轮正确记录排首位分别约 99.81% 和 39.75%。因此不能固定用第四轮分数作所有模型的功能读数。

1. 对成功模型，本轮先前已规定换表、改条件、单换 K、单换 V 以及跨两个供体换 K 和 V。操作后只看四行最高分会混淆读取和答题。所有主比较均重算词表首选。
2. 看过开发的部分成功后，单列 H31–H33。把常规题中换分部、换物品的平均变化分别或一起加进去。保留原来没有解出题的世界。改变某个条件与搬来整道新题不同。另有等幅随机、反向、别名和同表移植对照。
3. 开发时换语序，按训练词类重新定位已知条件，仍有错误。旧位置互换在开发同样有效。再提出 H36 和 H37，专门看 K、V 哪条通道受位置影响。这些变化都先于独立确认训练。地点、语法、答案的范围都非常有限。这些冻结实验无法判断从头采用同一方案训练会有什么收益。

[开发主对照](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/binddev_read.csv) · [常规变化](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/shareddev_effects.csv) · [改写](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/syntaxdev_read.csv) · [改写后的第一轮](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/locationdev_read.csv)

## 3. 训练主张如何过关

[确认 pt-t2n4pzs1](/data/250010109/MoE_Router/experiments/1216_condition_loop/e13/confirm/release/r01/certificate.json)。12 个世界，7 臂，每臂 524,288 个监督。252 份中间与末次状态。每臂每世界 8,192 个低频问题。一个问题有配对的换分部题和换物品题。每种切换各含 4,096 对，对内两问都对才算一次。第一列常规题也按世界等权。分母没有排除失败初始化。

| 训练方式 | 常规正确率 | 低频正确率 | 换分部双对 | 换物品双对 | 两种双对的均值 |
|---|---:|---:|---:|---:|---:|
| J | 30.00% | 30.13% | 5.72% | 0.68% | 3.20% |
| Rec | 96.05% | 95.99% | 93.92% | 92.13% | 93.02% |
| Ask | 24.74% | 24.64% | 1.16% | 0.62% | 0.89% |
| Both | 74.89% | 74.95% | 66.95% | 67.02% | 66.99% |
| Late | 25.07% | 25.03% | 1.32% | 0.81% | 1.06% |
| Filler | 24.34% | 24.47% | 0.24% | 0.22% | 0.23% |
| Novel | 81.26% | 81.20% | 75.13% | 75.12% | 75.12% |

[各世界、早期和末期](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/bind_read.csv) · [初始与测试哈希](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/bind_matching.csv) · [计数和判断](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/bind_check.json)

H15 的原主比较 Both 减 J 为 +63.79 个百分点，10/12 正，区间 [27.62，97.07]。但 Both 只有 8/12 个世界常规和低频同时答对至少 70%。低于所需的 10 个。H16 相对第三轮再限制和限固定词分别高 65.92、66.75 点，前者仅 9/12 同向。H17 的未练版本和普通版只有 7/12 个世界共同达标。三项均不通过。Rec 的双对最高，11/12 世界两种正确率过线。其提问端能接触全部前文，不能把 Both 的失败算作更强证据。Rec 是在七臂中看见的线索。[新世界复核 E15](../E15_record_scope/protocol.md)

同一份 Both 权重，测试时只留下记录限制，双对均值为 0.19%。只留下提问限制为 1.07%，都拿走为 0.18%。这与从第一步就按 Rec 训练得到 93.02% 有本质区别。先训练哪个模型，决定了它适应哪种输入。[同权重观察](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/bind_withdrawal.csv)

## 4. 末词何时收到改变

[pt-an1aw773](/data/250010109/MoE_Router/experiments/1216_condition_loop/e13/swap/release/r01/certificate.json) 未训练。重放四个开发、十二个确认模型。每个固定为 Both。让最后一个词只在指定轮次收到另一份前文，保留该词自己的状态。余下各轮照常运行。下表看最后实际答出新口令的比例。单轮列仅在这一轮引入改变。最后一列每轮都引入。

| 前文哪里变了 | 一 | 二 | 三 | 四 | 四轮都换 |
|---|---:|---:|---:|---:|---:|
| 改所问分部 | 74.9% | 8.3% | 8.2% | 8.3% | 74.9% |
| 改所问物品 | 74.9% | 8.2% | 8.2% | 8.2% | 74.9% |
| 调换记录口令，两种换法平均 | 8.20% | 67.21% | 13.87% | 8.37% | 约 74.9% |

H18 第二轮减第四轮为 +58.84 个百分点。9/12 世界为正，8/12 通过原表和两种自然改表的能力要求，未通过。五种改变 × 十六种轮次组合都在全量题复算。原始和全换端点逐项复原，全部首选一致。[端点](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/bind_endpoints.csv) · [单轮、拿走一轮和各组合边际](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/bind_round_contributions.csv) · [原始组合](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/bind_rounds.csv)

## 5. 读到的究竟是什么

世界 82201 第一表问题 0 问 Elm 的戒指，答案 silver。把四行的分部互换，答案变 purple。另一张表只在每个分部内按物品互换口令，答案变 white。若第二轮拿第一张改表的 K 和第二张改表的 V，新的正确答案应为 Birch 的锤子口令 brown。首选确实是 brown。同一题同轴互换物品时，本应抵消回 silver，实际报 white。不能只用第一种成功举例。[原表和每种实际回答](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/table_e13.json)

对每个自然改表先完整前向。抽取第 2 轮传给末词的四个口令位置。只换 K，表示改变匹配时看到的线索。只换 V，表示保留原匹配权重，替换被加权的内容。后两轮接收原前文。H24 改变记录条件时，换 K 相对换 V 的答案命中率高 52.21 点，8/12 同向。H25 只换口令时，换 V 相对换 K 高 59.03 点，9/12 同向。H26 两种异轴命中率 62.99% 与 58.64%，均值 60.82%。分别与三个单项对照的最强者比较，平均高 52.03 点，8/12 同向。同轴抵消率 68.24%。均未通过。8/12 世界通过全部自然换表资格。

八类自然换表共 786,432 次问题级检查，有 544 次换后表与训练表重复。保留全部。全部原有单路重放共 393,216 次，首选没有差异。[各答案占比](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/bind_crossed.csv) · [复原与资格](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/bind_crossed_checks.csv) · [事前判据](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/crossed_check.json)

## 6. 常规题给出的操作能用于少见组合吗

每世界 64 张保留表、1,024 问。独立常规表估计“换分部、物品不动”和“换物品、分部不动”。每个分部用相同 12 个常规物品平均，每个物品用相同 6 个常规分部平均。得到的变化不含当前问题的口令。放进末词后，把剩余轮次跑完。和 16 次等长随机改动比。另看两个变化相加是否比仅移入任一项更容易命中对角格。

| 模型 | 首轮换分部相对随机 | 首轮换物品相对随机 | 首轮双改相对最强单项或随机 | 双改的相对随机收益，首轮减第三轮 | 资格 |
|---|---:|---:|---:|---:|---:|
| Both | +65.74 | +66.48 | +65.66 | +65.93 | 8/12 |
| Rec | +94.49 | +91.43 | +91.37 | +95.41 | 11/12 |

单位为百分点。Both 的 H31–33 均未过资格线。Rec 四差在 12 个世界全部同向，按相同门槛均满足，但协议列为补充，不能追认为主检验。Rec 双改的绝对命中率第一轮后 95.73%，第三轮后 0.02%。第三轮此时若直接给同表新题的整体状态，仍可达到约 96%。因此可变的是“常规题平均操作能否直接沿用”，不能推成“第三轮已无条件信息”。[原始比例](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/shared_shared.csv) · [四差](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/shared_effects.csv) · [状态恢复](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/shared_restored.csv)

## 7. 语序、位置与何时可以停下

1. Both 原题双对 67.03%。只给记录换序为 66.92%。只给提问换序，仍指向旧位置为 0.23%，按条件词重新定位为 11.84%。两处都改后重新定位为 10.46%。这和用其他自然句型重新训练不同。H34、H35 都没有通过。[读数](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/syntax_read.csv) · [判定](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/syntax_check.json)
2. 保留改写问题。只把第一轮 K 用到的两个位置编码改回旧值，分给物品的注意力权重与原题相同，双对率 10.86%。只把 V 改回旧值，注意力权重与改写时相同，双对率 67.07%。若两词使用旧位置的平均编码，双对率 66.99%。去掉位置项则为 55.63%。H36、H37 不过能力门槛，H37 方向也与预测相反。Novel 分别有相似的描述结果。[逐项结果](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/location_read.csv) · [差值和有效世界数](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/location_effects.csv)
3. [继续计算的代价](late_read.md)。Rec 直接在第二轮末报词为 78.92%，第四轮末为 95.99%。有提升的世界只占 6/12。撤去后两轮末词注意力写入为 78.96%，撤去后两次末词前馈为 95.01%。H38、H39 均未通过。第三轮先按分部筛选，复算第四轮的最终口令，Both 和 Rec 相对逐行筛选分别仅高 0.013 和 0.020 个百分点。[各处理](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/late_read.csv) · [配对差](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/late_effects.csv)

位置和词类由人工给出。读数来自定长、单头、合成任务。普通训练、指定首轮可见词、训练完临时替换，以及直接停止计算是四种不同改变。上述结果都没有比较真实模型的数据效率。
