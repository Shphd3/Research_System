# 12.15　同一张表要换一种读法时，按预测功能分开 QK 能保住长尾更新吗？

[问题 12](../anchor_cn.md) · [上一步](12_14_unet_moe_anchor.md) · [运行、输入与判据](../../../explore/1217_unet_moe/qk_interference.md)

[真实语言整网继续训练，E1 起](../../../explore/1217_unet_moe/real_end_to_end.md)

[E33 起，表示拆分与分发](../../../explore/1217_unet_moe/real_end_to_end.md#e33)

[E37 起，分开组别与内容的门控学习](../../../explore/1217_unet_moe/real_end_to_end.md#e37)

## 1. Problem Definition

研究者要求回到 Common 和 Long Tail 的更新干扰。已有理论使用理想分组和预先选好的步长。新问题是，在同样的样本和常规知识保护要求下，按检索功能分开 QK 能否比充分调步长的共享模型更早学会并保持稀有读法。由结果决定要不要让模型自主学习这组分工。具体模型、尺度和判据为 AI_PROPOSAL。

## 2. Physical Priors

每张表给出两个地点的两件物品。例题里，Birch 的钢笔是银色，Elm 的钢笔是红色，两地的钟分别是灰色和紫色。Field 是 Elm 的别名。问 Field 的钢笔时，常规搭配读红色。某类稀有搭配应读另一地的钢笔，答案改为银色。换一张表，物品和颜色都会变。学会了这种读法，应当能跟着新表选中相应的行。

在同一组匹配权重上，常规训练可能重新强化原来的读法，也可能帮助识别地点。只保护稀有参数会同时挡住一部分帮助。另一种解释是共享模型只缺一套能给不同更新分别定步长的优化器。

## 3. Falsifiable Hypotheses

**H1** 在常规质量相同时，按正确功能独立更新 QK 会更早持续掌握三类稀有检索。

若按功能调整 Adam 步长但只用一套 QK 就能追平，则该任务不支持必须拆开前向。

**H2** 继续只练常规题时，隔离 QK 能让稀有题少退步。

若固定混合期末状态，停掉常规 QK 写入仍不减少稀有损伤，就放弃将这种损伤归给该路径。

**H3** 只靠先前可见词和下一词监督，门控能将需要相同证据关系的搭配送到同一套 QK。

若换成其他检索规则的门不影响换表后的准确率，就没有证据说门实际承担了分工。

## 4. Mathematical Model

给定前缀 \(x\)，记第 \(j\) 行的地址特征为 \(b_j\)，其颜色为 \(v_j\)。提示组合调节这次问题的表示 \(t(x)\)。专家 \(e\) 独立学习查询和键矩阵。单条路径的计算为

\[
s_{ej}=\langle t(x)Q_e,b_jK_e\rangle/\sqrt d,\quad
\alpha_e=\mathrm{softmax}_j(s_e),\quad
p_e=\mathrm{softmax}_{颜色}\bigl(\sum_j\alpha_{ej}V[v_j]\bigr).
\]

每条路径内四行只竞争一次。V 对所有功能共用。控制模型的字段范围由人给定，别名到地点的对应让模型学习。共享模型也拥有随提示改变匹配符号的能力。不同功能可以通过同一非线性查询输入解题。

设 \(R_e\) 为新表上的条件交叉熵减去出题分布的熵。首要读数是常规损失始终在限额内，三种稀有功能同时达到精度要求并维持指定检查次数的首个确认位置。保留未达标者。复习前后的 \(R_e\) 变化和原先答对后错答的比例分别报告。

## 5. Computational Realization

用 E15 真实保存的题表。生成器知道哪个匿名搭配要求换地点、换物品或两者都换。每次训练只给一个随机生成的答案。每个单词都会出现在所有规则里，另外留出从未训练的搭配。

先让所有方法学会同一常规任务。一个模型使用共享权重和共享一阶、二阶矩。另一个仅在训练时知道理想分组。它给各组保留各自的 Adam 状态，求出的参数位移相加后仍写入同一套 QK。理想分离模型将四套 QK 初始化为同一常规模型，只更新本次所属的组。错配模型保留常规路径，打乱三类稀有规则与专家的对应。

随后撤掉分组信息。可学门只看前缀，按各路对下一词的预测效果学习。单路硬选和多路概率混合分开评估。完整序列模型还要和每层全局因果注意力、Top-2 FFN 专家的逐层 MoE 比较。分清人工指出字段的代价、参数总量、训练时执行路径和推理成本。

**历史分歧能否用于选择训练信号。** [Mean Teacher](https://arxiv.org/abs/1703.01780) 在图像半监督任务上用权重均值产生一致性目标。它提供了不存逐题预测的参照办法，没有保证专家编号在训练时保留相同功能。Q63 仅借用权重平滑，用算术平均。174408 是盲目恢复旧分派有害的反例。[合并模型的路由漂移干预](https://arxiv.org/pdf/2609.32821) 在不同的模型合并情形中发现，恢复原路由能否改善似然难以仅靠分歧预测。因此 Q64 用分歧提出问题，不把旧门当成真值。新监督仍来自当前答案。

[同位置等容量路线替换](https://arxiv.org/pdf/2605.07260) 在冻结语言模型上，用已揭晓的真实答案检验候选路线。它支持分开测量专家是否可用、门能否识别。它不能直接给出下一次选谁。[未来专家预测](https://arxiv.org/pdf/2612.13265) 预测的是原模型会调用谁，目标与“哪位专家能带来更低损失”不同。F11 只允许用更早位置的答案推荐，在换人位置完全相同的条件下评估；当前正确答案只用于评估。

**在 Loop 里验证上一轮公共输出能否分发下一轮计算。** [E168L](../../../explore/1221_loop_gate/log.md#e168l) 直接检验 1218 主讨论 26:31 的命题。旧 09 向 Router 额外输入同轮历史读取，两个种子的稀有词结果异号。此处只将候选打分需要的跨轮信号改成同位共享专家实际写出的向量。维持完整骨干路径、候选、重加权和候选预算。实际结果仍须和更简单的门比较。

- [LoopMoE](https://arxiv.org/abs/2606.04438) 用循环编号和当前隐状态调制计算。[LOOM](https://arxiv.org/abs/2610.01153) 用逐轮路由和残差缓解重复选择。本项目的模型本就每轮独立打分。选择更多不同的专家不能代替下一词损失，重复调用也可能有用。
- [GMoE](https://aclanthology.org/2026.acl-long.2065/) 在共享专家池上递归传播路由分数。[HERO-MoE](https://arxiv.org/abs/2609.32581) 把前层分布作为路由先验。[跨层轨迹研究](https://arxiv.org/abs/2609.17940) 发现多层历史能更好预测原门。保留当前和上一轮路由信号作强对照。复现原门的决定不足以说明应当这样选。
- [UniF-MoE](https://arxiv.org/abs/2608.10392) 按共享需求选择通道块，再调节剩余专家数，在 DomainBed 和 GLUE 验证。单凭先共享再分发没有独立创新性。这里固定人数，检验同一共享算子因输入而异的输出，能否预告下一轮具体候选的相对效用。
- [Coherent Overlap](https://arxiv.org/abs/2607.28308) 的几何重叠和实际预测收益可同时存在。[HOPE](https://arxiv.org/abs/2609.18916) 已用高阶相互作用决定剪枝。[FDAA](https://arxiv.org/abs/2608.08853) 显示名单不变时单独改权重也能有收益。因此检验逐位置选择要紧跟固定槽权重反证。共现或集合本身的统计关系不承担语义或共同学习结论。

**先验等价性核查。** 共享输出给所有候选同加一项不改变排序。若给每位专家各一行线性打分，固定投影乘以查表矩阵可折成从上一轮输出到 Router 的低秩线性旁路，单独看这层参数化不能主张首创。E168L 的可区分预测是，给定已有分数、上轮专家身份和两轮输入后，保留前一轮真实共享输出与候选的对应关系，能改善独立文档上的行动选择。只给同维上轮输入或换上另一篇的共享输出就可以追平时，舍弃该解释。真实作用的边界是已有计算能否降低读出效用的成本，后续仍需单独验证更新兼容和等质量训练。

## 6. Minimal Falsification Tests

在相同起点和样本上，先比较分组 Adam 的共享模型和理想分离模型。两者的首步可按组核对，第二步起前向参数是否被其他组改动才开始不同。另核错配分组和独立学习率。学习效率、复习保持及公共损伤一起判断。若两者都无法达标，比较精度曲线并检查读表能力，暂不换算加速倍数。

## 7. Current Evidence

**逐层全量训练。** [真实端到端记录](../../../explore/1217_unet_moe/real_end_to_end.md) 已覆盖共享、连续和离散分工。四答补上整段梯度后，四个起点首见均输标准。低秩 K 硬门四次输连续。给查询修正的门加入上一层实际 FFN 搭配，换新文段后相对标准四次均未改善。E9 能识别重复类别，E10 限制写入也改变了梯度。都未带来首见优势。E12 的源 V 降低重复损失，同时损伤未见候选间的选词。E13 排除预训练 Q 的主方向不及同维随机。E14d 延长至 419 万个混训目标，硬门在组内选词上仍基本与标准持平。接下来将改变学习目标的收益与限制注意力重排范围的收益分开检验。E5 的证据单列。仅改复习目标即可将标准的首见回升 .640 压到 .030 nat，原先所谓遗忘主要来自整类概率偏移。

**12 月 19 日，E28–E31。** [真实语言的步长、监督、分发对照](../../../explore/1217_unet_moe/real_end_to_end.md) 已分开三种作用。提高输入更新幅度有广泛收益，首见的主要改善来自额外组内目标。同一层首位专家的输出用于加权有微弱收益，换搭档的独立贡献尚不清楚。条件化 Q 对复用旧搭配有稳定价值，新搭配四次退步。还不能支持按功能分开更新的主张。接下来要测已有专家输出能否预告替换第二位专家的实际增益。

**12 月 19 日，E32。** [一次前向能否学会选搭档](../../../explore/1217_unet_moe/real_end_to_end.md#e32-results) 已验证真实稀疏训练和前缀推理。无需替代损失。固定混合系数恢复搭档，首见增损的文段区间仍跨零。只读首位输出未超过读输入。三层真实稀疏门在 7.68% 的位置换人，首见和联合达标没有节省数据，缓存解码更慢。此次不支持放大同层串行门，功能簇、先修依赖及更新隔离仍未决。下一判别应分开搭档选择与第二槽权重。

**12 月 19 日，E33–36。** [四轮表征拆分、选人及复现门](../../../explore/1217_unet_moe/real_end_to_end.md#e36-results)。一个真实文本开发起点，18 组新续训与同一稀疏对照均在 512 步共同确认。分开旧状态与新读出略利首见，但常用和保持退步。复现门的整体改善在只调权时大部分仍在。旧搭配的收益无法外推到低频首见。末步分解提示应分开估计低频组概率与组内选词。组内选词、独立专家和跨文档迁移均未立住。保留原生 Top-2，不放大本组候选。

**12 月 19 日，E37–49。** [预设判据、更新与失败边界](../../../explore/1217_unet_moe/real_end_to_end.md#e45-results) · [独立说明](../../../../../../daily_research_reports/1219/moe_router/index.html#e48)。等监督、等步长和真实稀疏分发下，逐头门按语境调节历史后继证据。E47 比同样减半的常数门首见 −.00510。E48 含左邻的版本相对标准逐层 MoE 首见 −.01006、重复 −.16091。实际四项同时对齐，4/12 项提前持续确认，覆盖 3/4 起点。E49 首见差异在两模型都关门后仍在。限制为检索规则指定、首见复习多退、未证明自发语义簇或 FFN 换人有益。

**1218 阶段判断，由 AI 提出。** [受控证据](../../../explore/1217_unet_moe/qk_interference.md)中，Q69 预设的单读和等额筛选的四答都未过。Q72 预锁旧强档四答，在 160 个新世界持续达标 138.68 批，调优连续 K 200.93，调优单读 165.83。计入预热和提示监督分别少 6.42%、2.91%。对单读矩阵乘加更多。去保护复习转错 2 → 474。试答有助于找对分工，保护有助于保住学到的读法。未证明早停、末态更好或端到端逐层 MoE 优势。Q73 中公共注意力和普通共现都能提取两种匹配。Q74a 给门答案仍常学不会双改，Q74n 优先解除旧匹配偏好。

[真实迁移及联动判断](../../../explore/1217_unet_moe/v06_transfer.md)中，V18 历史证据调制相对普通查询调制，低频混训末改善 .00382，复习末反劣 .02284。U14/U15 只保护四项权重仍未赢原调制。F15 四个冻结模型改派原生第二位 FFN 专家，低频降 .000715 nat，整体降 .000209。只留不同输入词，整体区间跨零。复习保护与跨词迁移未解决。

[前一轮固定字段实验](../../../experiments/08_common_tail_attention_overlap/E07_natural_bridge/summary.md)中，共享 QK 先慢后快后，理想分离的中位优势缩到 1.11 倍。[分开或合并更新的负结果](../../../experiments/12_attention_update_allocation/E01_attention_update/summary.md)提示，冻结一条干扰路径也可能损掉有益迁移。[之前学出的路由](../../../explore/1216_learned_router/log.md)支持用预测结果组织专家。那里分工的主要是颜色改写，未检验在多个位置中找出正确的行。

## 8. Claim Boundary And Next Decision

即使理想路由胜出，模型如何获得该分组仍需单独训练。若主效应只在已教搭配出现，结论限于记住已有搭配的读法。若与充分调参的共享模型打平，优先保留更简单的更新。不能由合成读表推广到自然语料。研究者保留科学判断。

## 9. 表征能否预告更新关系

[统一研究记录与旧反例](../../../explore/1217_unet_moe/representation_transfer.md) · [更新与路由实验](../../../explore/1217_unet_moe/qk_interference.md)

研究者于 12 月 17 日将 SAE 和训练统一到本问题下。四行读表检验按预测功能修正共享匹配。U-Net 的浅层细节和深层上下文提供现实接口。AI 提案如下。

**H4** 在独立文档上估计的功能相似度能比词频、隐藏层和路由分数更好预测一次 QK 更新会帮助谁。

若换文档、控制激活与词元身份后不再改进，排除其对这次更新决策的额外作用。

**H5** 提前学习相关公共关系能让同一稀有组合用更少例子持续达标。

若等量无关预热或只匹配初始能力也有相同效果，撤回特定学习依赖。相关性与冻结后换专家的效果分别记录。

采用相同起点的最简单连续条件模型和标准逐层 MoE 对照。仅当路由在留出训练的学习与复习上获得净收益，才考虑把表征分析得到的关系用于派发或参数隔离。

[独立世界验证 C1 与判据](../../../explore/1217_unet_moe/v5_confirm.md)。先确认有无同质量学习收益，再分别裁定保持、算法成本和自然语言迁移。

[第二轮新世界验证 C2](../../../explore/1217_unet_moe/v5_second_confirmation.md)。比较同率写入保护和共享匹配，并用冻结的选源预测器复查门的增量收益。

[真实语言四路预测与门的独立贡献](../../../explore/1217_unet_moe/v06_transfer.md)。对比分离、分责和保护，单列部署时的单路结果。


**12 月 19 日，FFN 选人与写入。** [E50–52 预设与实测](../../../explore/1217_unet_moe/real_end_to_end.md#e50-pre) · [汇总及边界](../../../explore/1217_unet_moe/real_end_to_end.md#e52-results) · [可切换曲线](../../../../../../daily_research_reports/1219/ffn_router/index.html)。在同一真实语言开发起点，16 个对照没有超过同监督与输入步长的原生 Top-2。E50 的末三点首见 −.00073，复习多退 .01075。E51 强化当前胜者首见 +.14692。E52 首位输出条件门比锁名单高 .00029。尚未证明首位输出含有可迁移的剩余需求。E48 的语境读取收益独立保留。

**12 月 19 日，历史匹配与自主分工。** [研究判据与 E53 起的实测](../../../explore/1217_unet_moe/router_matching.md#e69t-out)。[E69r](../../../explore/1217_unet_moe/router_matching.md#e69t-out) 检验扣掉不同公共成分后的增量专家与真实写入是否一致。

**12 月 19 日，训练动力学决定拆分位置。** [P1–P5 目标与统一证据](../../../explore/1217_unet_moe/functional_dynamics.md#plan) · [旧 T2/T3/T7 的文档身份更正](../../../explore/1217_unet_moe/functional_dynamics.md#overlap)。复核旧时序后，用严格保留三联评估文档的六层逐层 MoE 检验层、模块与阶段的可迁移性。

**E71–E78，何时值得拆开同类词的匹配更新。** [第 5 层的后期冲突](../../../explore/1217_unet_moe/functional_dynamics.md#e71-out) · [频率与选择分解](../../../explore/1217_unet_moe/functional_dynamics.md#e73-out) · [同词与跨初始化边界](../../../explore/1217_unet_moe/functional_dynamics.md#e74-audit)。同一个输入与答案，语境会改变哪些批更新能帮它。V 和 FFN 的原始正效应及全网互助须扣除频率组概率再解释。只用连续偏好选择干预位置，保留高频与低频的更新关系，暂不把低频样本分成互斥的终身簇。[整头调速](../../../explore/1217_unet_moe/functional_dynamics.md#e75-out) 收益不足。[E76](../../../explore/1217_unet_moe/functional_dynamics.md#e76-out) 的历史门让旧搭配明显改善，查询侧偏好却伤害首见与新搭配。[E77](../../../explore/1217_unet_moe/functional_dynamics.md#e77) 比较学习反馈，[E78](../../../explore/1217_unet_moe/functional_dynamics.md#e78) 直接检验来源方的分配。主判断只按真实语言的实际降损、保持和成本推进。

**单侧增量。** [E79](../../../explore/1217_unet_moe/functional_dynamics.md#e79) 将匹配中的查询与被查来源、内容传递各自训练，判断旧搭配与新搭配的分歧属于哪一侧。以同侧共享计算为对照。

**补齐优化解释。** [E80](../../../explore/1217_unet_moe/functional_dynamics.md#e80) 在架构内分别检查输入全表、低频行与原步长，避免将共享计算能获得的进展归给门。

**同负载的共同学习。** [E81](../../../explore/1217_unet_moe/functional_dynamics.md#e81) 把前向门与 Q 写入分开，以不同半批的更新相容性检验分组准则。

**剩余预测的可操作定义。** [E82](../../../explore/1217_unet_moe/functional_dynamics.md#e82) 用模型概率和固定频率分别定义额外训练的候选词，控制相同学习率与训练信号后的 Q 门归因。

**E83a。** [FFN 上同属低频是否足以解释正迁移](../../../explore/1217_unet_moe/functional_dynamics.md#e83a)。

**E83b。** [把低频整组的概率调节定位到 FFN 写入](../../../explore/1217_unet_moe/functional_dynamics.md#e83b)。

**E84。** [同一条件选词监督下归因到骨干或 Q 分配](../../../explore/1217_unet_moe/functional_dynamics.md#e84)。

**E82r。** [混训和高频复习的错误是否同源](../../../explore/1217_unet_moe/functional_dynamics.md#e82r)。

**E85a。** [模型自己的词表能否识别频率组](../../../explore/1217_unet_moe/functional_dynamics.md#e85a)。

**E86。** [在真实逐层模型中用预测组别引导第 5 层 FFN 门的训练](../../../explore/1217_unet_moe/functional_dynamics.md#e86)。

**E87。** [同词频移动证据，辨别 Q 分配的依赖](../../../explore/1217_unet_moe/functional_dynamics.md#e87)。

**E88。** [换来源后，功能偏好还能跨初始化保持吗](../../../explore/1217_unet_moe/functional_dynamics.md#e88)。

**E89。** [只改变低频组选词的额外梯度写入位置](../../../explore/1217_unet_moe/functional_dynamics.md#e89)。

**E90。** [前缀能否识别换来源后的更新偏好](../../../explore/1217_unet_moe/functional_dynamics.md#e90)。

**E91。** [已见新搭配究竟输在哪一步](../../../explore/1217_unet_moe/functional_dynamics.md#e91)。

**E92。** [跨来源偏好和真实旧搭配收益能否越过词片边界](../../../explore/1217_unet_moe/functional_dynamics.md#e92)。

**E93。** [缺少匹配时能否有条件地复用公共 Q](../../../explore/1217_unet_moe/functional_dynamics.md#e93)。

**E93x。** [固定平均强度，条件门是否还有收益](../../../explore/1217_unet_moe/functional_dynamics.md#e93x)。

**E94。** [共享方向和细节采用不同的专家更新速度](../../../explore/1217_unet_moe/functional_dynamics.md#e94)。

**E95。** [查询冲突能否通过带符号的共用修正转化为互助](../../../explore/1217_unet_moe/functional_dynamics.md#e95)。

**E96。** [首见代理与跨文档低频搭配的交叉检查](../../../explore/1217_unet_moe/functional_dynamics.md#e96)。

**E97。** [给逐层原生和 E48、E59 同样的 FFN 分速](../../../explore/1217_unet_moe/functional_dynamics.md#e97)。

**E99。** [先共享再按功能复制 QK，隔离时机、层和分发](../../../explore/1217_unet_moe/functional_dynamics.md#e99)。

**E100。** [用过去训练过的文档识别层内功能分化与跨组干扰](../../../explore/1217_unet_moe/functional_dynamics.md#e100)。

**E99c。** [候选类别先验可以解释多少整体提升](../../../explore/1217_unet_moe/functional_dynamics.md#e99c)。

**E100m。** [用相同可匹配机会和不同组大小判断在线信号](../../../explore/1217_unet_moe/functional_dynamics.md#e100m)。

**E101。** [只让稳定分化的头独立写入](../../../explore/1217_unet_moe/functional_dynamics.md#e101)。

**E101d。** [排除同写路径的数值差](../../../explore/1217_unet_moe/functional_dynamics.md#e101d)。

**E102。** [跨文档、同词频的新关联对调](../../../explore/1217_unet_moe/functional_dynamics.md#e102)。

**E102b。** [随机代号续训、复习和跨文档配对检验](../../../explore/1217_unet_moe/functional_dynamics.md#e102b)。

**E103。** [保留共享 Q，按实际功能冲突开启少量增量](../../../explore/1217_unet_moe/functional_dynamics.md#e103)。

**E104。** [晚期只对确认冲突的头做等量分化](../../../explore/1217_unet_moe/functional_dynamics.md#e104)。

**E103b。** [换种子核验概率与组内选词的反向变化](../../../explore/1217_unet_moe/functional_dynamics.md#e103b)。

**E105。** [控制同头写入幅度，改变上下文差异的权重](../../../explore/1217_unet_moe/functional_dynamics.md#e105)。

**E106。** [从瞬时梯度冲突转到长期实际保留和可挽回损失](../../../explore/1217_unet_moe/functional_dynamics.md#e106)。

**E107。** [恢复八轮后的状态，核对与原时序是否相同](../../../explore/1217_unet_moe/functional_dynamics.md#e107)。

**E108。** [不同监督下的配对保留和公共恢复](../../../explore/1217_unet_moe/functional_dynamics.md#e108)。

**E109。** [参数保留、预测保留与反向移植](../../../explore/1217_unet_moe/functional_dynamics.md#e109)。

**E110。** [同步写入的梯度、有效更新与后续保留](../../../explore/1217_unet_moe/functional_dynamics.md#e110)。

**E111。** [保留一次增量能否改善远期预测](../../../explore/1217_unet_moe/functional_dynamics.md#e111)。

**E112。** [真实标签的边际对照与分步增量保护](../../../explore/1217_unet_moe/functional_dynamics.md#e112)。

**E113。** [同一真实答案的跨文档语境迁移](../../../explore/1217_unet_moe/functional_dynamics.md#e113)。

**E114。** [写入的方向、公共漂移与重加对照](../../../explore/1217_unet_moe/functional_dynamics.md#e114)。

**E115。** [真实低曝光搭配和末词线索](../../../explore/1217_unet_moe/functional_dynamics.md#e115)。

**E116。** [频率方向与一个常数](../../../explore/1217_unet_moe/functional_dynamics.md#e116)。

**E118。** [自然搭配的跨篇迁移部位](../../../explore/1217_unet_moe/functional_dynamics.md#e118)。

**E121。** [第五层 SAE 与跨篇学习保持](../../../explore/1217_unet_moe/functional_dynamics.md#e121)。

**E117。** [N11a 偏好簇与跨文档更新](../../../explore/1217_unet_moe/functional_dynamics.md#e117)。

**E122。** [独立写入指派验证跨篇预测](../../../explore/1217_unet_moe/functional_dynamics.md#e122)。

**E119。** [训练中分开保护共同方向与条件增量](../../../explore/1217_unet_moe/functional_dynamics.md#e119)。

**E123。** [哪处参数承载了可预报的迁移](../../../explore/1217_unet_moe/functional_dynamics.md#e123)。

**E117b。** [同专家偏好能否指示真实更新相容](../../../explore/1217_unet_moe/functional_dynamics.md#e117b)。

**E117c。** [验证偏好和共同更新是否跨模型一致](../../../explore/1217_unet_moe/functional_dynamics.md#e117c)。

**E120。** [固定末词后的语境更新](../../../explore/1217_unet_moe/functional_dynamics.md#e120)。

**E124。** [普通流上的条件更新保护与强基线](../../../explore/1217_unet_moe/functional_dynamics.md#e124)。

**E117d。** [试答偏好有无独立增量](../../../explore/1217_unet_moe/functional_dynamics.md#e117d)。

**E125a。** [消除评估时的门翻转](../../../explore/1217_unet_moe/functional_dynamics.md#e125a)。

**E126。** [在固定末词的自然搭配上解耦 Attention 读取与写入](../../../explore/1217_unet_moe/functional_dynamics.md#e126)。

**E125。** [原生 Top-2 同一选择分别调节前向贡献或 W2 写入](../../../explore/1217_unet_moe/functional_dynamics.md#e125)。

**E128。** [用别篇的即时收益预报本篇长期共同学习](../../../explore/1217_unet_moe/functional_dynamics.md#e128)。

**E127。** [分开控制 FFN 第一投影写入与专家分发](../../../explore/1217_unet_moe/functional_dynamics.md#e127)。

**E129。** [在真实连续预训练中区分方向、倍率和共享二阶矩的价值](../../../explore/1217_unet_moe/functional_dynamics.md#e129)。

**E130。** [按训练中真实相邻组合曝光给自然预训练计分](../../../explore/1217_unet_moe/functional_dynamics.md#e130)。

**E130b。** [把每个搭配在续训中实际第一次曝光的时间纳入证伪](../../../explore/1217_unet_moe/functional_dynamics.md#e130b)。

**E129-data。** [撤销未使用的原备用流，复验只用扩展训练段](../../../explore/1217_unet_moe/functional_dynamics.md#e129-data)。

**E131。** [同一残差坐标的跨专家学习尺度是否有实际收益](../../../explore/1217_unet_moe/functional_dynamics.md#e131)。

**E132。** [把新写入与后续保留分开干预](../../../explore/1217_unet_moe/functional_dynamics.md#e132)。

**E133。** [匹配调参预算后，延长历史能否超过共享标尺](../../../explore/1217_unet_moe/functional_dynamics.md#e133)。

**E134。** [用已完成批次的预测残差指导分发与写入](../../../explore/1217_unet_moe/functional_dynamics.md#e134)。

**E135。** [用真实分叉检验历史修正的跨篇收益](../../../explore/1217_unet_moe/functional_dynamics.md#e135)。

**E136。** [真实写入中可用的单次学习反馈](../../../explore/1217_unet_moe/functional_dynamics.md#e136)。

**E137。** [同一 QK 读取由前缀选择 O 写回方向](../../../explore/1217_unet_moe/functional_dynamics.md#e137)。

**E138。** [给定已选择的两位专家，用最近真实写入反馈决定下一次合学](../../../explore/1217_unet_moe/functional_dynamics.md#e138)。

**E139。** [同位反馈能否区分真实共学与任意词的残留扰动](../../../explore/1217_unet_moe/functional_dynamics.md#e139)。

**E141。** [跨文档学习真实反馈是否比只借相似性可靠](../../../explore/1217_unet_moe/functional_dynamics.md#e141)。

**E140。** [让两位已选专家响应决定保留多少差异](../../../explore/1217_unet_moe/functional_dynamics.md#e140)。

**E142。** [前缀已兑现的专家方向是否帮助下层 Attention 或选人](../../../explore/1217_unet_moe/functional_dynamics.md#e142)。

**E143。** [跨头门的早期与后期收益能否随部署开关消失](../../../explore/1217_unet_moe/functional_dynamics.md#e143)。

**E144。** [审计零门走向不同轨迹的最早原因](../../../explore/1217_unet_moe/functional_dynamics.md#e144)。

**E145。** [公共模型学好之后再学习响应分工](../../../explore/1217_unet_moe/functional_dynamics.md#e145)。

**E146。** [后续文本能否学会选择早先的修正方向](../../../explore/1217_unet_moe/functional_dynamics.md#e146)。

<a id="r1220"></a>
### 12 月 20 日重新授权。已有知识能指引新更新落在哪吗？

保留以上假设的原编号及裁决。[本轮 H1–H5 和资源边界](../../../explore/1217_unet_moe/relation_updates.md#r1220)单独编号。先问固定问题与答案时，改变缺失关系是否足以改变最佳学习位置。若没有可利用的交互，优先采用简单共享。另行[收尾未裁决的 E146](../../../explore/1217_unet_moe/relation_updates.md#e146r)并与真实逐层 MoE 比较。

[E148 共享逐层 MoE 对照的调参空间](../../../explore/1217_unet_moe/relation_updates.md#e148)。

[E147 固定题目轮换训练经历](../../../explore/1217_unet_moe/relation_updates.md#e147)。

[E147c 控制组合关系的学习顺序](../../../explore/1217_unet_moe/relation_updates.md#e147c)。

[E149 比较局部值和上下文读数的门](../../../explore/1217_unet_moe/relation_updates.md#e149)。

[E150 缺失什么和写在哪里的交互](../../../explore/1217_unet_moe/relation_updates.md#e150)。

[E152 整头门在 B 流复验](../../../explore/1217_unet_moe/relation_updates.md#e152)。

[E151 各类相似和真实更新的折外对照](../../../explore/1217_unet_moe/relation_updates.md#e151)。

[E153 读者与信息来源](../../../explore/1217_unet_moe/relation_updates.md#e153)。

[E154 换训练段和开发集，固定质量测量](../../../explore/1217_unet_moe/relation_updates.md#e154)。

[E155 FFN 分发与总量](../../../explore/1217_unet_moe/relation_updates.md#e155)。

[E157 对换答案与新世界](../../../explore/1217_unet_moe/relation_updates.md#e157)。

[E156 等额步长调优](../../../explore/1217_unet_moe/relation_updates.md#e156)。

[E158　相同写入与跨文档搭配保持](../../../explore/1217_unet_moe/relation_updates.md#e158)。

[E159　用读取内容与当前 V 的配合调制写回](../../../explore/1217_unet_moe/relation_updates.md#e159)。

[E160　固定前向检验写入抑制和裁剪](../../../explore/1217_unet_moe/relation_updates.md#e160)。

<a id="ga_1220"></a>
### 本轮强基线与主张边界

12 月 20 日 18:28，研究者明确把 E149/E154 的整头读出归入已有 Gated Attention。H5 的必胜对照改为**真实逐层 Top-2 MoE + 调优 Gated Attention**，同时保留原生调优、头 β₂=.999 与新组件的直接简单替代。普通门变体到此收束。后续方法先核最近先例、函数和更新等价性，写出不同的预测及否证方式，再开始训练。聚焦已有 Common 怎样改变增量知识的学习、参数写在哪里以及哪些实例应该共享写入。参见 [等价性、成本及判据](../../../explore/1217_unet_moe/relation_updates.md#ga_1220)。

[E161　新人物与地点先验](../../../explore/1217_unet_moe/relation_updates.md#e161)。

[E162　复用逐层 FFN 分工干预同层 Attention 写入](../../../explore/1217_unet_moe/relation_updates.md#e162)。

[E163　以历史读取相对本地内容的贡献分配 Q 和 O 写入](../../../explore/1217_unet_moe/relation_updates.md#e163)。

[E164　保留完整专家，拆出读入证据的写入路径](../../../explore/1217_unet_moe/relation_updates.md#e164)。

[E165　实际撤销参数及其 Adam 写入，检验跨文档收益及其可预测性](../../../explore/1217_unet_moe/relation_updates.md#e165)。

[E166　把常见接法和剩余选择的梯度分给主干还是输出头](../../../explore/1217_unet_moe/relation_updates.md#e166)。

[暂停于 E165 结果和 E166 代码验收。未启动 E166 预检或训练](../../../explore/1217_unet_moe/relation_updates.md#pause166)。

<a id="loopgate21"></a>
## 12 月 21 日　在 Loop 里决定下一次计算

[新授权、组会回顾与执行](../../../explore/1221_loop_gate/log.md#e167) · [读取依据](../../../explore/1221_when/log.md)。星宇要求在 Loop 原模型上研究专家门，仅用双卡 5090 Spot。先检验旧知识和刚完成的变换能否改善后续计算分配。固定等开销对照追平就降低该信号的优先级。保留旧 E166 暂停点，前向收益、更新迁移和等质量训练成本分别验收。

[E168 固定预算选专家](../../../explore/1221_loop_gate/log.md#e168) · [E169 顺序分发的成本与退出条件](../../../explore/1221_loop_gate/log.md#e169)。L8 减一位只对应全模型 FFN 主矩阵约 1/35。若实际收益被选择开销抵消，不能声称实现加速。

[E168L](../../../explore/1221_loop_gate/log.md#e168l) 依 1218 主讨论 26:31 的明确条件另验上一轮同位共享专家实际输出选下一轮专家。H05 的旧对照和 E168 同轮响应均不能代替。

**12 月 21 日 08:47**　[同轮门和跨轮门检查](../../../explore/1221_loop_gate/log.md#e168-done)。同轮摘要在两模型均未达到等预算收益门槛。只修跨轮门的路径核验，保留首次失败。

**12 月 21 日 08:50**　[跨轮主检验与否证边界](../../../explore/1221_loop_gate/log.md#e168l-done)。V7 预选跨轮门在留出显著劣于等预算对照，V6 无稳定收益，两组错配区间均跨零。停止本批冻结重排，未触发 E169。下一步决策取决于同预算共同训练能否形成可用的专家分工。

<a id="joint21"></a>
## 12 月 21 日　从重排已有专家转到联合训练

[新增授权与 E170 测前判据](../../../explore/1221_loop_train/log.md#e170)。复用 V7 Base 已学习的共享计算，在保持原生容量、Top-3、专家输入和 Token Mix 的条件下，比较当前输入和上一轮实际共享输出如何指导下一轮分发。先验证训练收益。随后单独判断是否需要给尚未学好的预测增大更新。共享矩阵的输出只是公共计算的候选，未将其等同于 Common。

E170a 在分卡前按研究者要求切为 E170R，后者开始真实全网配对。另在 [E170D](../../../explore/1221_loop_train/log.md#e170d) 用 V7 L8 的配对干预判断是否需要为上轮共享信号增加成本。同一步原生损失和部署开销共同裁决。

[E170D 结果](../../../explore/1221_loop_train/log.md#e170d-out) 在 L8/L9 上发现相反的共享减弱交互。上轮共享向量在当前输入之外没有提高 L8 的线性筛选收益。后续只把偏离本轮常用组合当作候选训练信号，另测真实学习效率。

[E171](../../../explore/1221_loop_train/log.md#e171) · 原生预测与推理不变，只对 L8、L9 小批中偏离常用专家组合的位置改变稀疏专家和门的写入。与错配、同程原生分别比较。

[X170](../../../explore/1221_loop_train/log.md#x170) 在 V7 的未使用文本区分新三元组、旧三元组与同答案从未见三元组。仅测低曝光条件预测，保持主判据不变。

[E170R 及 X170](../../../explore/1221_loop_train/log.md#e170r-out) 首见末两次均值 +.000200，未胜原生，步耗时多 3.6%。新搭配对照的区间跨零。下一项保留同一前向计算，独立检验训练写入。

[E172](../../../explore/1221_loop_train/log.md#e172) 在后两轮独立归一化本轮相对上轮的变化，用每个专家学到的同一批系数影响分发与输入。使用原生、同参增益、仅选择和仅加工定界。

[E171R](../../../explore/1221_loop_train/log.md#e171r-out) 写入加权比错配有利于首见，但相对原生末两点均值仅 −.000782，Common +.000556。高系数专家的 300 步实际净位移相对错配只为 .9958。不能视为已经验证加速步长。转入 [E172R](../../../explore/1221_loop_train/log.md#e172r-start) 检验本轮新增信息该给门、专家还是二者。

[X173C](../../../explore/1221_loop_train/log.md#x173c) 核查原生共享均衡偏置在同一微批不同 Loop 之间是否引入前缀对后缀的依赖。原 E172R 作业和判据不变。

[X173C](../../../explore/1221_loop_train/log.md#x173c-out) 训练模式单行换后缀，固定前缀 22/16,384 处换专家，898 处最终分数变化。单独重放共享均衡偏置逐位复现，评估模式和每轮读固定偏置时变化均为零。应将训练前向的因果有效性与训练损失收益分开验收。

[E173](../../../explore/1221_loop_train/log.md#e173) 新问题由 X173C 的实际偏置重放触发。原生当前微批内即时读写、统一只读和历史分轮读法同程比较。先验收训练前向因果性，再单独报告真实学习收益。

[X174H](../../../explore/1221_loop_train/log.md#x174home) 在 V7 原生同一父点上，先固定每位专家最常服务的一轮，续训后两次复跑分别有 98.31% 和 98.34% 调用仍落在相应轮。公共参数库与实际跨轮复用必须区分。

[X174I](../../../explore/1221_loop_train/log.md#x174i-out) 拿掉非主轮 1.635% 的稀疏调用，32.55% 位置受限，整体损失 +.128245。恢复实际第二常用轮后 +.011853，保持相同候选数错配仍 +.119812。不要将分工集中解读为可硬拆成互不借用的十组。

[X174B](../../../explore/1221_loop_train/log.md#x174b-out) 另 64 行旧训练文本上，只在末轮禁用三位主要服务其他轮的专家，首见损失上升 .036470，其中 .023132 来自组内选词。读到相同专家有价值，但是否应该共同写入仍待验证。

[X175](../../../explore/1221_loop_train/log.md#x175) X174 证实不能照分工硬删。按实际分发压缩专家矩阵读取和合并梯度，保留原生分发作同函数速度对照。

[X176](../../../explore/1221_loop_train/log.md#x176) 使用真实 Muon 动量，区分同一专家在主轮及其他轮的参数写入与前向读取，按独立后续批次判断可否迁移和加速。

[X176　主轮与跨轮的真实更新迁移](../../../explore/1221_loop_train/log.md#x176-out)。八对同起点，W2 双向隔离与加倍跨轮梯度均未通过。主轮写入反而帮助一批跨轮读取。整组首见增损的来源需要另查。

[E172R 五组 300 步](../../../explore/1221_loop_train/log.md#e172r-out)。只改选择最接近门槛，Common +.000512，首见 −.002371。联合改动首见 +.001989。未得到持续同质量的学习或效率收益。接续 [E173R](../../../explore/1221_loop_train/log.md#e173r-run)。

[X177　相同跨轮写入中的共有和条件部分](../../../explore/1221_loop_train/log.md#x177)。与更新缩小、方向错配和常量分量比较。

[X177 验收](../../../explore/1221_loop_train/log.md#x177-out) · [X178 可预测性](../../../explore/1221_loop_train/log.md#x178)。平均激活方向能指示取舍，整体去除影响 Common。先确定已有分发能否预报哪些位置受损。

[X178 离线选读](../../../explore/1221_loop_train/log.md#x178-out)。按历史编号预测写入代价的简单均值模型未过线。

[E175R　只对激活行执行](../../../explore/1221_loop_train/log.md#e175r)。用完整单 H100 的真实更新比较复用缓存和按批取行，区分实现开销与数据效率。

**X179，19:07。** [单次真实替换与门梯度](../../../explore/1221_loop_train/log.md#x179)。L9 上试验从 123 与 124 的差异给门信号。真实收益须与同曝光的随机混合和原生 Top-3 同时比较。

**12 月 21 日 19:13，X179 → E180L。** [换人比较](../../../explore/1221_loop_train/log.md#x179-out) 的一阶估计在 L9 的 4,091 个训练目标上相关 .990。训练答案可得到近似反事实，尚不知前缀是否能泛化。[四个配对的联合续训](../../../explore/1221_loop_train/log.md#e180) 分开额外曝光、偏置和门梯度。

**X181。** [跨样本门更新](../../../explore/1221_loop_train/log.md#x181) 分开保守的原生 KL 信号和对原生预测未解释部分的实际迁移。

**X181 结果。** [原生门更新代理](../../../explore/1221_loop_train/log.md#x181-out) 的连续方向在旧 V7 有弱的留出信息，但据此直接替换增损 .001225。共享输出相对错配不稳定，仍未知普通小步学习能否利用。

**19:30，X182。** [将不同深度的信息分给不同的已选专家](../../../explore/1221_loop_train/log.md#x182)，固定本轮的原始名单和平均输入。若同一方向上的专家响应一致，零点拆分梯度消失。需与共享平移及静态偏好配对。

**X182 小范围核验。** [来源分发在两轮留下 32.45% 和 32.17% 未由公共平移与调权解释的一阶输出能量](../../../explore/1221_loop_train/log.md#x182-out)。这个分母与预测质量无关。训练需要同起点共同更新专家和输入门。

**E173R 已核验。** [因果修复改善首见 .001910，同时使 Common 增损 .000815](../../../explore/1221_loop_train/log.md#e173r-out)，没有更早达到三项相同质量。后续须把与原始门的差和与固定微批读取的差分开。

**X183 待检。** [上轮共享分支计算后没有经 W₂ 直接写入的激活](../../../explore/1221_loop_train/log.md#x183)能否预报本轮替换收益。先测与同宽随机和原始输入的差，失败就不给这一支申请训练。

**E173 补测、E180 和 E182。** 延后读取偏置首见降幅的 [85.8% 在频率组概率](../../../explore/1221_loop_train/log.md#e173-supp)。[本地 E180 的前 100 步可读，完整终点未得](../../../explore/1221_loop_train/log.md#e180-interrupt)。[E182](../../../explore/1221_loop_train/log.md#e182) 只增加专家加工输入的分配，直接对比广播与个人固定偏好。

**X183 已裁定。** [共享写回矩阵核方向](../../../explore/1221_loop_train/log.md#x183-out)能量约两成，扣除已知状态后没有额外换人价值。保留 [E180R、E182R 的共同起点和独立判据](../../../explore/1221_loop_train/log.md#e180r)。

[X185 同词位、同矩阵、不同轮次的更新](../../../explore/1221_loop_train/log.md#x185)。同一计算在不同轮次的写入局部冲突，是否能说明该保护哪一轮，要用无重合的真实目标判断。

[X185 结果](../../../explore/1221_loop_train/log.md#x185-out)。末段共享 FFN 输出矩阵 54.49% 的同词位轮间局部梯度内积为负，Attention O 约 .009%。只保护共享 FFN 首见改善 .001030 且 Common 退步 .000365，不能据此普遍隔离。

[X186 对照](../../../explore/1221_loop_train/log.md#x186)。若已有表征的方向能预测负项，就优先检验按词位分发增量。若整批相加或经过 Muon 后符号改变，则局部冲突不能直接决定是否拆整轮。

[X186 结果](../../../explore/1221_loop_train/log.md#x186-out)。同一末段共享 W2 上，整批梯度 L7、L9 余弦 −.1208，L8、L9 为 +.0974。两个方向的 Muon 留一比较各四批同号。前向可见反向分量主要出现在 L7 与 L9 之间。

[E187 方案](../../../explore/1221_loop_train/log.md#e187)。把 L9 沿 L7 反向的分量交给同起点的 W2 副本。与整轮复制、固定强度和等参普通调制对比，只有胜过简单对照才支持选择性分发。

[E175R](../../../explore/1221_loop_train/log.md#e175r-out) 按实际调用取行使 297 个稳态更新配对中位耗时降 10.62%，峰值显存降 16.25%，质量门槛未连续满足。此后 Router 所有对照共用取行实现。[E180R 与 E182R](../../../explore/1221_loop_train/log.md#e180r-start) 先分别检验替换监督和给各专家分配不同输入。

- [V7 初始值读出复用，独立单卡从头配对](../../explore/1221_readout/log.md)
- [V7 初始值读出复用，单臂 10B 对齐原长训](../../explore/1222_v7reuse/log.md)

[X188](../../../explore/1221_loop_train/log.md#x188) 以同一答案在相邻两个训练区段的曝光先后，检验跨文档具体搭配的学习。区分紧邻搭配和前一个词已改变，先确认原生是否能测出，禁止把首见宽桶替代知识习得。

[E189](../../../explore/1221_loop_train/log.md#e189) 保留上一轮三位专家尚未合并的结果，等下一轮获得新信息后重配并改变本轮输入。对比合并、旧条件和仅选人。额外修正不自动等价于选人改善。

[X188](../../../explore/1221_loop_train/log.md#x188-out) 8,087 对同答案搭配，取行原生从父点学到的紧邻条件差 −.20309 nat，隔词另一组 4,478 对为 −.05208。E172 只改选人和 E173 改负载时序未见可靠的额外学习。

[X190](../../../explore/1221_loop_train/log.md#x190) 分开判断一次曝光收益存在哪里，以及哪些参数该学得更快。[E189](../../../explore/1221_loop_train/log.md#e189-check) 四种回看方式已通过六臂两步训练和断点重载。

[X191](../../../explore/1221_loop_train/log.md#x191) 保持同一前缀和答案，交换实际训练曝光。先核查两份采样器，质量筛查通过后才考虑独立语料训练。

[X192](../../../explore/1221_loop_train/log.md#x192) 只在推理时拆绑定词表，辨别一次训练的收益来自读入线索还是读出答案。

[E193](../../../explore/1221_loop_train/log.md#e193) 训练时用已有反馈区分同一位专家内的样本。验收直接梯度的归因、与调步长的区别及跨文档收益。前向门与写入门分别裁定。

[X190](../../../explore/1221_loop_train/log.md#x190-out) 紧邻配对的 −.20309 由稀疏专家和绑定词表共同承载。换中间词后只有绑定词表的贡献区间低于零，其未见一侧同时增损。门的参数变化很小，已有门如何组织写入仍需直接训练验证。

[X192](../../../explore/1221_loop_train/log.md#x192-out) 紧邻搭配收益中读出强于输入，换中间词的主判据未过。两侧拆开后专家在已见侧仍有收益。E193 优先改变写入分配，不动输出。

[E193 原始反馈](../../../explore/1221_loop_train/log.md#e193-grad) 在首批把首见梯度平均乘 .876，Common 乘 1.058。[X194](../../../explore/1221_loop_train/log.md#x194) 追查按当前答案加权是否即使完全校准也会推偏门的更新。

[X194](../../../explore/1221_loop_train/log.md#x194-out) 固定 32,736 个预测位置。把真实答案换成模型自行抽出的答案，仍复现末轮门额外梯度的主要方向，平均余弦 .9896，专家 .9857。其他行同专家的信号在 3/4 批预测稍好，平均 MSE 只降 .565%。原生反馈不宜作为模型还缺什么的直接度量。E193 的实际训练判据不改，需排除固定方向偏移。

[X195](../../../explore/1221_loop_train/log.md#x195) 分开“同专家都产生某种反馈”与“同专家确实还缺同一种修正”。用下一批独立样本的反馈残差验收。若不能超过置信度等廉价信息，暂不把同专家均值用作学习率。

[X195](../../../explore/1221_loop_train/log.md#x195-out) 新的 8 对 DCLM 批次、1,047,552 词位。上批同专家在廉价信息之外把未校正反馈的预测误差降 .271%，模型自己抽的反馈降 2.07%，真正剩余的部分只降 .00218%。停止按专家平均这个信号调步长。共享输出对低频首见的方向导数甚至和 Common 相反，须检验组内词的证据与整组质量。

[X196](../../../explore/1221_loop_train/log.md#x196) 决定能否把共享方向和其他方向分开写入。既检验对整组与组内预测的作用，也要求传到门或专家后的改变量足够大，且显著强于错位。

[E180R、E182R](../../../explore/1221_loop_train/log.md#e180r-out) 七组 39.28M 目标。换人反馈相对原生首见 +.00107。TokenMix 统一修正首见 −.00230，Common +.00069，补充组内选词 +.00049。按专家分别给输入反而较共用明显受损。只有原生达标。下一条 [E187R](../../../explore/1221_loop_train/log.md#e187r) 由早后轮反向写入决定一个分量是否走独立参数。

[X196](../../../explore/1221_loop_train/log.md#x196-out) 沿 L8 共享输出单位方向增加末残差，低频首见有利均值中 98.69% 来自整组概率。对 L9 门、专家矩阵，0/16 微批达到投影梯度与错位对照的预设分离标准。停止单向量投影，改看哪一部分参数应接收真正挑词的修正。

[12 月 21 日 22:49 暂停](../../../explore/1221_loop_train/log.md#pause2149)。E187R 已提交，保留原任务。E189R、E193R 未派发。组会先讨论原生跨篇学习和改门的额外收益。等用户决定再恢复。

[12 月 22 日补核 E187R](../../../explore/1221_loop_train/log.md#e187r-out)。已提交的六组完成。按 L7 与 L9 激活反向投影拆共享输出，末两点低频首见相对同偏置共享组增损 0.001705 nat，相对等参固定比例增损 0.001529。隔词 4,478 对未见可靠额外学习。按原判据停止此拆法。尚未判定同一条件关系在后续训练中的保持。研究提案另议，未恢复派发。

[12 月 22 日 T3 逐项核对](../../../explore/1217_unet_moe/functional_dynamics.md#t3-1222)。两端各自互助并交叉受损是 12/30。若考察中间来源能帮助两端且两端交叉受损，只有 4/30。分组问题保留为待检验的假设。[调研与研究计划讨论稿](../../../../../../daily_research_reports/1222/learning_paths/index.html)。

[V7 直读复用与词频差异的机制检查](../../../explore/1222_reuse_probe/log.md)　区分组概率、组内辨别、读出贡献和一步梯度干扰。
