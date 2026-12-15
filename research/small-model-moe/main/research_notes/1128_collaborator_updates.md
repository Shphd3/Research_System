# 怎样让合作者在两分钟内看懂星宇的一次研究更新

建议给 XingyuDeng 保留两种读法。合作者从首页打开**本轮改变了哪个判断**。想核对时，可以从这条判断回到表征报告、理论假设或训练对照。下面的现状基于协作仓 `main` 的 `7a03131`。11 月 28 日的样稿是本地提案。[三人原件所在版本](https://github.com/memxlife/small_model/tree/7a03131d9e0d00b5f26be461be6334c2de41fd64/users) · [11 月 28 日的写法与算例](#从背景写到结果)

11 月 30 日的旧报告《教师给出的专家分工能沿用多久》在当前协作仓中未找到。[同日组会材料](../../../../daily_research_reports/1130/README_cn.md)可供查阅。[协作首页](../../../../Projects/small_model/users/XingyuDeng/README.md)按日期和主题列出后续报告。下文保留 11 月 28 日的目录提案。

## 三份现稿分别怎样组织

### Ruijun Huang · 一份报告沿一个问题逐步放宽假设

文件入口是 `ruijunHuang/tree_moe_report/report.md`，图随文放在 `figures/`。阅读顺序如下。[报告原文](../../../../Projects/small_model/users/ruijunHuang/tree_moe_report/report.md)

1. **目的与三条结论。** 真实特征能否唯一归属一个树节点？如果只能部分分开，还能保留多少局部富集和学习收益？
2. **从单个特征到特征组。** 先列 V5 的 A1–A6，检查两个特征的活跃上下文集合是否交叉。再放宽单位，测“深层组出现时，浅层组也出现”的比例。真实组平均 63.9%，频率匹配随机组为 54.7%。这是局部统计层级的证据。单特征交叉率表明确归于 Hengjie 的测量。
3. **从结构到可能的学习机会。** 八路分发后，先量各专家的特征频率分布还多像，再量低频特征到了某个专家后变得多常见。一个特征可以在局部富集，同时仍分散在多个专家。
4. **最后才谈速度。** 在受控合成任务中，分别加入重叠，比较达到同一长尾学习程度所需步数。以 80% 阈值为例，Dense 步数除以 Tree 步数从 6.09 降至 2.12。结尾回到 HIFER 的可能机制，逐项标明引自谁、哪些图是实测或示意。

值得借用的是相邻两节的关系。严格归属被削弱，下一节自然追问“放宽以后还有什么”。这一节的结果给下一节提出理由。

### Hengjie Cao · 用总览服务快速判断，用分轮记录服务复查

`HengjieCao/docs/` 有 11 月 25、26、27 日三份 PDF。`code/README.md` 给出三条结论、文档索引、脚本回答的问题和复现方式。[总入口](../../../../Projects/small_model/users/HengjieCao/code/README.md) · [三份 PDF](../../../../Projects/small_model/users/HengjieCao/docs)

1. **11 月 25 日，先问理论在哪些条件下成立。** 从 V5 的定理到受控数据和模型，比较容量、学习速度、路由与步长。分轮记录继续拆解共享输入带来的干扰和低维专家能否取得该收益。[首轮](../../../../Projects/small_model/users/HengjieCao/code/REPORT.md) · [第二轮](../../../../Projects/small_model/users/HengjieCao/code/REPORT_ROUND2.md) · [第三轮](../../../../Projects/small_model/users/HengjieCao/code/REPORT_ROUND3.md)
2. **11 月 26 日，转成一个架构取舍。** 从严格树要求的特征受众关系，走到真实表征结构和从零训练的小模型比较，再交代什么条件下树还有机会。[树形 MoE 专题](../../../../Projects/small_model/users/HengjieCao/code/WHY_NOT_TREE_MOE.md)
3. **11 月 27 日，把设计、路由和代价分别回答。** 总结稿把六层、两种 SAE 宽度的结构测量连到架构预测，区分 40 次常规学生训练与 27 次让 SAE 参与前向的训练。报告同时交代冻结教师的参数与计算代价，并指出该系列真实学生尚未验证长尾专用学习率。[第四轮](../../../../Projects/small_model/users/HengjieCao/code/REPORT_ROUND4.md) · [五轮总报告](../../../../Projects/small_model/users/HengjieCao/code/SAE_MOE_FINDINGS.md)

值得借用的是每层文字都有读者。首页告诉同门该讨论哪条结论。专题解释判断怎样形成，要核对某个数时才查配置、结果表和脚本。

### Xingyu Deng · 三条证据线已有清楚归属，首页可以补上本轮取舍

原首页先问“同训练预算能否改善稀有词预测，同时维持总体质量”，随后按三类材料分流。[11 月 26 日版首页](https://github.com/memxlife/small_model/blob/7a03131d9e0d00b5f26be461be6334c2de41fd64/users/XingyuDeng/README.md)

1. **表征。** 三页 PDF 先提出 V5 的单叶专属、各层等活跃和方向各向同性假设（A2/A3/A5），用三个冻结 Qwen 模型、两套语料和四个领域作检验。三张图分别解释跨域重叠、单词元激活组成和细节方向的投影方差，最后回到哪条假设要改。去掉共有成分后跨学科重叠下降 65%–96%，这里测的是几何重叠。[表征报告](https://github.com/memxlife/small_model/blob/7a03131d9e0d00b5f26be461be6334c2de41fd64/users/XingyuDeng/representation/representation_report.pdf)
2. **理论。** `hypotheses.md` 说明为什么要改 V5。V6.2 草稿依次处理容量、目标信号与混入方差、路径概率和步长、达到同质量的成本。`TODO.md` 把尚未验证的条件转成可比较的问题。[假设修订](../../../../Projects/small_model/users/XingyuDeng/theory/hypotheses.md) · [推导](../../../../Projects/small_model/users/XingyuDeng/theory/v6_2_derivation_draft.md) · [待测比较](../../../../Projects/small_model/users/XingyuDeng/theory/TODO.md)
3. **消融。** 训练记录按九个版本说明各自改了什么、该和谁比，再给带时间戳的运行状态和服务器证据。比如 T1 和 B 还同时改变改造层数与专家粒度，两者的差值无法单独归给输入投影。11 月 26 日的单步训练损失只说明当时运行进度。[消融记录](https://github.com/memxlife/small_model/blob/7a03131d9e0d00b5f26be461be6334c2de41fd64/users/XingyuDeng/ablation/training_record.md)

现有分工值得保留。读者的困难是，读完首页仍要亲自拼出“哪项表征观察动摇了哪条假设，进而改变了哪项消融”。每次提交补上这一段即可。

## 11 月 28 日建议的提交形状

```text
XingyuDeng/
  README.md                          总目标，最新判断，本轮讨论入口
  updates/
    2026-11-28_parent_mask/
      README.md                      一次更新，首屏可独立阅读
      feature_grouping.png           本轮引用的图
      numeric_check.csv              图中数值、区间及来源
  representation/                    表征现象、模型、语料和测量口径
  theory/                            已修订的假设、推导和待验证条件
  ablation/                          模型差异、对照、运行及评估记录
```

首页只写日期、一句变化和本轮稿的链接。每次有一项足以影响设计的结果，追加一份日期加主题的更新，历史稿按日期可查。修订推导或补出留出评估时，更新相应专题，在当轮稿里链接到具体图、表或段落。一张短表已经讲清的比较，可以直接写在正文。共享盘路径供深查，决定判断的数字要让只有协作仓的同门也能看到。

## 从背景写到结果

先给首页写一句“我们现在倾向哪种做法，哪项新证据使判断发生了变化”。再用下面五问组织更新正文。首屏约 200–350 字是建议篇幅，后面放证据与出处。

| 段落 | 写作时回答的问题 | 本轮例子 |
|---|---|---|
| 目的和原判断 | 合作者眼前要在什么做法之间选择？ | 长尾预测是终点，眼下要判断一个叶是否只能由一个父调用。 |
| 假设和模型 | 如果原判断足够好，哪两个读数应该接近？ | 若同父能囊括当前文本的低频细节，放宽两个叶的选择范围，覆盖应只小幅变化。 |
| 实验和结果 | 比谁、固定什么、在哪个分母上改变多少？ | 同叶池、同两名额、同留出前缀，覆盖从 36.0% 到 44.7%。 |
| 认识更新 | 这个结果改了哪一步？最强的其他解释是什么？ | 单父限制会损失覆盖。额外候选本身就可能带来改善，跨父特征能否通过共用参数受益仍待测。 |
| 共同决定 | 请同门判断哪个具体选择？什么读数会让我们换做法？ | 是否先测独立文本间的更新收益？候选配对胜过频率、负载匹配的打乱后，再进入架构消融。 |

写完可以合上文档，试着口述这三件事。**我原来怎么想，哪一个对照使我改了哪一步，什么结果会让我改变下一步选择？** 如果作者能答出这三句，合作者通常可以只读首屏。如果还需要依次报模型名和作业号才能讲通，就回头补那条缺失的推理。[该例的项目证据](../explore/1128_feature_grouping/log.md#1129-自动研究把残差宽度换成可复用的窄专家)
