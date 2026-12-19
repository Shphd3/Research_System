# 先组织记录，再查在哪一轮取到答案

[问题 08.07](../../../problem_anchors/08_common_tail_attention_overlap/subanchors/08_07_record_scope_anchor.md) · [原协议](protocol.md) · [补充检验](when_to_read.md) · [详细数据](detailed.md) · [日志](../../../explore/1216_condition_loop/log.md)

## 目的

把两件事分别测清。首先，知道每条记录里哪两个词有用，能否帮助模型回答很少一起出现的组合。其次，模型实际在哪一轮把口令带到回答位置。AI 判读。四卡训练和新表复核均已完成。

## 结论

### 口令第一轮只读本行的分部和物品，低频双对率从 12.20% 升到 85.39%。

![只换一个条件，原题和新题都要答对](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/20_scope.svg)

只给同一行两个固定词为 0.97%，给整行是 41.46%。相对普通模型提高 73.19 个百分点，12 个新世界有 11 个方向一致。把所有目标组合从训练里拿走仍有 77.51%，但没达到与见过组合相当的要求。[读数](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/scope_read.csv) · [判读](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/scope_check.json)

### 固定在第二轮同时改 K 和 V，只有 45.11% 的题能答出新组合要求的第四个词。

![分开改变查哪条记录和读哪一个词](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/21_cross_scope.svg)

第二轮只改变条件时 K 更有效。只改口令时 V 更有效。交叉时两个方向各为 45.19% 和 45.03%。这两项都低于预设的 70%。[原比较](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/scope_tests.csv)

### 两个原题全对的模型，接受新口令的时间分别在第二轮和第三轮。

![同一行比较不同模型，同一列比较同一模型各轮](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/33_read_time.svg)

看第 01 和 03 列。前者第二轮成功率 100%，第三轮为 0。后者恰好相反。这条事后线索促成以下新表复查。

### 先用新常规题找出读取轮次，再在新低频题上组合 K 和 V，两批分别有 81.66% 和 91.22% 答对第四格。

![逐模型用新常规表选定一次，低频表只用于验证](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/34_pick.svg)

每个模型先看 3,072 道常规题，再看 4,096 道低频题。只换其中一项时，即便给每个方向挑较好的单项，也只有 1.67% 和 2.64% 命中第四格。没有改动训练参数。[前批复核](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/s52_earlier.svg) · [数据](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/timing_worlds.csv)

### 相对固定第二轮，两批分别只有五个和三个模型能通过选时进一步改善。

![固定第二轮和固定第三轮是两个不同的参照](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/figures/35_pick_gain.svg)

其余模型选的本来就是第二轮。相对第二轮的区间下限都到零。新的操作能让两类信息在同一时点配合，但不能认定选时是稳定占优的算法。[判断](../../../../../../daily_research_reports/1216/meeting_report/condition_loop/data/timing_check.json)

## 假设

- **H44** 精确限制记录优于普通模型。若不再提前用好条件，撤回首轮限制的优势。
- **H45** 保留两个条件优于只看固定词。若看固定词相当，先查遮罩本身的作用。
- **H46** 删掉目标组合仍能保留表现。若组合未见时明显退化，则限定到练过的少见组合。
- **H47** 只给出行边界也能保持效果。若整行明显落后，还得解决词位选择。
- **H48** 固定第二轮可以把两种供体的信息组合成第四格。若低于七成，固定时点的解释不够。
- **H59** 用常规题选时优于统一第二轮和统一第三轮。若只有少数世界比固定第二轮强，暂不推荐。
- **H60** 选定轮次后不同来源的 K 和 V 可以共同决定新答案。若只转向一位供体的答案，则不支持。H59、H60 都是看到原题后补做。

## 分析

1. 口令在第一轮只看分部和物品，自身仍在残差里。模型有机会先把这两个条件和本行的词放在一起。行号没有直接给提问位置。
2. 执行交换后查真实首选。K 的干预主要改选哪条，V 的干预主要改带来哪个词。两种干预需要发生在该模型实际读口令时。这里没有测有效秩、信噪比或分开训练 K、V 的收益。
3. 最强的竞争解释是模板太固定，定位条件的难处已经由人解决。下一步先换行内语序和句式，再比较听从位置、跟随词义与仅靠边界。常规选时只作诊断。
