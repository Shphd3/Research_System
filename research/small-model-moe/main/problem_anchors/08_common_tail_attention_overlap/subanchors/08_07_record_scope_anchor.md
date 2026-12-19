# 08.07　首轮只约束记录，模型能否自己找条件？

[父问题](../anchor_cn.md) · [发现来源 08.05](08_05_first_read_anchor.md) · [E15 预先约定](../../../experiments/08_common_tail_attention_overlap/E15_record_scope/protocol.md) · [研究记录](../../../explore/1216_condition_loop/log.md)

## 1. Problem Definition

若第一遍读表时，只要求每个口令先看自己这一句，问题仍能看整个前文，能否在第二遍用两项条件找对答案？要决定是否值得保留人工指出两个词的操作。

## 2. Physical Priors

“在 Alder，书用口令 orange。”orange 所在位置已有自己的词。可让它读 Alder 和书，也可给它看从本句开头到 orange 为止的所有词。后者只要求知道记录边界和口令的位置。两者都没有告诉它问题要找哪一行。若读“the”和“code”同样有效，减少注意力候选本身就能解释结果。

## 3. Falsifiable Hypotheses

- **H44** 只约束口令看本行两个条件，会提高低频题的双对率。若普通模型同样好，撤回这个优势判断。
- **H45** 读对两个条件优于读本行两个固定词。若固定词追平，不能把变化归给条件内容。
- **H46** 去掉所有目标组合的训练后，双对率仍可保留。若常规会答而未见组合明显退步，跨组合的解释受损。
- **H47** 只给本行前缀也能保留效果。若给出两词才成功，仍需更强的线索。
- **H48** 第二轮把变过的条件交给 K、变过的口令交给 V，可组合出第四个答案。若只复述任一来源的答案，功能分工的解释受损。

## 4. Mathematical Model

保留同一套单头四轮参数。只改第一次注意力中四个口令的可见词。分部和物品各改一次，要求改前、改后两问都对。两类各自取比例，再等权平均。第二轮干预只改末词收到的四个口令的键和内容。其余各词保持原来的计算。

## 5. Computational Realization

[E15](../../../experiments/08_common_tail_attention_overlap/E15_record_scope/protocol.md) 使用六种训练。参数、学习率、监督数、词表和评估题一致。先决问题是第一轮该组织哪些计算。学习到的路由、实际节省算力和任意文本中的分句均未检验。

## 6. Minimal Falsification Tests

先与普通训练和只看无关词对比。再完全删除低频组合，覆盖条件的单独学习。最后换成整行。只在先验最明确的两词版本检验跨供体替换，不能把结果默认迁给整行版本。

## 7. Current Evidence

[E13](../../../experiments/08_common_tail_attention_overlap/E13_first_read/protocol.md) 的主处理还要求问题只看两词。独立确认中只有 8/12 世界学会。补充处理只限记录为 11/12。本问题在看到差异后提出。E15 用没参与选择的新世界，不重判 E13。

## 8. Claim Boundary And Next Decision

若整行也能学，下一步尝试由分句线索得到分组。若只有两词可用，先验证能否从文本学到定位。若连两词都不能复现，降低固定遮罩优先级。与[解释长期保持的任务](../../12_attention_update_allocation/subanchors/12_08_prefix_only_anchor.md)分开。
