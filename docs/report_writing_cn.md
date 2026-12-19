# 科研报告写作入口

科研报告和实质性讲解共用 `research-writing`。先交代问题和主要判断，再用对照或推导说明依据。 [写作技能](../.agents/skills/research-writing/SKILL.md) · [项目写作指南](report_writing.md)

## 保存交付内容

当天的 [daily report](../daily_research_reports/README_cn.md) 只保存实际交付物及其附件、ZIP，以及对话中生成的图。日常问答、讲解和设计讨论留在对话中，无需逐轮成文。需要续接时，在项目 memory 留简短指针。按[项目保存规则](../AGENTS.md#persistent-deliverables)核验文件和链接。正式研究记录仍由对应项目维护。

## 写清楚句子

优先用短句。尽量一句讲一个要点。长句里如果挤在一起的是实验条件、结果和判断，就把它们拆成相邻的句子。保留影响结论的假设、分母和不确定性。 [短句规则](../.agents/skills/research-writing/SKILL.md#clear-sentences)

以注意力的双位置示意为例。两处起初各得 2 分，证据权重为 50%。只给竞争位置再加 1.5 分，证据权重降到 18.24%。

对话、研究报告、Anchor 和 Protocol 都优先用短句。每段处理一个问题。先说最重要的判断，再用一个例子解释，最后说证据到哪里为止。公式接在例子后面。读者需要复算时，给出原始证据入口。

## 选择图或表

讲解复杂架构、推导和实测对照时，按[科研图解技能](../.agents/skills/visual-research-explanation/SKILL.md)选择表达方式。复杂讲解附可离线阅读的单文件 HTML。简单追问留在对话中。

当读者需要看清概念之间的关系、操作过程或关键对照时，就配图。简单结论用几句短文或一张小表讲清楚。图内统一用简洁、正式的英文，图外用中文带读。按[配图规范](report_writing.md#publication-ready-svg-figures)统一配色，按屏幕阅读尺寸检查。随报告保留独立 SVG、图注和来源。

在对话和报告里讲机理，尽量用同一个具体例子贯穿。先说输入是什么、只改了什么、预测或学习结果怎么变。适合用图时，优先在对应段落旁直接展示 SVG，并用一句话指出该看哪里。原图不可读时，标明重绘依据。

让读者能从图形本身看到差别。比如固定提问，交换两队的场馆，把答案概率并排画在同一刻度上。讲学习过程时，可以画出第一次达标和持续达标的区别。图内只留短标签和必要数字。除非研究者明确要求，省去抽象向量和投影示意图。必要公式放在正文，图旁标明是算例、合成结果还是真实测量。[机理图示](report_writing.md#concept-diagrams)

知识型报告和较长的对话要主动找出最难想象的那一步。尽量配一张能直接看出变化的示意图。把图放在这一步旁边，用一句话提示看哪里。

例如，先画相机和两个柜子，再换两台相机的位置。让读者看到提问不变，答案偏好如何移动。网页可提供切换条件的控件，也要保留能独立阅读的静态图。检查时先遮住说明文字。若读者看不出对象、操作或差别，就重新作图。避免把一段话排成带框的图片。

## 选择报告形式

| 手里的任务 | 从哪里开始 |
|---|---|
| 下一次组会讲什么 | [组会稿](../.agents/skills/research-communication/references/meeting.md) |
| 给合作者更新一条研究线 | [阶段报告](../.agents/skills/research-communication/references/story.md) |
| 回答一个已定案的问题 | [最终报告](../.agents/skills/research-communication/references/final_report.md) |
| 查一次实验的结果 | [实验记录](formal_lane.md) |

[对照的写法示例](report_writing.md#check-the-text-itself) · [实验日志和 Anchor](iteration_protocol.md#execution)
