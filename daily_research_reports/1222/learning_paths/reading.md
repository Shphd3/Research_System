# 共享、分离与长尾学习的文献核查

截至北京时间 2026 年 12 月 22 日。按“什么证据会改变本组的决定”选取 94 条记录。其中 92 条为论文或技术文章，另 2 条为 2027 年会议信息。两条会议信息不重复计入研究证据。文献索引与[交互报告](index.html)、[研究计划](plan.md)配套使用。每条末段说明这篇工作如何影响本项目的选择。

## 先读这八项

1. **哪种跨层差异最有用。** [Expert Tying，表 2 及脚注 1](https://arxiv.org/html/2606.16825v1)。看 Top-1 一致率与模型质量的分离。
2. **是否值得保护。** [NESTOR，表 6](https://arxiv.org/pdf/2610.31818#page=27)。比较新域改善、DCLM 增损和 25% 回放。
3. **保护还有多少上限。** [Glial-MoE](https://arxiv.org/abs/2612.16137)。分别看回溯最优、换文档选择和新域不劣约束。
4. **真实流是否会遗忘。** [Time-Incremental CPT](https://arxiv.org/abs/2609.23916)。在重叠的网页时间流复核问题是否存在。
5. **谁适合共享。** [MoE 的持续学习理论](https://arxiv.org/abs/2406.16437v3)。读受限任务生成模型的假设。
6. **现有循环结构还能增加什么。** [Loop Residuals，式 3](https://arxiv.org/html/2611.31094v3)。将来源打分和 V7 的偏置表逐项对应。
7. **简单分发和放大的边界。** [COAX，式 6–8、表 23–25](https://arxiv.org/html/2610.13370v1)。比较步耗和基线追平所需数据，保留负收益语言。
8. **推理能力和事实容量。** [Looped MoE 缩放表 2](https://arxiv.org/html/2609.40316v1)。同训练计算时，循环对推理和事实问答的回报不同。

## 检索口径

覆盖 arXiv、ACL Anthology、PMLR、NeurIPS 及作者和技术团队网页。按原文的标题、公开版本、实验对象、对照、时间和指标比对。关键数值回到表格，近邻中仅核摘要的工作按摘要描述，不视为全文复现。arXiv 日期是本次核查所据版本，另列早期首发。旧作只用于理论或先例。2027 信息限作者公告，参考 [ICLR 日程](https://iclr.cc/Conferences/2027/Dates)。

主要检索词包括 continual pre-training MoE replay forgetting、data efficiency factual knowledge acquisition、temporal API version interference、sparse expert kernel gradient routing、shared weights tied experts、looped MoE matched budgets、attention residual delta read、conditional low-rank expert routing。也检索了负例、访问困难、重新学习、强共享优化器、检索与回放。保留能改变测量、假设、对照或放大选择的工作。不同规模、数据、任务间不计算合并效应。未找到完全同形先例不能证明首创。

## 持续学习

### 01　MoE 持续预训练

[Continual Pre-training of MoEs: How robust is your router?](https://arxiv.org/html/2503.05029v2)　首发 6 Mar 2025 · 核查 10 Nov 2025 · v2

**§4–5，表 1**　400B FineWeb 后分别再训 200B。转德语且 40% 回放时，细粒度 PB MoE 与等算量稠密模型的旧域增损为 0.037 和 0.066。换代码且 30% 回放为 0.046 和 0.059。

**对本项目的影响**　两者起始损失不同。保留原生强门、同回放对照和各自的增量，不能把终点差全归因于稀疏防遗忘。

### 02　NESTOR

[Nested Sparsity for Scalable Pretraining and Continual Learning](https://arxiv.org/pdf/2610.31818#page=27)　22 Oct 2026 · v1

**§4.1，附录 C.4 表 6，第 27 页**　四域各自从共同类型起点独立适配。两种稀疏模型冻结 Router。无回放时 NESTOR 与 MoE 的旧域平均增损为 0.254 与 0.261。25% 回放后为 0.073 与 0.076。

**对本项目的影响**　这是逐域适配的平均，不能当四域顺序学习。新旧域须同时核账。嵌套稀疏本身已有先例。

### 03　Glial-MoE

[Glial-MoE: Learnable expert maintenance for continual mixture-of-experts](https://arxiv.org/abs/2612.16137v1)　10 Dec 2026 · v1

**摘要、语言模型实验**　两段后续训练中的九种专家适配器动作，事后挑选平均可少损 0.000340 nat，代价是两个新域变差。另用文档选择时优势不明。要求两新域逐流不差后，能挽回的实测旧域损失上升平均仅 0.000008。

**对本项目的影响**　先量给定动作集合的可用空间。0.000008 衡量增损被挽回的部分，与全部流的平均损失差 0.000082 口径不同。

### 04　真实时间流反例

[Time-Incremental Continued Pretraining of LLMs: Knowledge Updates Without Catastrophic Forgetting](https://arxiv.org/abs/2609.23916v1)　20 Sep 2026 · v1

**摘要，表 1，更新实验**　六个开放模型用截止日后 FineWeb-Edu 继续训练。五个模型的截止日前事实回忆也改善。两段真实网络数据仍可高度重叠。

**对本项目的影响**　必须先证明自然数据有值得保护的损失。换域压力测试和同分布续训分开。

### 05　间隔复习 SRT

[When to Review: Spaced Repetition for Continual Pre-Training of Language Models](https://arxiv.org/html/2608.17530v1)　18 Aug 2026 · v1

**表 1、表 3**　Llama-3.2-3B-Instruct 的 Wikipedia 任务，旧／新准确率从均匀复习的 46.2／39.8 到 51.6／42.4。其调度有时间成本。

**对本项目的影响**　只对比无回放太弱。按相同总 token、相同新证据数及相同时长分别比较。

### 06　持续事实学习与 STOC

[Towards Understanding Continual Factual Knowledge Acquisition of Language Models: From Theory to Algorithm](https://arxiv.org/abs/2605.10640v1)　11 May 2026 · v1

**摘要，单层理论**　作者在单层 Transformer 模型中区别正则改变收敛速度和回放改变收敛走向，再用注意力贡献选取回放内容。

**对本项目的影响**　把低成本回放作为竞争解。单层动力学不直接适用于带共享专家和动量的十轮网络。

### 07　MH-MoE

[Multi-Head Attention as a Source of Catastrophic Forgetting in MoE Transformers](https://arxiv.org/abs/2602.12587v1)　13 Feb 2026 · v1

**摘要，TRACE 对照**　按多头子表征细分路由，作者将部分遗忘归于组合碰撞。主要证据来自多任务适配。

**对本项目的影响**　整 token 门改成多头门已有先例。持续指令学习和本文的原始语言建模要分别验收。

### 08　PASs-MoE

[PASs-MoE: Mitigating Misaligned Co-drift among Router and Experts via Pathway Activation Subspaces for Continual Learning](https://arxiv.org/abs/2601.13020v2)　首发 19 Jan 2026 · 核查 17 Jul 2026 · v2

**方法，持续指令微调**　在路由路径的激活子空间上约束 Router 与专家共同漂移，缓解持续指令训练的遗忘。

**对本项目的影响**　需要纳入路由漂移解释。冻结一组专家仍可能读不到。

### 09　Lifelong-MoE

[Lifelong Language Pretraining with Distribution-Specialized Experts](https://proceedings.mlr.press/v202/chen23aq.html)　2023 · ICML

**ICML 2023，摘要**　随新分布增加专家，并借助正则化保留已有能力。

**对本项目的影响**　任务边界和扩容是额外资源。先回答不给新域专用仓位时还有多少收益。

### 10　TiC-LM

[TiC-LM: A Web-Scale Benchmark for Time-Continual LLM Pretraining](https://aclanthology.org/2025.acl-long.1551.pdf#page=8)　2025 · ACL

**ACL 2025，§4.4、正文第 8 页**　114 次 Common Crawl 抓取，另评测 16 版 NumPy 和 11 版 PyTorch 文档。作者在相应设置中观察到回放对两种库的影响方向不同。

**对本项目的影响**　按新旧资料对当前语料的有效性分层。版本文档困惑度无法单独验证条件知识更新。

### 75　CaRE 与 BR-MoE

[Scaling Continual Learning to 300+ Tasks with Bi-Level Routing Mixture-of-Experts](https://proceedings.mlr.press/v306/lou26c.html)　2026 · ICML

**ICML 2026，摘要**　先选合适的任务 Router，再派发专家。长序列实验为类别增量学习。

**对本项目的影响**　任务数能扩展不等于无任务边界的语言预训练能扩展。对照没有任务标签的学习成本。

### 76　回放与规模的替代关系

[Revisiting Replay and Gradient Alignment for Continual Pre-Training of Large Language Models](https://arxiv.org/abs/2508.01908v1)　3 Aug 2025 · v1

**摘要，缩放比较**　在其持续预训练预算中，少量回放的计算回报可能超过扩模型。回放占比过高时，取舍会反转。

**对本项目的影响**　除 25% 外保留低比例回放的开发机会。不能把一次扫参得到的比例推广到所有语料。

### 77　MoSEs

[Mixtures of SubExperts for Large Language Continual Learning](https://arxiv.org/abs/2511.06237v2)　首发 9 Nov 2025 · 核查 16 Jul 2026 · v2

**摘要，SuperNI 等**　拆成更小专家并组合，作者在持续任务适配上报告正向迁移与遗忘的改善。

**对本项目的影响**　要检验固定参数预算下的小分支组合，另控每条路实际见到的独立样本量。

### 82　稀疏记忆微调

[Continual Learning via Sparse Memory Finetuning](https://arxiv.org/html/2510.15103v1)　16 Oct 2025 · v1

**§4–6，图 2–5、7**　相对于 DCLM，挑出当前材料格外常调用的记忆槽进行更新。对 100 个 SimpleQA 问题的 1,824 个维基片段逐段训练，使用合成改写。同等学习时，旧能力受损更小。

**对本项目的影响**　记忆模型预训练起点和存储不同。对 V7 先测现有专家或通道相对背景的使用率能否预测哪些更新更安全。

### 83　CP-MoE

[CP-MoE: Consistency-Preserving Mixture-of-Experts for Continual Learning](https://arxiv.org/abs/2605.20247v2)　首发 18 May 2026 · 核查 6 Aug 2026 · v2

**摘要，顺序任务**　临时专家从任务早期更新估计与已有专家的兼容性，调整选择并保护历史参数。评测含 SuperNI 和视觉问答。

**对本项目的影响**　阶段性路由已有相关先例。要求我们在没有任务边界的混训中检验额外价值。

### 84　REMIX

[Continual Memorization of Factoids in Language Models](https://arxiv.org/abs/2411.07175v3)　首发 11 Nov 2024 · 核查 26 Jun 2026 · v3

**摘要，多阶段事实记忆**　在写入事实时混入一般文本或随机词序列，能在其实验中显著缓解后续遗忘。

**对本项目的影响**　控制新事实周围的背景材料。持续记忆结果不自动代表相同训练预算的预训练收益。

## 理论与优化

### 11　MoE 持续学习理论

[Theory on Mixture-of-Experts in Continual Learning](https://arxiv.org/abs/2406.16437v3)　首发 24 Jun 2024 · 核查 19 Feb 2025 · v3

**模型假设、理论结果**　在线性回归任务与带簇信号的输入分布下，门可以把任务组交给不同专家。额外专家也可能延长分工形成时间。

**对本项目的影响**　识别信号、条件数据量与分布假设都要检验。没有给出对任意真实语言流的优势保证。

### 12　MoE 统计理论

[Towards a Statistical Understanding of Mixture-of-Experts](https://arxiv.org/abs/2609.03501v1)　3 Sep 2026 · v1

**§2、§6**　用局部预测优势分析输入依赖的组合。共享专家可吸收公共预测结构，局部专家再处理差异。

**对本项目的影响**　最小预测风险与少量曝光后形成稳定路由是两问。要量路由发现成本。

### 13　新颖性与可塑位置

[Novelty geometry, plasticity locus, and interference in hierarchical neural networks](https://arxiv.org/abs/2611.38623v1)　28 Nov 2026 · v1

**摘要、定理与实验概述**　在深线性层级里，输入与输出的新颖性决定起始更新集中在哪些层。作者另在图像网络用局部切核预测干扰。

**对本项目的影响**　H3 有理论近邻。固定最终问题、改变已知先修关系，比按模块名称生成任务更有辨别力。

### 14　读出与主干的动力学

[Learning Dynamics of Continual Learning: A Unified View of Data Attribution, Forgetting, and Plasticity Loss](https://arxiv.org/abs/2609.33620v1)　27 Sep 2026 · v1

**摘要、局部相互作用分析**　作者将短期归因、遗忘和可塑性联系起来，并区分读出和主干变化。

**对本项目的影响**　使用同起点实训验证局部推断。词表绑定时分开检验输入调用和输出调用。

### 15　沿训练轨迹的归因误差

[How Faithful Is Trajectory-Based Data Attribution? Error Sources, Remedies, and Practical Guidelines](https://arxiv.org/abs/2605.18814v1)　12 May 2026 · v1

**误差分析、摘要**　多步归因存在近似误差。向前看的长度与学习率一起影响选择。

**对本项目的影响**　不从一次梯度内积直接推出数百步后的保持。用小规模真实分支校验排序。

### 16　K-FAC

[Optimizing Neural Networks with Kronecker-factored Approximate Curvature](https://arxiv.org/abs/1503.05671v7)　首发 19 Mar 2015 · 核查 8 Jun 2020 · v7

**曲率近似方法**　将每层曲率近似为激活及反向信号的二阶统计的 Kronecker 积，近似构造预条件更新。

**对本项目的影响**　两输入的精确白化只是简化例。对照阻尼输入白化时单列额外统计和求解成本。

### 17　Muon 与长尾关联记忆

[Muon Outperforms Adam in Tail-End Associative Memory Learning](https://arxiv.org/abs/2509.26030v2)　首发 30 Sep 2025 · 核查 5 Oct 2025 · v2

**摘要、外积模型**　在重尾线性关联记忆任务中，Muon 可比 Adam 更均衡地学到尾部类，结论依赖嵌入几何等条件。

**对本项目的影响**　架构须超过调优共享优化器。不能推成 Muon 已消除所有长尾困难。

### 18　ExpertMuon-Compass

[ExpertMuon-Compass: Alignment-Guided Step Sizes for Mixture-of-Experts Training](https://arxiv.org/abs/2610.04140v1)　2 Oct 2026 · v1

**表 4，顺序对照**　小规模实验中，联合方案对块状数据流有收益，充分打乱时与 NorMuon 接近。

**对本项目的影响**　保持相同样本集合改变顺序。参数更新几何与数据顺序存在交互。

### 19　Muon-OGD

[Muon-OGD: Muon-based Spectral Orthogonal Gradient Projection for LLM Continual Learning](https://arxiv.org/abs/2605.08949v2)　首发 9 May 2026 · 核查 14 May 2026 · v2

**摘要、方法**　把正交梯度投影与谱范数几何结合，用于大模型持续学习。

**对本项目的影响**　保护方向已有直接先例。必须比较不改前向的投影方法。

### 20　AlphaEdit

[AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models](https://arxiv.org/abs/2410.02355v4)　首发 3 Oct 2024 · 核查 22 Apr 2025 · v4

**方法概述**　将知识编辑的写入限制在保护旧知识键的零空间内。

**对本项目的影响**　知道目标事实与写入位置的编辑器是一种上限参考，不能当作无标注预训练方法。

### 78　IGFA

[Interference and Retention in Continual Learning](https://arxiv.org/abs/2607.09202v1)　10 Jul 2026 · v1

**摘要与逐方向保护**　分析旧任务干扰及新任务的可塑性，按方向区分有利和有害更新。

**对本项目的影响**　按方向共享和保护并非空白。留出实测要约束未来新旧双侧，不能只保留旧项。

### 79　梯度定位

[Gradient Localization Improves Lifelong Pretraining of Language Models](https://arxiv.org/abs/2411.04448v1)　7 Nov 2024 · v1

**摘要，时间漂移**　新提及或更新实体的语句在部分层上有更高梯度。作者尝试集中更新相关层。

**对本项目的影响**　对照在开发区选出的固定层。新知识未习得和原知识遗忘各列一项。

### 87　神经切核重叠

[A Theoretical Analysis of Catastrophic Forgetting through the NTK Overlap Matrix](https://proceedings.mlr.press/v130/doan21a.html)　2021 · AISTATS

**AISTATS 2021，摘要与问题设定**　在所研究的顺序学习设定下，把遗忘联系到不同任务的切线特征重叠。分析投影梯度方法及 PCA。

**对本项目的影响**　新知识写入时与旧方向重叠是一条线索。要另测写入能否在新表述上有用，以及更新尺度相当的共享投影能否解决。

### 88　连续核岭回归的遗忘

[Forgetting in Continual Kernel Ridge Regression with a Fixed Coreset](https://arxiv.org/abs/2612.18964v1)　11 Dec 2026 · v1

**摘要，固定代表样本集的理论**　把每一步核岭回归更新写成带阻尼的投影。循环访问任务时，有限代表集可能使各任务的最优解不再有公共交点。

**对本项目的影响**　反复训练一个方向是很窄的可解特例。不可把它当作多任务已收敛或完全可分的证明。

### 89　非对称多任务迁移

[Asymmetric Multi-task Learning Based on Task Relatedness and Loss](https://proceedings.mlr.press/v48/leeb16.html)　ICML 2016

**摘要，带任务标签的多任务学习**　根据任务之间的关联和各自损失允许有方向的迁移，目标是减少负迁移。

**对本项目的影响**　有方向的迁移早有研究。我们需要问能否从无任务标签的前缀和训练反馈中判定，而且节省训练成本。

## 知识与评测

### 21　LibEvoBench

[LibEvoBench: Probing Temporal Knowledge Stratification in Code Generation Models](https://arxiv.org/html/2606.25402v2)　首发 24 Jun 2026 · 核查 7 Nov 2026 · v2

**表 2–3、附录 D 表 9、材料发布说明**　跨三类库的 29 个版本。2,383 个 API 曾改变签名。给出版本不总能补足模型损失，文档更有帮助。

**对本项目的影响**　对比闭卷与给文档。若给证据也答不对，先处理条件理解和读出。

### 22　演化 API 冲突

[When LLMs Lag Behind: Knowledge Conflicts from Evolving APIs in Code Generation](https://arxiv.org/abs/2604.09515v1)　10 Apr 2026 · v1

**摘要、执行评测**　过时用法可在新接口说明已给定时残留。作者比较执行成功率等指标。

**对本项目的影响**　具体行为可验证。排除版本标签简单复制和训练测试文档重复。

### 23　evolveQA

[When Facts Change: Probing LLMs on Evolving Knowledge with evolveQA](https://aclanthology.org/2026.emnlp-main.2373/)　2026 · EMNLP

**EMNLP 2026，论文和作者数据说明**　按时点匹配评测。AWS 与 Azure 等三个领域共 4,967 条记录，一个问题可跨截止日期重复。

**对本项目的影响**　根据独立更新事件核算有效分母。作单独留出检验，按原发布范围使用。

### 24　ChronoExpert

[CHRONOEXPERT: A Temporal Mixture-of-Experts for Knowledge Editing in Large Language Models](https://aclanthology.org/2026.findings-emnlp.1823.pdf#page=8)　2026 · Findings EMNLP

**Findings EMNLP 2026，表 4–6、附录 B.3**　LLaMA-2-7B 的同秩单适配器总体准确率为 42.34%，每时间段独用适配器为 85.69%。后者改用规则门降至 45.37%。每段有明确候选，按段训练 50 轮。8B 的每个切片额外约 0.618 MB。

**对本项目的影响**　同一主体按时段隔离能有很大收益，也可能被不可靠的分发吃掉。总容量未对齐。应在固定存储下跨多种事件复用条件，去掉候选编号。

### 25　事实学习效率

[From Data to Knowledge: Evaluating How Efficiently Language Models Learn Facts](https://arxiv.org/abs/2506.16912v1)　20 Jun 2025 · v1

**摘要、事实频率分析**　按训练语料中事实出现的频率分层，低频事实更能区分模型表现。

**对本项目的影响**　同一事实多种表达合并计数，词元低频和窗口首见另列。

### 26　Active Reading

[Learning Facts at Scale with Active Reading](https://arxiv.org/abs/2508.09494v1)　13 Aug 2025 · v1

**摘要**　围绕源文档生成更多学习视角，使事实更容易被学到。

**对本项目的影响**　强竞争解释是少数事实缺乏表达多样性。加入同曝光改写对照，计生成成本。

### 27　潜在知识

[Latent Knowledge as a Predictor of Fact Acquisition in Fine-Tuned Large Language Models](https://arxiv.org/abs/2601.18468v1)　26 Jan 2026 · v1

**摘要**　生物医学本体映射中，预先具备的知识程度能预测微调学习速度，保持还取决于复习。

**对本项目的影响**　关联不等于先修条件有因果帮助。需固定最终输入、答案与学习样本，只换先前经历。

### 28　持续学事实

[Can a Language Model Learn Facts Continually in Its Weights?](https://arxiv.org/abs/2607.11020v3)　首发 13 Jul 2026 · 核查 5 Oct 2026 · v3

**摘要、事实干预**　在构造事实的持续学习中，表达变化影响能否使用，行为性遗忘后概率仍可留有痕迹。

**对本项目的影响**　同时报告独立表述、自由作答、完整答案概率。不要把强制选择准确率当学会。

### 29　表面遗忘

[When Forgetting is not Catastrophic: On the Mechanics of Spurious Forgetting](https://arxiv.org/abs/2610.08718v1)　6 Oct 2026 · v1

**摘要**　持续训练中旧事实可一度无法答出，随后未经旧事实复习又能答出。

**对本项目的影响**　留出多个时间点。短时读不出来不能证明参数已擦除。

### 30　重新学习节省

[Binding-Specific Relearning Savings for Test-Time Continual Learning](https://arxiv.org/abs/2610.22381v1)　2 Oct 2026 · v1

**摘要**　同一事实绑定重新恢复所需的更新可少于从未学过的对照，即使当下答错。

**对本项目的影响**　在主要验证完成后，用同起点、同预算的再学习检验残留，先控制熟悉的词与答案。

### 31　跨语言共享失败

[Why Pretraining Fails to Share Cross-Lingual Knowledge](https://arxiv.org/abs/2609.19291v1)　16 Sep 2026 · v1

**摘要**　作者研究同一事实跨语言传播为何远弱于本语言学习，改变词元空间会影响跨语传播。

**对本项目的影响**　同义改写、换实体表面形式、换语言是三个难度。先验收第一项。

### 63　连续变化下的检索与学习

[RAG or Learning? Understanding the Limits of LLM Adaptation under Continuous Knowledge Drift in the Real World](https://arxiv.org/abs/2604.05096v2)　首发 6 Apr 2026 · 核查 14 Apr 2026 · v2

**表 1、表 2**　同一知识随时间变化，历史、当前与背景问题分开评估。提出利用时间信息组织证据的检索基线。

**对本项目的影响**　若检索就能解决低频更新问题，参数写入的实际价值要由闭卷复用次数与部署成本说明。

### 64　两条事实与组合

[Why Knowing Both Hops Is Not Enough: Understanding Two-Hop Generalization in Language Models](https://arxiv.org/abs/2608.07261v3)　首发 7 Aug 2026 · 核查 28 Aug 2026 · v3

**摘要，受控多跳**　学过两个原子事实，仍可能因上层未学会使用中间结果而答不对组合。

**对本项目的影响**　把缺原子事实、缺条件、缺组合三种学习经历分开。反复算同一层不保证更会学。

### 80　逐次出现后的习得与回落

[How Do Large Language Models Acquire Factual Knowledge During Pretraining?](https://arxiv.org/abs/2406.11813v3)　首发 17 Jun 2024 · 核查 12 Nov 2024 · v3

**摘要，预训练过程**　重复出现带来增量，接下来的学习可能冲淡这些进展。

**对本项目的影响**　把每次事件后的即时收益和下次出现前的回落配对，区分实际曝光频率与词频。

### 85　按事实分布选数据

[Cram Less to Fit More: Training Data Pruning Improves Memorization of Facts](https://proceedings.mlr.press/v306/ye26e.html)　2026 · ICML

**ICML 2026，摘要**　在标注过的 Wikipedia 和半合成实验中，用训练损失指导取舍。GPT2-Small 的实体事实记忆量在所用评测上达到普通训练的约 1.3 倍。

**对本项目的影响**　对照相同总 token 下的材料重排或去重。要保留完整事实全集的查询，防止丢掉难例后分母变化。

## 路径与写入

### 32　轨迹与语义

[Polysemantic Experts, Monosemantic Paths: Routing as Control in MoEs](https://arxiv.org/abs/2604.17837v1)　20 Apr 2026 · v1

**摘要、控制空间拆解**　将能改变路由的子空间与不影响该线性门的部分分开，专家序列可比单个专家更有语义一致性。

**对本项目的影响**　解释当前计算的粒度可更细。轨迹更纯仍未说明改给它训练后能改善另一篇文章。

### 33　PathMoE

[Path-Constrained Mixture-of-Experts](https://arxiv.org/abs/2603.18297v2)　首发 18 Mar 2026 · 核查 3 Apr 2026 · v2

**§3.2**　跨连续层共享 Router 参数，约束路径。作者报告困惑度和下游收益。

**对本项目的影响**　约束路径和跨层绑门有先例。不能将路径熵下降单列为本项目贡献。

### 34　路由的几何解释

[The Myth of Expert Specialization in MoEs: Why Routing Reflects Geometry, Not Necessarily Domain Expertise](https://arxiv.org/abs/2604.09780v1)　10 Apr 2026 · v1

**摘要**　作者发现专家聚集可以跨越无关语义，隐藏表示的几何能解释部分路由。

**对本项目的影响**　同专家只作候选预测变量，需要同频、同激活、同模型置信度的对照。

### 35　GAR

[Routing in Gradient Space: Balanced Usage Is Not Expert Specialization](https://arxiv.org/abs/2609.36724v2)　首发 29 Sep 2026 · 核查 16 Nov 2026 · v2

**摘要，文本分类**　用梯度信息组织路由。负载均衡、任务关联与精度可以分离。

**对本项目的影响**　直接用梯度簇监督门已有先例。我们的差异应由持续训练后对新旧问题的影响证明。

### 36　Share First

[Share First, Route What Remains: A Unified Framework for Token-Adaptive MoE Computation](https://arxiv.org/abs/2608.10392v1)　11 Aug 2026 · v1

**摘要，DomainBed 与 GLUE**　先公共计算再分配剩余计算已有直接方法。

**对本项目的影响**　公共分支加私有分支的叙述不构成创新。要明确提取的条件增量是否减少误改。

### 37　DeepSeekMoE

[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066v1)　11 Jan 2024 · v1

**架构**　细粒度路由专家和共享专家并存。

**对本项目的影响**　共享专家不自动等同于已学会公共知识，稀疏专家也不必专属长尾。

### 38　Gated Attention

[Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://arxiv.org/abs/2505.06708v1)　10 May 2025 · v1

**摘要与主实验**　SDPA 后加门在 MoE 与稠密大模型上有明确先例。

**对本项目的影响**　整头 1 + tanh(x) 等于 2 sigmoid(2x)，常数可并入输出投影。保留调优门作为强基线。

### 39　分层前馈记忆

[Pretraining with hierarchical memories: separating long-tail and common knowledge](https://arxiv.org/abs/2510.02375v3)　首发 29 Sep 2025 · 核查 23 Mar 2026 · v3

**摘要、预训练与事后添加**　专门面向常见和长尾知识的分层记忆已在较大参数规模检验。

**对本项目的影响**　新增记忆容量必须独立计价，同时与等量无条件参数比较。

### 40　Engram

[Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372v2)　首发 12 Jan 2026 · 核查 12 Jul 2026 · v2

**摘要，条件查表**　确定性查表将部分常见模式交给可扩展的条件记忆。

**对本项目的影响**　精确词串是强对照。用换表达、换中间词及未重复上下文排除查表收益。

### 41　GLU / SwiGLU

[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202v1)　12 Feb 2020 · v1

**方法**　两个投影相乘的前馈单元早已有之。

**对本项目的影响**　跨轮相乘在数学上是拼接输入后受块约束的门控层。和同轮、拼接门都要比较。

### 42　Product Keys

[Large Memory Layers with Product Keys](https://arxiv.org/abs/1907.05242v2)　首发 10 Jul 2019 · 核查 16 Dec 2019 · v2

**方法**　乘积键用子空间组合扩大可检索记忆。

**对本项目的影响**　区分连续逐通道乘法与离散笛卡尔索引查表。若引入显式槽位，必须对照该工作。

### 43　PEER

[Mixture of A Million Experts](https://arxiv.org/abs/2407.04153v1)　4 Jul 2024 · v1

**摘要、方法**　用乘积键从大量小专家中选择少量激活，扩展条件容量。

**对本项目的影响**　不能将低秩、细粒度地址本身作为创新。匹配总容量和活跃计算。

### 65　HydraLoRA

[HydraLoRA: An Asymmetric LoRA Architecture for Efficient Fine-Tuning](https://papers.nips.cc/paper_files/paper/2024/file/123fd8a56501194823c8e0dca00733df-Paper-Conference.pdf)　2024 · NeurIPS

**NeurIPS 2024，图 1 与方法**　共用输入降维矩阵，门在多份上投影间分配权重。

**对本项目的影响**　候选的低秩专家代数形式已有近邻。必须与同一当前表示驱动的 Hydra 型对照比较。

### 66　MoDE

[MoDE: Effective Multi-task Parameter Efficient Fine-Tuning with a Mixture of Dyadic Experts](https://aclanthology.org/2025.findings-naacl.460/)　2025 · Findings NAACL

**NAACL Findings 2025，摘要**　共享下投影，以秩一适配器和门进行任务混合。

**对本项目的影响**　按通道共享与分离本身已有先例。条件和被修正的信息分别来自哪里才值得检验。

### 67　门控 MLP 的等价性

[A Gated MLP Is a Mixture of Rank-1 Experts](https://arxiv.org/abs/2612.23584v1)　15 Dec 2026 · v1

**§4**　在文中门和专家定义下，门控 MLP 可以等价写成秩一专家混合。

**对本项目的影响**　门控宽层与小专家只是参数化名称时，不应把专家数当新增功能。

### 68　VANE

[Score the Update, Not the Token: Descent-Aligned Routing for Combinatorial LoRA Experts](https://arxiv.org/abs/2610.00493v1)　30 Sep 2026 · v1

**摘要、更新打分**　以层输出变化与负损失梯度的对齐来衡量适配器的当前作用，并组织组合式低秩路由。

**对本项目的影响**　当前输出的有用性与一次参数更新对另一条样本的延迟影响分开检验。

### 69　事实的专家因果追踪

[Expert-Aware Causal Tracing of Factual Recall in Sparse MoE Language Models](https://arxiv.org/abs/2606.03780v2)　首发 2 Jun 2026 · 核查 3 Sep 2026 · v2

**摘要，匹配恢复**　恢复 MoE 模块可能有助回忆。在 Mixtral 的匹配干预中，整组路由专家的效果不能归给单一专家。

**对本项目的影响**　恢复时分开整个集合、权重和实际输入，用相同大小的错配供体。

### 70　Differential Transformer V2

[Differential Transformer V2](https://huggingface.co/blog/microsoft/diff-attn-v2)　2026 · 01-20 技术文章

**微软技术文章，结构与实现**　成对 Query 使用共享 KV，差分系数由输入决定。额外 Query 有成本。

**对本项目的影响**　两次读出的差已有直接原型。我们利用两次本来就存在的全局读取，独立检验这种变化能否控制学习的作用范围。

### 81　COAX

[Overcoming Data Imbalances with Expert Selection Biases](https://arxiv.org/html/2610.13370v1)　9 Oct 2026 · v1

**式 6–8、表 5 和附录 G 表 23–25**　类别只影响 Top-k 选人，原分数决定配权。10.6B 的两组多语言方案，去掉测试偏置后，基线额外训练 2.7% 才追平平均损失，稳态单步多耗 1.3%。高棉语退步。345M 的多模态条件下分别为 18.5% 和 20.2%。

**对本项目的影响**　把已有元数据分组与随机等负载分组作为廉价对照。两档数据不同，不能据此推断同一任务的规模趋势。

### 86　低资源语种的专家使用

[Mixture of Experts for Low-Resource LLMs](https://arxiv.org/abs/2605.17598v1)　17 May 2026 · v1

**摘要，希伯来语与日语**　两个模型在低资源语言末层集中使用少数专家。双语平衡续训使分配更分散，部分收益指向更常调用的共享专家。

**对本项目的影响**　稀有类别既可能缺独立容量，也可能缺已有公共计算的访问机会。使用熵与成绩同步不构成因果证明。

### 90　用单步影响选择任务组

[Efficiently Identifying Task Groupings for Multi-Task Learning](https://proceedings.neurips.cc/paper/2021/hash/e77910ebb93b511588557806310f78f1-Abstract.html)　NeurIPS 2021

**摘要，Taskonomy 等多任务基准**　TAG 在联合训练过程中测量一项任务的梯度更新对另一项任务损失的作用，据此选择共同训练的任务组。

**对本项目的影响**　即时互助分组已有近邻。独立文档、后续训练与无需任务身份的分配才是要补足的环节。

### 91　预测一组任务合学的收益

[Ensemble Prediction of Task Affinity for Efficient Multi-Task Learning](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b595b039d8f3e04649e45879f487e707-Abstract-Conference.html)　ICLR 2026

**摘要，多任务收益估计**　ETAP 结合基于更新相似度的估计和用少量实际联合训练校正的预测器。主量为一组任务联合训练时各任务相对单独训练的收益。

**对本项目的影响**　用少量真实训练校准代理已有先例。组内三种方向只看两两均值不够，要比较真实的联合学习和后续保留。

### 92　Default MoE

[Dense Backpropagation Improves Training for Sparse Mixture-of-Experts](https://arxiv.org/html/2504.12463v3)　04 Nov 2025 · v3

**§3，稀疏前向与门梯度**　以专家历史输出均值近似未计算的专家响应，为门提供更广的更新信号。

**对本项目的影响**　改善门自身的梯度估计和改变专家内部哪个参数接受训练是两个位置。用对照辨认增益来源。

### 93　低使用率专家的知识

[Preserving Long-Tailed Expert Information in Mixture-of-Experts Tuning](https://arxiv.org/abs/2604.23036v2)　首发 24 Apr 2026 · 核查 08 Sep 2026 · v2

**摘要，监督微调**　对低使用率专家的裁剪也会带来损失，提出偏置控制的稀疏化与持续激活的汇聚专家。

**对本项目的影响**　低频专家、低频词和低曝光关系是三种分母。此证据不表示少见关系一定需要更多独占专家。

### 94　专家内部的选择性更新

[From Experts to Sub-experts: Fine-grained Parameter-Efficient Fine-Tuning for MoE LLMs](https://arxiv.org/abs/2609.25655v1)　22 Sep 2026 · v1

**摘要，OLMoE 和 Ling-mini-2.0 微调**　NSFT 按中间通道分组，结合分发重要度和专家内部激活选择受训通道，调整步长与梯度尺度。

**对本项目的影响**　细粒度更新已有先例。先控制真实更新幅度及调参预算，检验在自主学习新关系时是否仍有额外价值。

## Loop 与放大

### 44　Loop Residuals

[Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals](https://arxiv.org/html/2611.31094v3#S2.SS4)　首发 23 Nov 2026 · 核查 3 Dec 2026 · v3

**§2.4 式 3、表 1**　每个来源有内容键与轮次结构键，残差来源另受窗口限制。主实验把预训练模型改成循环后做数学和代码微调，含额外 2×、4× 计算档。

**对本项目的影响**　逐来源常数打分在 V7 的偏置表中已可表达。检验的是跨轮取到什么信息及其写入价值。

### 45　Attention Residuals

[Attention Residuals](https://arxiv.org/abs/2603.15031v1)　16 Mar 2026 · v1

**架构**　让不同深度的已有输出按内容参加聚合，使残差传递可选。

**对本项目的影响**　与只取最后状态做等尺度对照。前向读得更好仍需单独检验更新效率。

### 46　ARLoop

[ARLoop: Fully-Open Pre-trained Looped Transformers with Attention Residuals](https://arxiv.org/abs/2611.05234v1)　3 Nov 2026 · v1

**摘要**　将按深度聚合的残差引入循环预训练，发布相关模型。

**对本项目的影响**　跨轮读取有公开先例。跨模型训练量和配方差异不能解释单个门的因果作用。

### 47　LOOM

[Looping Beyond Twice: A Scalable Recipe for Looped Mixture-of-Experts](https://arxiv.org/html/2610.01153v1)　1 Oct 2026 · v1

**§3，表 2**　逐轮门、残差缩放、重注入与分段反传等组合。表中计算指标同为 84 的 1 轮与 4 轮，验证困惑度从 18.36 到 16.58，同时 Top-k 从 26 降到 5。

**对本项目的影响**　不能声称只加逐轮门带来全额收益。V7 已有独立逐轮门。

### 48　Foil

[How to Loop MoE: Flatten the Experts, Untie the Attention](https://arxiv.org/html/2609.35751v1)　28 Sep 2026 · v1

**§2–3，结构及 100B 结果**　固定 553.7M 参数、展开层数和逐次独立 Attention，改变池宽与复用次数。Foil-1 在 100B 时比 Base 低 0.012 nat。

**对本项目的影响**　这 0.012 测的是专家池组织。两边 Attention 都已解开，不能归给解开 Attention。

### 49　SMELT

[SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers](https://arxiv.org/html/2609.01343v3)　首发 1 Sep 2026 · 核查 11 Sep 2026 · v3

**计算匹配设计与最优训练曲线**　中间一半层复用两次，尽量同时对齐每词计算、非词表参数、KV 缓存。四档测量拟合的最优训练曲线在 10²⁰ 与 10²¹ FLOPs 的区间给出 6.8% 至 18.0% 的等损失计算节省。

**对本项目的影响**　证明循环在合理分配预算后值得保留。拟合结果不能代替我们同硬件的时间和长尾学习比较。

### 50　循环与稀疏的联合缩放

[Scaling Laws for Looped Mixture of Experts](https://arxiv.org/html/2609.40316v1)　30 Sep 2026 · v1

**图 7、表 2，万亿词元对照**　相近训练算量，1.3B 总参的循环 MoE 推理 4 轮相对 2.9B 单轮 MoE，BBH 31.5 对 29.8，GSM8K 41.5 对 42.9。NQ 9.8 对 13.8，TriviaQA 27.1 对 39.8。推理算量约 1.5 倍。

**对本项目的影响**　循环可补回部分推理，不保证学到同样多的事实。此处模型大小、所见 token 及推理预算也不同。

### 51　Loop-μP

[Loop-μP: Residual Scaling and Hyperparameter Transfer in Looped Transformers](https://arxiv.org/abs/2606.18524v3)　首发 16 Jun 2026 · 核查 18 Oct 2026 · v3

**摘要，深度迁移**　循环次数改变稳定残差尺度和最佳超参。作者检验由小规模迁移基础学习率。

**对本项目的影响**　放大前重校残差与步长，记录迁移和各自调优两种口径。

### 52　HelixLoop

[HelixLoop: Scaling Looped Transformers with Loop Transition Blocks](https://arxiv.org/abs/2612.24497v1)　15 Dec 2026 · v1

**摘要**　作者报告在共享层内放线性递归混合可降损却伤精确关联回忆，并研究轮间过渡模块。

**对本项目的影响**　整体 CE、原始细节和条件关系并列，不按单项选架构。

### 53　跨轮 Query 交接

[Cross-Loop Query Handoff: How Later Loops Redirect Two-Hop Retrieval in the Ouro Looped Language Models](https://arxiv.org/abs/2610.34639v1)　25 Oct 2026 · v1

**摘要，合成场景干预**　部分晚轮查询携带多跳检索相关信息，交叉替换并未证明单向量交接。

**对本项目的影响**　QK 保留为条件读错时的候选。替换内容与替换寻址需分开。

### 54　记忆与推理的稀疏度

[Optimal Sparsity of Mixture-of-Experts Language Models for Reasoning Tasks](https://arxiv.org/abs/2508.18672v3)　首发 26 Aug 2025 · 核查 1 Mar 2026 · v3

**摘要、任务分层**　作者发现记忆与推理对总参数、每参数训练量的依赖不同。

**对本项目的影响**　增加专家后记录每个有效分支看过多少不同事件，不能只报活跃 FLOPs。

### 55　稀疏度与超参

[Hyperparameter Scaling Laws Across MoE Sparsity](https://arxiv.org/abs/2609.08690v1)　8 Sep 2026 · v1

**摘要**　激活比例改变学习率及批大小的合适范围，单看总参数或激活参数不够。

**对本项目的影响**　门与池宽各自调优，同样搜索预算。

### 56　数据稀缺下的稀疏训练

[When Data Is Scarce: Scaling Sparse Language Models with Repeated Training](https://arxiv.org/abs/2606.01155v1)　31 May 2026 · v1

**§3–5**　真实 C4 在不同独立数据量和重复周期下，损失最优与算力最优的权重稀疏度可以不同。这里用幅值裁剪与随机再生。

**对本项目的影响**　分别核算新文档、重复次数、展开次数和总处理 token。权重稀疏率不能直接当作 MoE 激活比例。

### 59　Expert Tying

[Tying the Loop -- Tied Expert Layers in Mixture-of-Experts Language Models](https://arxiv.org/html/2606.16825v1#S3)　15 Jun 2026 · v1

**表 2 及脚注 1，§3**　32 选 8，四组拓扑。仅解开 Router，跨层 Top-1 一致率 0.831 降至 0.126，损失 3.525 到 3.516。继续解开 Attention 后 3.470，参数 161M 到 186M。

**对本项目的影响**　结合本组 H15，优先比较同一专家接到的内容和仅改变选择。注意力增益还混着额外独立参数。

### 60　Loop 信息流与预算

[Scaling Looped MoE Language Models under Matched Budgets: Information Flow and Parameter Allocation](https://arxiv.org/html/2611.34276v2#S4)　首发 25 Nov 2026 · 核查 26 Nov 2026 · v2

**§4、表 1、表 2**　两次核心复用、状态门、跨阶段残差及补回容量等配方。在 1T 上 MLA 和 KDA 四项均分高 1.16 与 2.29 个百分点。小规模深宽重配的平均验证损失可略胜扩专家。

**对本项目的影响**　需分开结构与省下参数再投资。不能把整套配方效果归给新增专家或门。

### 61　Loop Dropout

[Loop Dropout: Regularizing Shared Updates in Looped Language Models](https://arxiv.org/abs/2609.34218v3)　首发 28 Sep 2026 · 核查 23 Nov 2026 · v3

**§3、表 1–2**　在共享 LoRA 更新上按轮屏蔽和重新缩放，保持骨干各轮执行，作者验证数学、指令和代码任务。

**对本项目的影响**　按轮选择更新已有直接先例。若宣称按学习需求分工，需胜过同预算随机轮次。

### 62　递归模型的混合 LoRA

[Improving Recursive Transformers with Mixture of LoRAs](https://arxiv.org/abs/2512.12880v2)　首发 14 Dec 2025 · 核查 17 Dec 2025 · v2

**摘要、方法**　给递归 Transformer 加条件化的低秩专家，使共享权重可随输入调整。

**对本项目的影响**　低秩跨轮适配本身已有先例。对比固定、同轮和跨轮的条件表示。

### 71　DeltaLoop

[DeltaLoop: Controlling Residual Writes in Looped Transformers](https://arxiv.org/abs/2612.22671v1)　14 Dec 2026 · v1

**摘要、前向残差控制**　控制各轮写入残差流的方向和幅度，包括软擦除前一轮的重叠和基于范数的门。

**对本项目的影响**　写入残差流与写入模型参数必须区分。保留前向差分的直接对照。

### 72　MoTA

[MoTA: Moment-Tilted Attention for Looped Transformers](https://arxiv.org/abs/2611.39477v1)　29 Nov 2026 · v1

**摘要、矩匹配**　用已读到的源特征矩形成下一轮检索目标，再通过协方差改变注意力分布。

**对本项目的影响**　有意控制下一轮应读什么已有先例。若读取有误，将其与小型 Query 修正比较。

### 73　共享权重的计算选择

[Shared Weights, Selected Computations: How Looped Transformers Route What Each Loop Does](https://arxiv.org/abs/2609.39892v1)　30 Sep 2026 · v1

**图游走实验**　在图游走任务中，共享的权重能由隐藏状态选择不同计算，注意力路由是因果通道之一。

**对本项目的影响**　共享参数可以产生不同计算。不能从权重绑定推出每轮功能相同。

### 74　Orthogonal Looped Transformer

[Orthogonal Looped Transformer](https://arxiv.org/abs/2612.24410v1)　15 Dec 2026 · v1

**摘要，4 轮和 8 轮**　对 Attention 与 MLP 的前向残差方向施加与输入正交的约束，在作者设定改善困惑度等。

**对本项目的影响**　这与从参数写入中去除相冲突的历史更新不同，不能拿来为 E187R 作证。

## 2027 动向

### 57　LOOM 的会议状态

[Da Chang — Looping Beyond Twice](https://maechd.github.io/)　2027 · 作者公告

**作者 Da Chang 主页，2026 年 12 月公告**　作者列为 ICLR 2027 录用。技术证据来自 2026 年公开论文。

**对本项目的影响**　不重复计作 2027 年新实验。

### 58　动态专家容量

[How Much to Expand, and How to Route: Dynamic-Capacity Mixture-of-Experts for Continual Learning](https://zhaoc5.github.io/)　2027 · 作者公告

**作者 Chongyang Zhao 主页，2026 年公告**　作者列为 ICLR 2027 录用。以任务为边界，专家与低秩方向有选择地保留，并用原型缩小候选范围。

**对本项目的影响**　这里只用作者自述定位先例。没有独立核对其数值，任务身份也区别于无边界预训练。

