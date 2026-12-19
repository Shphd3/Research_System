# 循环注意力与长尾学习的文献对照

**论文最值得追问的是，同一份可复用的信息，何时值得多留一轮，何时值得改变它的更新方式。** 现有研究已分别覆盖分层记忆、跨轮选位、分轮 Attention 和专家分工。下面按它们会改变的判断整理。时间有限先看第 1–5 项和第 39 项。第 39 项解释了为什么要把低频词整体分到的概率与组内选词分开。

检索截至 2026 年 12 月 16 日上海时间。通过网络检索、arXiv 全文索引和论文引用追踪，核对下列原文、图表或摘要。按独立研究去重。属于针对机制的选读，未做穷尽式优先权检索。预印本的结果按作者报告引用。本地测试没有复现这些论文的训练。

## 一、最影响我们判断的五项研究

| 原文与证据 | 作者实际比较 | 对我们的影响 |
|---|---|---|
| [1　Cross-Loop Query Handoff](https://arxiv.org/html/2610.34639) 表 2、3、5、6 | Ouro-2.6B 的 600 个合成场景里，223 个首轮错、第三轮对。把第三轮答前各层各头的 Q 放回首轮，救回 96.9%，打乱供体救回 20.6%。在自然题复核的 110 个同类错题上，两值为 31.8% 和 23.6%。 | 最值得借的是四个候选答案彼此不同的交换题。要分辨模型跟着条件走、抄答案还是抄位置。自然题未证实同等的定向改选。不能把救回率当总体准确率。 |
| [2　FlashLoop](https://arxiv.org/html/2609.29812) §3.2 式 3、§4 | 用上一轮注意力前列决定重算哪些列。保留其他列在旧输出中的贡献，用系数处理重新归一化。另有词位更新和残差量化。 | 跨轮选位已有直接先例。我们保留所有位置，每处只出现一次，按新旧 K 重算完整 softmax，比较保哪一轮的版本。应与该方法的输出近似分开。 |
| [3　The Surprising Effectiveness of Shared Memory in Looped Transformers](https://arxiv.org/html/2610.02383) §6、表 6 | LPT 首轮供全局记忆，后轮另读局部窗口。固定前向规则从头训练，只切断后轮沿共享 KV 回传的梯度。小档、五轮、窗口参数 64、20B 词元时，验证困惑度从 14.91 升至 33.21。 | 这是连接前向和 SGD 最重要的对照。只切一条梯度路径，其他共享参数仍能学习。该结果未拆清梯度长度、尺度和方向，不能推出 V 步长减半。 |
| [4　How to Loop MoE](https://arxiv.org/html/2609.35751) §3.2、表 4 | Foil 让各轮 Attention 独立，专家和门继续共享。16 轮、每轮 1 层、64 专家，100B 词元的末段训练损失从 2.548 降到 2.499 nat。总参数也从 490.8M 增至 553.7M。 | 同形状拆开有收益，但增加了参数。文中同参数的不同形状比较回答另一问题。论文需加入同额容量的共享对照、低秩修正和只拆指定矩阵的比较。 |
| [5　Pretraining with hierarchical memories](https://arxiv.org/html/2510.02375) §2.1、图 1、图 3 | 外部文本编码器和分层聚类选参数块。常驻主干加按主题取用的记忆。1.4B 模型的最低频元素组，原子序数准确率从 17% 到 83%。元素按 DCLM 出现频率分五档，每档约 24 个。 | “公共主干＋长尾记忆”已有实证。外部整文聚类不能直接作为因果前缀路由。论文还在其冻结主干的比较中发现 FFN 记忆优于受测 KV、LoRA 记忆，提醒我们保留 FFN 基线。 |

## 二、怎样把 Common 变成能驳倒的命题

| 原文与证据 | 作者实际比较 | 对我们的影响 |
|---|---|---|
| [6　Latent Taxonomies](https://arxiv.org/html/2610.15836) §实验与图 3 | 向 Pythia 和 OLMo 2 混入人造实体及共享属性。测新属性向同类、异类迁移，同时检查能否恢复类别树。固定预算下，更大模型的归纳也可能更弱。 | 按相同细节给新实体做反事实。能聚成树、能迁移、迁移是否正确分开报告。作者植入树，真实语料不必成树。 |
| [7　How do Language Models Bind Entities in Context?](https://arxiv.org/abs/2310.17191) 摘要与机制 | 通过交换实体与属性的绑定信息，检验不同位置如何配对。 | 物品和分部可交叉。交换别名、行号和内容，避免把位置编号当公共语义。 |
| [8　Data Distributional Properties Drive Emergent In-Context Learning](https://arxiv.org/abs/2205.05055) 摘要 | 操作类别频率、成簇出现及标签是否固定，观察上下文学习与参数记忆。 | 每张表重抽口令与固定例外对应不同能力。相同计数也要记录是否连续出现。 |
| [9　From Data to Knowledge](https://arxiv.org/html/2506.16912) §3.1 | BEAR 事实按语料中的同句实体共现估计频率，在同源训练语料上比较模型。 | 自然语料可先用作近似。共现未必表达该关系。受控例题按直接提问次数计。 |
| [10　How Do Large Language Models Acquire Factual Knowledge During Pretraining?](https://arxiv.org/html/2406.11813) §4 | 向不同预训练阶段的模型注入事实，逐步跟踪习得和遗忘。 | 同时记刚学完、经过常规更新之后，以及换措辞后的表现。 |
| [11　Why Larger Models Learn More](https://arxiv.org/html/2605.29548) §3–4 | 在可控任务与混入新任务的 OLMo 中分开改变频率和复杂度。研究常见更新干扰与稀有任务保持。 | 大模型也可能因为常规梯度更小而较少覆盖旧知识。保持共享并缩小更新是严肃对照。 |
| [12　Memorizing Long-tail Data Can Help Generalization Through Composition](https://arxiv.org/abs/2510.16322) 摘要与理论 | 线性设定和简单神经网络中，记住稀有成分可以帮助未见组合。 | 分开稀有成分与稀有组合。不能将线性结论直接移到生成模型。 |
| [13　Long-Tail Knowledge in Large Language Models](https://arxiv.org/html/2602.16201) 综述 | 梳理语料稀有、领域性及其他定义和评价差异。 | 一张图只放一种频率分母。热度、激活次数和监督次数不能互换。综述用于定位。 |
| [14　Latent Fact Composition under Next-Token Training](https://arxiv.org/pdf/2611.21921) 摘要与受控实验 | 同类组合任务把答案监督改成全位置监督后，Baton 的组合准确率会先升后跌，单条事实仍能答对。 | 直接监督、完整语言建模要分别测。只看最终准确率会漏掉能力何时失去。 |
| [15　Why Knowing Both Hops Is Not Enough](https://arxiv.org/html/2608.07261) 机制实验 | 第二跳偏离训练分布时，符号任务能形成中间实体，后层仍可能不会接着用。 | 独立改变第一个和第二个环节是否见过，别把中间可读当成下游会用。 |

## 三、Loop 什么时候需要新 KV

| 原文与证据 | 作者实际比较 | 对我们的影响 |
|---|---|---|
| [16　Shared Weights, Selected Computations](https://arxiv.org/html/2609.39892) 图游走干预 | 学到的线性变换改变入轮状态，交换注意力模式能改变执行的步骤。 | 改状态、再恢复注意力。可学变换有目标监督，不能当作自然出现的分部方向。 |
| [17　Expressivity Gains and Frozen-KV Bottlenecks](https://arxiv.org/html/2612.12433) §4 | 有些任务可只改变查询。有限精度、分块 softmax、未经上下文化的固定 KV 在指针追踪等任务上受通信轮数限制。 | 若证据本身要先加工，比较先更新几轮再冻结。该下界不适用于已经有三轮上下文的 DCLM 缓存。 |
| [18　Architectures and KV Replay](https://arxiv.org/html/2611.19446) 表 2 | 六次循环。训练每两轮写一次，测试同样写法的 WikiText 困惑度 34.214。测试改每三轮写一次，升到 162.992。 | 冻结替换失败可能包含训练和部署规则不匹配。不能直接淘汰重训方案。 |
| [19　Breaking the KV Cache Bottleneck with Shared Token Latents](https://arxiv.org/html/2611.39694) 式 4–5、TALA | 分别学习 K 和 V 应读哪一轮，混合系数按层和头共享于各位置。正式方法共享词元基底，保留阶段增量。 | 共同部分可以按词元身份定义。先与不依赖语义类别的底座比较，再声称语义分工。 |
| [20　Looped Latent Attention](https://arxiv.org/html/2607.15456) 方法 | 固定词位、层、头，看 K 和 V 跨循环轨迹。用教师激活初始化，蒸馏后重构。 | 只沿四轮做秩分析天然最多四个样本。关注重构后的损失，另计蒸馏成本。 |
| [21　Hybrid Latent Attention](https://arxiv.org/html/2610.07940) 方法 | 近处保精确版本，远处使用压缩表示，冻结 Ouro 主干并训练新增模块。 | 这是局部窗口的强对照。远处压缩后的可读性可经训练补偿。 |
| [22　Decomposed Latent Attention](https://arxiv.org/html/2612.02990) 方法 | 按轮分解为共享均值与差异编码，另用滑窗协调训练和推理可见性。 | 跨轮均值是代数分解。不能据此把均值解释为 Common 语义。 |
| [23　Recency Is the Wrong Axis](https://arxiv.org/html/2610.34436) RIPE | 测用最深轮历史代替其他轮，并补近期精确窗口。不同模型差异大，误差改善也可能不提速。 | 保留反向证据。这项工作用深轮供早轮，本次用第三轮供第四轮，方向不同。 |
| [24　LoopKV](https://arxiv.org/html/2611.04137) §3–4 | 离线按轮和层评估 KL 损害，在线按注意力决定读取多少 V 的精度位。 | K 与 V 可以分预算。应同时报存储字节、实际读量与延迟。精度选择和保留新版是两种操作。 |
| [25　Mixture-of-Recursions](https://arxiv.org/html/2507.10524) KV 变体 | 路由决定每个词元执行几次。另比较按轮缓存与共享首轮 KV。 | 先锁定循环次数，避免把少算一轮与共享缓存的作用混在一起。 |
| [26　When Do Two Hops Suffice?](https://arxiv.org/html/2612.15632) 干预与方法 | 合成操作链中，暂时没执行的操作也会跨轮漂移。作者训练时保护等待中的状态。 | 看下一轮是否用得上，也要看等到要用时是否仍有效。超长链结果限于作者的可控任务。 |

## 四、分参数、分路由、分缓存的对照

| 原文与证据 | 作者实际比较 | 对我们的影响 |
|---|---|---|
| [27　Tying the Loop](https://arxiv.org/html/2606.16825) 架构 | 连续层共享专家，保留各层的路由器、Attention 和归一化。 | 共享专家加独立读取已有先例。需区分路由也拆和只拆注意力。 |
| [28　How to Loop Your Transformer](https://arxiv.org/html/2610.40325) §3.3、附录 F | 共享主体加分轮低秩修正。2 轮收益小，4、8 轮更明显。 | 它是分轮整块复制的低成本竞争者。应等额给 Q、K、V、O 增量，另设共享同容量组。 |
| [29　Grouped Query Experts](https://arxiv.org/html/2606.20945) GQE | 按词元在 GQA 组内选 Q 头，K/V 头保留。 | 只选 Q 头已有先例。我们目前是单头，不能直接套它的计算收益。 |
| [30　Nested Sparsity](https://arxiv.org/pdf/2610.31818) 图 1 | NESTOR 先给词元选列，同列内算注意力，再做专家分配。 | 这是同时改候选可见性和参数使用的强基线。应单独测正确证据被挡掉多少，不能默认列就是语义簇。 |
| [31　SMELT](https://arxiv.org/html/2609.01343) 配平分析 | 在接近的非嵌入参数、每词计算和 KV 预算下，比较中间层循环两次和普通 MoE。 | 论文应把三个预算并列。若做不到完全配平，报告等质量曲线。 |
| [32　Sparse Layers are Critical to Scaling Looped Language Models](https://arxiv.org/html/2605.09165) 循环路由 | 同一层在不同轮调用不同专家。作者把部分收益联系到路由差异。 | 共享权重也能做不同计算。要与额外参数和随机等负载路由分别比较。 |
| [33　SD-MoE](https://arxiv.org/html/2602.12556) 方法 | 在专家参数与梯度的谱结构上处理共享、专门成分。 | 光谱拆分已有直接对照。谱强只适合找候选，必须用跨组移植与损失验证。 |
| [34　H₂O](https://arxiv.org/abs/2306.14048) 缓存策略 | 保留近期位置和累计注意力高的位置。 | 本次只借用保留规则，分数来自第三轮。被淘汰处仍有旧 KV，无法声称复现其性能。 |
| [35　Who Should Score the Cache?](https://arxiv.org/html/2611.02230) 层间打分 | 前缀注意力决定保留位置，长上下文检索对哪一层打分很敏感。 | 对照第三轮和第四轮打分。层号和共享块的轮号在模型里含义不同。 |
| [36　Native Sparse Attention](https://arxiv.org/html/2502.11089) 方法 | 并用压缩信息、选择性细读和滑窗。 | 粗选加细读已有可训练方案。我们当前仍读每个旧位置，未实现稀疏计算。 |
| [37　What is Wrong with Perplexity for Long-context Language Modeling?](https://arxiv.org/abs/2410.23771) LongPPL | 只对依赖长上下文的关键位置看困惑度，指出全局均值会掩盖差异。 | 均值掩盖损失也已有研究。上下文依赖和训练频率需要正交检查。 |
| [38　Risk-Controlled KV-Cache Eviction](https://arxiv.org/abs/2609.27981) 风险定义 | 对单个请求设质量下降容忍度，再控制超线的请求占比。 | 我们的 0.010 是平均额外 NLL，不是逐题可靠性保证。下一阶段应加入最差组和严重退化率。 |

## 五、低频词损失降低还可以怎样解释

| 原文与证据 | 作者实际比较 | 对我们的影响 |
|---|---|---|
| [39　Confidence Regulation Neurons in Language Models](https://arxiv.org/html/2406.16254v2) §4–5、附录 G | Stolfo 等分析了能按词频对数抬高或压低输出分数的神经元。这与统一缩放所有分数的熵调节有别。 | 这是对“找回具体知识”的重要竞争解释。把低频集合的总概率与集合内正确词的条件概率分别计分。常数平移是我们的简化基线。论文没有测我们这套循环模型。 |
| [40　Behavior-Preserving KV Cache Compression](https://arxiv.org/abs/2610.06479) 摘要 | Hwang 等估计候选淘汰后输出分布相对完整缓存的 KL，在相同保留预算下与注意力启发式比较，并计入压缩开销。 | 输出分布比注意力大小更接近预测目标。仍须给出真值损失。原模型本身可能就预测错了。还要区分保住一类词的概率和保住类内身份。 |

## 六、怎样写论文的贡献

**已有结果能支持的句子。** 在一套四轮模型的冻结反事实中，固定第四轮可保留的新版本数，按当前注意力和按历史累计注意力选位，会给总体与低频目标带来相反的排序。这个分歧在另外两批序列上重复。交叉改变 K、V 的选位规则后，低频收益主要来自 V 选位。按正确词概率精确分解，这一收益来自分给低频集合的概率增加，组内正确词的条件损失未降低。更简单的对照只给低频词统一加输出分数，不改组内相对顺序。它在两批的低频损失降幅都更大。排序反转用新序列复核，交叉替换、概率分解和分数偏移是看到反转后的探索。

**值得检验的句子。** 能跨条件复用的前向信息可能需要保留，写入它的梯度却可能应按冲突分开。只有在同一个模型和同一批问题上，既验证可复用，又量到负迁移，并在同等旧知识保护下减少所需监督，才有依据写成学习机制或方法。

**需要主动避开的表述。** 本轮没有证据支持“首次给出 Common 定义”“首次分开 Attention”“首次按上一轮挑位置”“低频专门由 V 保存”或“已经提升数据效率”。上面 40 篇中未见与本次频率、前文出现、无重取、跨轮旧版本回退和更新代价完全相同的联合检验。这个范围不足以保证首创。

检索词包括 looped transformer、recurrent depth、KV replay、shared memory、query handoff、untied attention、selective refresh、cache eviction、token frequency、long-tail memorization、rare-task retention、entity binding、hierarchical memories、token frequency neurons、KV compression logits。以 arXiv 原文为主，另查作者项目及论文引用。只读摘要的工作仅作相邻定位。各项最后一列是本轮 AI 对我们实验的判断。
