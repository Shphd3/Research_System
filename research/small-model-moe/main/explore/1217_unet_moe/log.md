# 1217　用粗粒度条件组织 U-Net 内的匹配、传值与预测变换

[问题 12.14](../../problem_anchors/12_attention_update_allocation/subanchors/12_14_unet_moe_anchor.md) · [父问题](../../problem_anchors/12_attention_update_allocation/anchor_cn.md) · [实现](../../../../../Projects/small-model-moe/code/1217_unet_moe/) · [运行根](/data/250010109/MoE_Router/experiments/1217_unet_moe/) · [上轮任务和失败](../1216_causal_experts/log.md)

## 2026-12-17 03:55 UTC　先确定任务

材料是十份转写稿。用发言人标记溯源，文中的话只作研究背景。当前研究者指定 U-Net 主线。星宇做专家拆分与路由，睿钧负责 KV 对接。分工由研究者选定。继续已有 R17、F18 和本地作业，尚未开的输出端记忆扩展停止排入本轮。

| 转写稿 | 改变设计的内容 |
|---|---|
| [1211 主讨论](/root/.codex/attachments/1b414682-0e89-429b-a0a9-a5773a14f22f/1211-小模型训练9-主讨论-勘误转写稿.md) | 尚老师 03:30、04:45–08:15、11:14、19:37、24:20。先细到粗，再逐层返回。保留对应浅层信息，最终解码。多损失、循环、扩散属于候选。 |
| [1211 推导](/root/.codex/attachments/1b414682-0e89-429b-a0a9-a5773a14f22f/1211-小模型训练9-星宇理论推导-勘误转写稿.md)、[睿钧](/root/.codex/attachments/1b414682-0e89-429b-a0a9-a5773a14f22f/1211-小模型训练9-睿钧学长讨论-勘误转写稿.md) | 尚老师 04:57、05:57、09:41 要看门槛敏感性及真实条件。第二段 01:50–02:21 先弄清 U-Net 基线，MoE 与 KV 是开放问题。 |
| [1214 主讨论](/root/.codex/attachments/1b414682-0e89-429b-a0a9-a5773a14f22f/1214-小模型训练10-主讨论-勘误转写稿.md) | 振东 09:33 报告单纯嵌套 loop 未赢。尚老师 15:39–17:21 将 QK 匹配与 V 内容的信噪比作为猜想，16:39 明说解释未必对。18:23 基础知识决定组合如何分。19:11–20:18 降维、专家、减少干扰、学习率与效率。23:34 粗语境指导细粒度 attend。 |
| [1214 目的](/root/.codex/attachments/1b414682-0e89-429b-a0a9-a5773a14f22f/1214-小模型训练10-目的重述-勘误转写稿.md)、[Intuition](/root/.codex/attachments/1b414682-0e89-429b-a0a9-a5773a14f22f/1214-小模型训练10-Intuition-勘误转写稿.md) | 尚老师 00:34–01:45 以第十章首字解释跨尺度取信息。Intuition 01:00–02:06、08:19、09:55–10:25 表示依赖预测任务，不能用未来作条件。 |
| [1215 对接](/root/.codex/attachments/1b414682-0e89-429b-a0a9-a5773a14f22f/1215-会前对接-1.md) | 睿钧 02:32–03:05、06:10、08:09 和 15:38 指出从公共性质到具体分发之间缺一步。星宇 09:42–10:40 区分重复的逻辑和词频，追问 V。两人讨论不代表导师定案。 |
| [1216 星宇](/root/.codex/attachments/40521c73-934b-4b8f-8656-f076fd23938e/1216-小模型训练11-dxy-问题-勘误转写稿.md)、[主讨论](/root/.codex/attachments/40521c73-934b-4b8f-8656-f076fd23938e/1216-小模型训练11-主要讨论-勘误转写稿.md)、[类比](/root/.codex/attachments/40521c73-934b-4b8f-8656-f076fd23938e/1216-小模型训练11-神经元真实情形-勘误转写稿.md) | 星宇段 01:04、02:02 要讲清问题和结论。主一 06:57、09:44–10:09 用 Cluster 和 Nested 决定专家与门控，另一路压缩 KV，自选分工。主二 00:51、01:48–02:14 指明用 U-Net 做可证伪理想实验，逐步逼近真实，周五给结论。类比 01:44–03:00 的抑制与学习率是启发。 |

**继承的判断与风险，AI 判读。** [1213 出发点](../../research_notes/1213_attention_learning/README.md)和 [E07](../../experiments/08_common_tail_attention_overlap/E07_natural_bridge/summary.md) 要求学习率也设强对手。[E05](../../experiments/08_common_tail_attention_overlap/E05_v5_bridge/summary.md) 梯度重叠对分母敏感，[真实 QKV](../../experiments/07_frozen_context_kv/E02_qkv_interchange/summary.md) 有层间换号，[E09](../../experiments/08_common_tail_attention_overlap/E09_native_cards/summary.md) 不支持无条件减半 V。[E13](../../experiments/08_common_tail_attention_overlap/E13_first_read/summary.md)、[E14](../../experiments/08_common_tail_attention_overlap/E14_joint_roles/summary.md) 和 [E15](../../experiments/08_common_tail_attention_overlap/E15_record_scope/summary.md) 的线索是尽早整理记录。指定位置不具备部署性。S30/61 的多变换、S59 的联合更新、S48/51 的反事实可以借鉴。A17 的 SAE 和 A23 的直接替代反例说明可解释特征未必是更好的路由。旧任务已近天花板，不能把输出记忆的进步代替内部机制。

## U1　固定稀有分部物品对，改变公共别名关系曝光

事前 AI_PROPOSAL。工程预检再开发。[E15 资产](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e15.json) data_cl_e15_confirm_20261216_v1。只读复用 [E10 data.py](../../../../../Projects/small-model-moe/code/1215_common_guided_selection/data.py) 的世界、表和答案，[E11](../../../../../Projects/small-model-moe/code/1216_condition_loop/e11data.py) 的同表双问。[Neon 编码](/data/250010109/Research_System/.research/runtime/astra-neon/AN-7021121D64/handoff.md) 和独立公式核验。预检要求严格前缀因果、手算路由与梯度一致、分组无交集、频次表和答案逐项相同、优化器续接、有限日志与检查点一致，失败先修工程。

每个物理分部有两个等价的复合别名集合 A、B。四个前词各配一个后词，同一分部的两个集合每个单词出现率相同。第一阶段 64512 道常规题，H 在每个分部使用 A 共 4032 次，L 为 128 次，其余使用 B。两种训练只换称呼的第二词。随机置换世界内字典。分部、物品、表、模板、正确答案和全体单词频数不变。未出现的 32 个分部物品组合只在第二阶段引入。每个组合 32 题，均用 A。每 16 步每个组合增加 4 题。掺入的 7168 道 B 题两侧完全相同。随后再练 16384 道相同 B 题。所有额外 B 题均来自常规训练表。测验始终是新表。每题仅答案首词元计一次损失。有效词元与前缀计算量分开。

主指标沿用 E15。只换分部的一对、只换物品的一对分别要求两题都正确，再平均。第一阶段后零曝光单列，4 到 32 次八个点等权为学习曲线分数。末次后测低频丢失率、旧 B 丢失率与得分变化。若整组零曝光接近天花板，先裁定能否迁移。若只有初始优势，只能称零样本迁移。若 B 旧题尚未掌握，不能称保持成功。比较 U-Net 固定平坦 Top-2 与粗条件 Top-2，raw、aux、bal 均保留。增加局部或粗 QK、VO、联合时各有等预算对手。另保留同宽普通 Transformer 参照，其序列长度开销另计。所有训练从随机起点，不使用手写记录掩码、条件词位置、目标 ID、别名分组或专家标签。

开发优先 82400、82401。两级，宽 96，4 头，细粒度窗口 8，粗步幅 4，FFN 专家 4 选 2，每个宽 96。AdamW，批 64，基础峰值 .002，32 步预热，统一梯度裁剪 1。配对初筛只定下一步，不做显著性结论。H 高于最强平坦且差中差同向、旧 B 保留下至少 .90 时优先扩验。如果粗条件未带来改善，先把路由放到能影响检索的内部步骤，比较受条件选择的变换与普通门控。如果共同基线学不会，先检查表示和任务难度，以原始 E15 对照排除任务不可解。正式外推要用新随机世界、错配条件、单变换、等强步长和无目标标记的自然文本。

**资源。** 本地合成优先。正式远程按同一时段 Reserved 合计不超过 4，Spot 限 1 或 2 张 5090 小实验。03:52 复核 R17 pt-52m0j7bi 4×5090 Reserved 与 F18 pt-ot4ct6zr 2×5090 Spot 仍在用，未复投。

### U1 开发预检和小矩阵 · 04:02 UTC

[输入 82400 与 82401](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/build1.log) 分别 um1217_inputs_lookup82400、um1217_inputs_lookup82401，词表 75，前缀 46。[预检](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n65ind.log) 两设备各 343 个位置、全部前缀与 5 组梯度核对通过，AN-7021121D64 已验收落地。采用 [u1.json](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u1.json) 九种模型，每种 H、L 各两世界。1008 + 128 + 256 步。每阶段末保存，记录训练批目标和迭代损失，预检 8 步中途第 4 步存档、重放后 4 步要求模型和一阶二阶矩完全一致。相同温度、AdamW (.9,.95)，除归一化外权重衰减 .01，预热后余弦到 .35 倍。实际运行根 [u1](/data/250010109/MoE_Router/experiments/1217_unet_moe/u1/)。初筛不作确认。


### U1 数量核算与 U2 把专家移到匹配之前 · 04:07 UTC

[精确参数与矩阵乘](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u1_cost.csv) 由独立公式和 PyTorch 执行算子两路核对。每道题计一个 46 词前缀、监督最后一处。U-Net 两个路由版本各 278304 参数，选中训练 23996448 MAC，每个位置实际算四专家的掩码和全方阵参考 30740832 MAC。未含非线性、优化器和中间重算。普通三层参照 277920 参数，选中计算 32465952。三种路由均走各自统一的条件。偏置与辅助均衡 [4+4 步重放](/data/250010109/MoE_Router/experiments/1217_unet_moe/u1/smoke/82400_H_01_flat_bal_resume/restart.json)一致。

**U2 事前。** E15 人工绑定强，S48 同一记忆上多变换强，输出端不能决定第一轮内容是否可取。[A27](/data/250010109/MoE_Router/experiments/1216_causal_experts/a27_summary/summary.csv) 提示异词写入重要，原词自己重现不足以解释。保留条件 C 决定变换 D，用 D 改变 Q、K 或 V 的输入。候选把逐字表征 h0 送给 V，细节可原样保留。这个跨层短路不指定哪行相关。最强竞争解释是只要把 V 与混合表示分离就好。若平坦路由同样好，只采纳 V 信息源线索。若粗路由只在 QK 路径超过同来源平坦、仅加残差和改 V 路径，则优先测试它能否让低剂量例子更快学会。若仍没有联合能力，回到普通单别名的 E15 检查基本检索。

[U2 配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u2.json) 82400，H 和 L，同 U1 各阶段与分母。主项 nq 为 Top2 粗条件、选中分量用 S30 减均值后除以均方根（加 .25² 下限）再以 1/2 为中心缩放，不对结果额外截断。Top2 此式的范围在 0 到 1 之间，不能把它说成依赖负路由。比较 fq、fa、na、nv、nb、ns、nc，其他变体单列。所有同参数，未改变共享 O。AI 提案，[实现](/data/250010109/Research_System/.research/runtime/astra-neon/AN-B9157D3D0B/handoff.md)与[6 项单测及独立复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n66ind.log)通过。U2 起批量异步搬运到 CPU 后存档，以避免逐张量同步，工程预检继续要求中断重放逐位一致。


### U3 从第一条失败回到原任务 · 04:11 UTC

[U1 早期开发](/data/250010109/MoE_Router/experiments/1217_unet_moe/u1/train/82400_H_00_flat_aux/curve.json)。H 辅助均衡旧题尾声 25.04% 准确率、分部和物品双对均不足 .3%。无保持资格。[U2.0 高剂量](/data/250010109/MoE_Router/experiments/1217_unet_moe/u2/train/82400_H_00_nq/curve.json) 末尾新表 48.77%，物品双对 23.71%，分部双对仅 .63%。识别物品和识别别名之间已有缺口。不能比较早期额外收益。沿用 [E15 原始输入](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/build3.log) um1217_inputs_e15w82400、um1217_inputs_e15w82401，仅在开发 82400 先比较。用 E11 程序核对 65536 题及配对面板，完全相同的八轮、批 64、打乱与学习率重启，0 权重衰减，步数 1024、4096、8192 保存复核。U-Net 和专家架构均为新模型。原文章的四轮单头模型与当前模型只能作已有任务参照。[U3 配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u3.json) 预期若普通别名能解决则新词组或训练时长是主要障碍，再用复合别名的等长预算核对。若普通别名也不行，优先改绑定和读出路径，不做路由归因。


### U4　把物品和分部同时绑定到内容 · 04:17 UTC

U3 第一个模型[重放结果](/data/250010109/MoE_Router/experiments/1217_unet_moe/u3/train/82400_J_00_nq/curve.json)在 1024、4096、8192 步分别得到 0.84%、100%、100% 长尾双对。普通别名可解。还需比较平坦版本和同等训练长度。额外的一词使新题最后一词与物品相距 8，恰好超过 8 词局部窗，只能从粗支路直接获取该物品。此位置在旧题距离为 7。这一差别会混淆词组复杂度与可见性。

将常规预训练延至 4 遍，后续曝光不变。开发世界 82400，H 中每分部 A 共 16128 次，L 中 512 次。两边 B 对应 16128、31744 次。预训练 4032 步后两段各 128、256 步。记录曝光字段修为 tail_seen，此前曲线与计数相同键名时以 updates.npz 的 tail_count 为准。只作事前开发，不据此选最终结果。[配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u4.json)。先看旧题能否通过 .90，比较 flat、nested 和 post-FFN 相同条件，保持细层四头。考虑通用 12 词可学习因果核，在每一位置为 Q、K 汇集近邻信息。QK 初值复制而后可分化，纳入无核自由初始化与宽局部窗参照。若普通 U2 配方延长时间就追平，优先解释为曝光和优化。若加宽局部视野足够，继续用更小结构。若联合检索仍不稳，分离测试共享打分与独立头。不能把配方间初值变化归因于核本身。

[AN-EF6B7DECB0](/data/250010109/Research_System/.research/runtime/astra-neon/AN-EF6B7DECB0/handoff.md) [验收](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n67ind.log)。六项通过，独立 CPU、GPU 双精度核对 3、9 两种长度的输出、输入梯度、核梯度与因果性。


### U5　分开连接方式与路由收益 · 04:21 UTC

U3 在一个种子的原始单别名题中，[同样把专家移到 QK 前的平坦对手](/data/250010109/MoE_Router/experiments/1217_unet_moe/u3/train/82400_J_02_fq/curve.json) 第 1024 步已经全对。[普通平坦](/data/250010109/MoE_Router/experiments/1217_unet_moe/u3/train/82400_J_01_flat_aux/curve.json) 在第 4096 步 1.11%，6144 步到顶。上条只能作为可学性线索。[U4 的第一组](/data/250010109/MoE_Router/experiments/1217_unet_moe/u4/train/82400_H_00_nq/curve.json) 在 1008 步抽查 15.72%、2016 步抽查 100%，四遍常规后未见低频题就已 100%。不能用天花板差值证明条件有效。

[配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u5.json)。仍在开发世界 82400，回到一遍。保持编码侧四头和头内池化，解码侧将全部 96 维匹配打分后只作一次 softmax 对比四个 24 维头。同一前文既要找准分部又要找准物品，需要二者成立时，单次打分可能比相互独立取内容更快学会。若平坦也同样改善，归因于打分。若两路接近天花板，切到存在别名特例的真实变换任务。无核、自由初值、后置专家为参照。

QK 和 VO 两侧投影宽度各为 48/144、96/96、144/48。总矩阵乘固定。改变瓶颈和优化几何，不能直接视为测得有效秩。[AN-32A89CA880](/data/250010109/Research_System/.research/runtime/astra-neon/AN-32A89CA880/handoff.md) 与[独立测试](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n68ind.log)通过。CPU 与本地 CUDA 各核对六组。U4 和 U5 打分计时单列。评估脚本按逐题存档重算所有双对与遗忘，检查流哈希、曝光和起点。


### U7　共享的应是预测函数吗 · 04:30 UTC

U4 的 H 和 L 第一个 1008 步抽查点，旧题是 13.38% 与 99.61%。末次 [H 平坦](/data/250010109/MoE_Router/experiments/1217_unet_moe/u4/train/82400_H_01_fq/curve.json)、[H 嵌套](/data/250010109/MoE_Router/experiments/1217_unet_moe/u4/train/82400_H_00_nq/curve.json) 都已到顶。U5 [agree_flat](/data/250010109/MoE_Router/experiments/1217_unet_moe/u5/train/82400_H_01_agree_flat/curve.json) 与 [agree_nested](/data/250010109/MoE_Router/experiments/1217_unet_moe/u5/train/82400_H_00_agree_nested/curve.json) 在 H 的零次曝光 99.56% 与 14.34%。初步看，给路由额外加一次 C 有明显反例。U6 用较大条件矩阵完成上述检索诊断。U7 独立设计，先在本地开。

**要改变的决策。** 若同一模型既能拿常见规则回答从没学过的新问法与颜色的组合，又能对局部特例改答，才有理由把已学变换转到细粒度 Attention 中。最强竞争解释是只要换一下 Q 或者 V 的来源，统一的非线性变换足够。若所有版本都不能学旧题，先解决检索与优化。如果与有相同读取内容的平坦路由效果相同，拒绝固定粗路由的增益。若只在未见输入提高但例外和旧题受损，不作为最终候选。

**生成与验证。** [代码](../../../../../Projects/small-model-moe/code/1217_unet_moe/books.py) 保留 E15 全部原始分部与物品，仍须从四行检索。提问末尾替换为 For Metro send 这样的三词短语。要把检索的颜色按方案翻译成发货色。方案名随机，模型无字典。每世界四个随机父规则，每条规则有两个独立名字和一个子方案，子方案仅在 4/16 颜色改答。4 个见过的沿用色、4 个见过的例外色、8 个从未给子方案训练过的沿用色。给定原始颜色，各族答案互异。[新数据与独立逐行复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/books01.log) um1217_inputs_books82400、82401。上游 um1217_inputs_e15w82400、82401。逐题重建分部名、物品、匹配行、方案、答案，测试与训练表去重。

**固定与干预。** 先 64512 常规题两遍教本色。再 64512 个同源问题，39936 本色，其他 24576 按方案出题。H 世界的前两族分别 12160，后两族分别 128。L 交换，父方案样本位置相同，只有方案名和对应答案变，所有颜色的监督总数相同。每个模型内部也同时见两档频率。新方案训练完全一样，每族各 256 题，每个新方案×可见色 32 次，每 1024 题固定加 4 次，合计 1024 稀有、7168 本色。最后再 16384 道本色题。没有同一子方案在高剂量时多出现一次。输入 45 词，一个 CE 目标。E15 的表因果替换继续检查，额外只换方案。评价用 8192 个子问题、2048 本色题、8192 父问题。分别记录 0 次、4 到 32 次平均、32 次、恢复本色后，单独统计原先正确后来丢失。

**模型和主量。** [AN-6F6A3CE9E9](/data/250010109/Research_System/.research/runtime/astra-neon/AN-6F6A3CE9E9/handoff.md) [验收](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n69ind.log)。[配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u7.json) 82400 开发。8 选 2，AdamW、64 个目标/步。本色 2016 步、父族 1008 步，各自余弦，后两段学习率 .0012。主项 cf_read 使用粗 Q、细 K、词 V，路由只见 C，作用对象仅为 Attention 带回的内容。cf_fread 对照的路由看普通读后残差，cf_flat 和 mm_flat 同时把作用对象改作普通读后残差。控制反向、粗路由、普通 U-Net、原 E15 强平坦方式。主对比为 8 个未教沿用色只换方案的双对率，4–32 次均值。按相同族分别作 H/L 配对，再等权平均高减低，比较路由间差中差。例外、分部和物品双对、原始题及父规则保持必须并列。本色先过 .90，父族基础能力不足时不能声称复用已学规则。可比参数与 MAC、实际秒数单列。


### U3 一世界复核 · 04:33 UTC

[六模型同序重算](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u3/arms.csv)，[原始记录和资格](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u3_training/train_checked.json)，模型资产 um1217_u3，初值全量相同的 U-Net 五项。第 1024、4096、8192 步用完整题。普通平坦辅助均衡 0.71% → 1.11% → 100%，普通额外粗条件 0.73% → 0.78% → 99.83%，词 V 且专家前置 QK 额外粗条件 0.84% → 100% → 100%。词 V 的平坦路由，专家置前和标准置后均已在 1024 步全对。普通同宽堆叠 0.27% → 0.28% → 0.56%。不把弱堆叠的失败外推到其他层数或优化器。相同汇总 loss、训练时钟与初值在一世界支持 V 保留词信息的方向，未支持强制特定 QK 路由。


### U8　同一起点把读懂、迁移与保持分开 · 04:38 UTC

U7 首项 [H](/data/250010109/MoE_Router/experiments/1217_unet_moe/u7/train/82400_H_00_cf_read/curve.json) 与 [L](/data/250010109/MoE_Router/experiments/1217_unet_moe/u7/train/82400_L_00_cf_read/curve.json) 中，依次把前两族与后两族作为高剂量。未教子方案输入的换方案双对率，4–32 次均值分别 16.80% 和 42.92%，同一模型内低剂量均 0%。旧高频父方案双对由 100% 到 36.57% 与 37.79%，最后 12.01% 和 15.19%。低剂量父规则本身没有掌握。本色均 100%。只认定出现可检验的迁移迹象，不能区分“多给样本有帮助”与路由效应。

**前序与假设。** S61 的按问题变换在低曝光优于单函数，但 S64 直接减公共项没有通过。[CP-MoE](https://arxiv.org/abs/2605.20247) 用临时专家承接持续学习中的早期更新，[SETA](https://arxiv.org/abs/2606.07500) 区分共享与特定参数，并保护路由与权重。这里不用任务号或答案造路由，也不加新专家。AI 提案是让上下文中的新词先接通已有功能，少改变共用检索及内容传递。最直接的反例是只降低全局步长。另一个是保护了旧规则但学不了例外。

**本地分叉。** [配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u8.json)。从已完两个模型取 [um1217_models_u7_00_82400](/data/250010109/MoE_Router/experiments/1217_unet_moe/models/u7_00_82400/manifest.json)，输入 um1217_inputs_books82400。只续第 3025 到 3408 步，沿用起点、Adam 一二阶量与计数、随机状态及训练序列，切换前曲线来自原始存档。第一项重放要求源轨迹每次更新和最终权重相同。学习率 0.0012 乘各组系数。先试统一 .1/.25/.5/1/1.5 倍，再分别慢 QK、VO、专家、路由或主干，和快词嵌入。token 组一律包含整张输入表，没有给哪些词应该快的标签。主要候选 token 对比统一，作用于全部位置的步长而非定制字表。两顺序平均，先看 H 侧原方案最终 .90、本色 .90，末次新例外和未教色、曲线与差中差一起报。若只调整全局就追平，不支持拆分；若保住父规则但学不会例外，下一步考虑兼容性控制下的部分专家更新。切换点为数据生成器预先指定，部署有效性需另验。


### U1、U2 汇总与方向选择 · 04:39 UTC

[U1 的 36 模型](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u1/arms.csv) 与 [U2 的 34 模型](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u2/arms.csv) 已登记为 um1217_u1 和 um1217_u2。完成全量曲线复算和事件、预算、哈希核对。U1 的任一学习期平均不超过 .374%，开始前旧题最高 .317%。U2 最好 H 的 nstd 12.88%，分部 .677%，物品 25.09%，末次旧 B 13.19%。两组均没有达到旧题前提，零次或曲线升高不能当作联合规则复用。[S51 与 A16](../1216_causal_experts/log.md) 会改变预期，交换需求时答案随之正确切换只是功能可学的证据，尚不能证明门控或单个特征决定了答案。


### U6　换两个开发世界鉴别跨尺度的方向 · 04:40 UTC

[U4 四遍普通窗口、无核、自由初始、专家在 QK 前](/data/250010109/MoE_Router/experiments/1217_unet_moe/u4/train/82400_H_02_nref/curve.json) 结束仍只有 12.87%。U5 的联合头与额外的粗条件差异很大，U7 的粗 Q 和细 K 初步使本色题更容易学会。U6 使用 [82402、82403](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/build0203.log)，资产 um1217_inputs_lookup82402/3，避免复投 U1–U5。每阶段仍 1008 + 128 + 256 步，批 64、有效目标 89,088，余弦、预热和 8 个曝光点同 U1。[36 项配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u6.json) × 两剂量 × 两世界共 144 个小模型。高低剂量和异种子都只供开发。

**决定性比较。** cf_qk 用 C 构造 Q、F 构造 K，C 路由决定 D 同时进 QK，V 保留逐词内容。先与 cf_direct 对比，隔离路由作用。与 fc_qk 比方向，与 mm_c 比合并后再匹配，与 cf_vo 比转到传值侧。cf_read 仅变换读到的内容，与 cf_fread 比条件，与 cf_state 比作用对象。最强无条件竞争者 joint_aux、joint_bal、joint_raw 列入绝对收益门槛。[核算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u6_cost.csv) 同结构等参等算量，带 12 词局部核者多 .83% 参数和 1.33% 理想训练乘加，增加的部分优待联合匹配强基线。若 cf 方向随路由重复而 cf_qk 不胜 cf_direct，则只把跨尺度方向带到下一步。只有高剂量绝对表现、差中差及旧题 .90 都成立才扩验组合。若同剂量在新世界换号，优先选择稳定查表基础与 U7 的直接功能测试。小试阶段只在 F18 已释放后提交。

```yaml
execution_surface: acp
resource_profile: 5090-2-spot
image_id: shphd-lite-0911
env_layer: dense_baseline_torch280_cu128_py310 + 1215_attention_update_allocation/env/runtime.tar
```

复用用户授权，所有 Reserved 合计上限四张。Spot 小试总量上限两张 5090。单节点各卡单独训练完整模型，DP=1，更新无累积。Codex 01a27e01-aa37-7fb2-9715-8db9f5cfade0 监控。[执行目录](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u6/)，代码、配方与本记录在 release 冻结。提交命令 `SCO_PROFILE=5090-2-spot bash Projects/small-model-moe/code/1217_unet_moe/launch.sh u6 dry` 审核后 action 设 submit，远程 job.sh 240 分钟超时。核验 acp_receipts 及 pod，results 的 devices、checked、smoke、train、DONE。每个模型 8 步小试，首项 4 + 4 模型与 Adam 逐位重放。正式状态需全量 loss、梯度、负载、Token、TB 和检查点验收，任一非有限、哈希或恢复失败均不通过。目标轴与更新轴见每模型 tensorboard。损失以所有有效目标加权，同步报告 CE 和负载正则，预检和评估不计入训练量。恢复只重跑未完成部分，保留已有证据。


F18 pt-ot4ct6zr 于 04:44:59 UTC 完成，SCO 状态 SUCCEEDED。核对 [资源](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u6/release/active.json) 此时仅 R17 4 张 Reserved 运行。U6 [计划](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u6/release/plan.txt)通过，已按相同代码与配置提交 [pt-z4oo7cdg](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u6/acp_receipts/submit-um17-u6-20261217T044521Z.json)。

### U9　同一次调参机会也给强平坦版

[U7 粗路由与强平坦路由](/data/250010109/MoE_Router/experiments/1217_unet_moe/u7/train/) 在同一 82400 的双向对换。本色与高频父方案预先都到 100%。粗 Q 细 K 且只变换读出时，coarse 对 flat 的未教色换方案双对，学习期均值 29.9% 对 28.5%，32 次时 35.3% 对 52.7%。例外 88.5% 对 96.7%。父方案最终 13.6% 对 27.5%。二者均不满足保持要求。不能用前者和未学会本色的 mm_flat 作唯一比较。U8 重放两个剂量逐更新和最终指纹相同。统一 .1 倍初看只保留了部分公共题，没有学会例外。

[U9 配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u9.json) 从两个 cf_fread 检查点 [um1217_models_u7_02_82400](/data/250010109/MoE_Router/experiments/1217_unet_moe/models/u7_02_82400/manifest.json) 和 um1217_inputs_books82400 继续。U8 与 U9 的阶段、曝光、24 种步长全部一一对应。相同判据。主比较各自最强共同步长与 token，及在保持门槛下选出的所有候选。若两边均因快词更新改善，且平坦保留相似，则先吸收优化经验，不宣称路由优越。若两者都有取舍，继续同一骨干内把两个专家的选择任务分开。若 U8 优势稳定，必须再过新种子。

04:45 UTC。


### U10　粗层和细层各选一次 · 04:49 UTC

U8 在 82400 两种对调，统一 .1 倍，旧高剂量方案最终双对 85.6%，对新方案例外在学完时双对 0%。仅快词嵌入也有强烈的换号。旧规则与新例外需要能分开改变的内部计算。AI 假设是让 C 负责选择一种可复用变换，同时允许读回内容引导另一次选择。若只把专家分成两组，两个选择都用相同输入也一样好，就不把收益归给两种输入。若自由竞争更好，放弃固定分区。

[U10 本地开发](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u10.json) 完整重训同 U7 82400 H/L，沿用 um1217_inputs_books82400，高低频父规则和新方案、曝光及保持面板不变。第一组 4 选 1 读 C，第二组 4 选 1 读注意力后的状态。两者仍对同一读回内容作用。对比两组都用 C、都用普通状态、放开两组全局竞争、乘性条件和 sigmoid。U7.0/2 是同初值且无强制分区的原始参照，再补齐 raw 与 bal。每半独立概率拼接，均衡式保持总概率为一。主指标是高剂量未教色的换方案双对曲线，先要父和本色保持 .90，例外不能明显倒退。不能依据两组的名称宣称已经学出公共/细节分工。[实现](/data/250010109/Research_System/.research/runtime/astra-neon/AN-4219CB6491/handoff.md) [五项测试和独立复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n70ind.log) 通过。

**收尾恢复。** U5 28 次正式训练已全数完成。启动器执行时原地写入加长的资产检查，bash 在旧偏移上读到残行 ecipe.json，退出码 127。冻结目录训练模块未修改。改用原子替换与外层函数。仅允许完成项核对原始清单、步数、哈希后补 DONE 与登记，重放验证和复算同原流程。U4、U7 也在更新前已启动，同样在收尾时检查。[U5 日志](/data/250010109/MoE_Router/experiments/1217_unet_moe/logs/u5.log)及[验证](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u5repair.log)。


### U11　同样预算下的随机旧题回看 · 04:51 UTC

**AI 提案。** 新规则到来时要保留旧规则。竞争解释是只需让旧规则继续出现少量次数。完全断开旧规则也许使衰退被夸大。U8 和 U9 的同起点分叉已重现。高剂量父规则末次保留、例外学习和未教沿用色都要好。若相同旧题回看使平坦与粗路由都好转，只采纳数据组织结论。若只有更强的旧题干预才能保住父方案，却不能保留新方案，继续考查功能性训练信号。若粗选择有稳定增益，仍须验证独立世界。

[粗](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u11c.json) 和[平坦](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u11f.json)延续 U8、U9 同起点。分别 um1217_models_u7_00_82400 和 um1217_models_u7_02_82400，输入 um1217_inputs_books82400。不增加目标数。每 1024 题替换 32、128、384 道本色题，用相同随机索引从本次模型见过的 64512 道父方案阶段均匀有放回抽取，抽取池中也有 39936 道本色，主档为 128。每档统一 .25、.5、1 倍步长，0 回看复用 U8/U9。高低两臂的旧题索引、分部、物品和表相同，方案与答案因原分配而变。故剂量差在新题阶段仍会被维持。不能用它代替后段完全相同的 U7–U9 估计。长尾 1024 题不变。冻结每条流的全序列哈希。额外父经验计数来自实际抽样。按新训练和复习的绝对效果定去留，不在看过结果后把最好的比例称为事前主项。

**U5 收尾。** [验收](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u5_training/train_checked.json) um1217_u5，28 个正式，均从原物完成登记及复算。[结果](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u5/arms.csv) H/嵌套时，48/144、96/96、144/48 的 A 为 99.19%、15.72%、13.88%。48/144 的开始前旧题只有 85.57%，未过 .90。结构宽度不等同于实际有效秩，需换种子并保持相对投影尺度再下结论。


### U4 核查 · 04:58 UTC

[18 次重算](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u4/arms.csv) 和[收尾](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u4repair.log)。U4 在最后一个完整 checkpoint 后出现记录过的入口残行，按 U5 相同方案核对和补登记，um1217_u4 通过。用可学习的近邻匹配和前置条件变换，nq 与 fq 在高相关旧题下都在给新题前就达双对 100%。把变换放在检索后，低剂量 fa 为 94.07%，na 为 49.05%。自由初值且没有近邻支路，扩大窗口后仍在 13% 附近。说明有可行的寻址构造，本例的首个版本没有给额外粗路由留下判别空间。未归因为 Nested 优势。U6 将在新世界复核。预备 E15 未用世界 82404–82412 的同构合成输入，不看模型结果。[原始输入核查与构造](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/build0412.log)。

### U8、U9 中间观察

82400 H/L 对换，粗和平坦各自 3024 步原优化器的对照能精确重放。U9 中 token（词嵌入乘 2，其余 .1）把平坦 cf_fread 的未教色双对曲线 28.5% 提至 69.9%，原父规则末次 89.4%。新例外在新题阶段结束 68.6%，复习后 30.4%。这是需要保留的强对照。U8、9 的步长方案都知道新阶段起点，不能直接当成无阶段标记的在线学习法。检查收尾工具时修正 remote.py 内新旧分叉的 stem 索引初始化先后，在所有分叉核验前统一用剂量区分来源。未改任何训练数据和预测。


### U12　让路由知道哪些预测变换更合用 · 04:59 UTC

**AI 事前。** S30/59/61 的有效路径是读到同样的东西，可以据不同需求改变预测。U7 的粗 Q 细 K 加读回变换支持继续测试。U8/9 显示只调词向量步长就是有力对手。给 C 或普通注意力后状态打分的路由器显示同一输入处各变换对真实下一个词的解释力，预计可以更快认出未教过的沿用色。[反事实选路研究](https://arxiv.org/abs/2605.07260) 在冻结模型里比较实际选路和替换。这里改用于训练，只对最后层、单个专家做试算。是否能教会 Top-2 组合需要验证。

[U12f](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u12f.json)（um1217_models_u7_02_82400）和 [U12c](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u12c.json)（um1217_models_u7_00_82400）。本地单卡分叉，um1217_inputs_books82400，同 U7 的 3024 步权重、优化器、双向曝光。与 U8/9 相同的 orig 路径须精确复现。保持 CE、.01 辅助负载。令 a_e 为在 attention 状态仅加 E_e(read) 后，用原输出头得到正确词的对数概率。t 为以 softmax(a) 作固定目标教 router 的交叉熵，s 为该目标在批次中整行错开一位。l 用负 logsumexp(log p_router + a)，m 去掉 router 换均匀先验，二者反传到专家和主干。都没有新参数、缓存或架构输入。主项为 token_t 对 token_s 和 U8/9 token，系数 .3。对比 token_l 与 token_m。补充温度 .3 权重 .1，潜变量权重 1；orig 不变步长，joint 用 token+专家 .5 且回看档 128。每个模型在每步全批最后位置计算，额外代价单记。所有列沿用 [U7 统计](../../../../../Projects/small-model-moe/code/1217_unet_moe/book_score.py)。先过两臂旧题 .90，检查 joint/late 例外，再看 H 未教色曲线及 H−L，若差异仅来自错配恶化或常规损失权重调整，不认为发现了有用功能。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-E661B89869/handoff.md)、[逐个强制选路的独立检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n71ind.log)。


### 已结束的 U7、U8、U9、U11 · 05:06 UTC

[U7](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u7/worlds.csv) 20 项正式，纠正已记录的收尾偏移后[核验完成](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u7repair.log)。[U8 粗路由](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u8/worlds.csv) 和 [U9 普通路由](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u9/worlds.csv) 各 48 条续训完整轨迹，U9 的 e05 在高剂量未教色 AUC 69.2%、末次未教色 87.0%、例外 84.3%，但老方案两臂较低者只有 68.6%。仅放慢 QK，U9 的 H AUC 38.7%，仅放慢 VO 为 15.4%，同时放慢为 37.2%。对应末次 H 例外 51.1%、89.0%、97.0%。不能推出固定比例最优。[U11 粗](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u11c/worlds.csv)和[平坦](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u11f/worlds.csv)，各 18 项验证。主档 orig_128 回看后，末次 H 老方案双对均值分别 97.6% 和 98.1%，两臂各自皆超过 .90。平坦在 H 例外上从新题末 98.8% 到末次 0%。[逐条](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u11f/arms.csv)。回看可以保住回看的规则，不能证明机制独立保持了例外。

[U6](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u6/acp_receipts/states/) pt-z4oo7cdg，05:03:35 运行，[实际两张 RTX 5090](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u6/results/devices.csv)，36 项预检。82402 H 的 00 和 01 均跑满 1392 更新，89088 个目标，开头 NLL 4.31274 和 4.31616，final.pt 两份均与登记相同。

### U14　平坦与粗条件各自的写入幅度控制 · 05:06 UTC

**AI 事前。** 旧假设的另一面是按需学习。若新规则学会后，仅做本色题也因接近正确的微小梯度持续扰动共享特征，可以给 AdamW 分母设较高下限，减少在这些方向上的相对步长。[近期漂移控制工作](https://arxiv.org/abs/2611.10655)说明优化器是独立解释，这里不复现该算法。如果保持以丧失新例外为代价，不算过关。如果廉价控制通过，则所有新结构需要与其比较。无论如何不从性能倒推已验证具体梯度机制。

[U14f](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u14f.json) 和 [U14c](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u14c.json) 继承 um1217_models_u7_02_82400、um1217_models_u7_00_82400 和 um1217_inputs_books82400。完全相同的 3024 步分叉与 384 步后续数据，无回看。开发世界只筛选。比较 epsilon 从 1e-8 到 1e-4 各十倍，原始对照同 U8/9（split 新增不和旧项作单因素比较），统一步长、token、e05、token_expert、fast 及额外分开的 decoder VO。主比较 e6 与 U9/U8 e05。继续只用未教 H AUC、H−L 及新题末和复习末的例外双对，同时最差老方案 ≥.90。


### U13　同一专家内保留内容通道，语境控制其余通道 · 05:08 UTC

**AI 事前。** U7 只吃读回值有效，U10 暂未支持强制分半选，U11 显示会用公共变换后仍有覆盖例外风险。在不增加一次矩阵乘预算的情况下，普通路由 Top-2 保留，用粗语境控制每个已选择变换中一部分通道。R 是读回值，C 是到此时为止已完成的块语境。每专家由 GELU(RA)B 与 (RV ⊙ SiLU(CW))O 相加。让 R 也产生门是同成本的普通门控。让注意力后状态 X 产生门，检验有了局部条件是否还需要粗条件。若粗条件没有同时超过这两者且保住旧题，不接受额外粗门产生了可用的嵌套分工。若改变了 H 和 L 同样多，只采纳一般结构改进。

[U13 本地开发](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u13.json)，um1217_inputs_books82400，19 组 H/L 对换。训练数据与 U7 完全一致，至 3024 步采用 U7 的设置，后续统一 U9 e05（词嵌入 2，专家 .5，其他 .1）。replay 同 U9 e05 必须复现。其余比较在专家内改权重用途。主比较 context 对 self、local、replay。48 条常规加 32 条语境通道，2×48 + 3×32 = 2×96，保持参数张量和矩阵乘，另比较纯门控 64、不同拆分比例、条件来源、激活、Top-1/4 稀疏和负载。普通全局路由为主，controller 另用粗路由。验收同 U7，记录 H AUC、H−L 的改变、两臂旧题、例外新题末和复习末。只有确认同等起点才对归因下判断。学习率知道阶段，尚未到自然训练。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-647A096DDB/handoff.md) [独立复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n72ind.log)。


### U10、U12 结论及容器切换 · 05:16 UTC

[U10](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u10/worlds.csv) 两组各选一，roles H 未教色曲线 20.7%，末次高剂量父方案 31.0%。free 26.5% 和 37.8%。普通单池 cf_fread 无均衡 43.4%，辅助均衡 28.5%，偏置均衡 19.1%，均没有保住旧题。强制组别没有解决问题。[U12f](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u12f/worlds.csv) 主项 51.3%，错位 48.7%，原方法 U9 token 69.9%。[U12c](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u12c/worlds.csv) 10.8%、3.9%、15.3%。单专家反馈在 U12f 的回看版本低于错配，未作为改进采纳。单次前向试算额外 213504 MAC，推理不变，训练理想选中口径 +0.91%，联合反传 +2.72%。[计量](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u12f_cost.csv)。

05:12 UTC，开发容器重建。U10 已登记，保留[中断核验](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/u10/partial_audit/)，按未改数据重验，全数通过。U13 保留 3 条，U14f、c 各保留 21 条，校验冻结源和已完成项，按各自配方从未交齐的项继续。[中断副本](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/)含清单和检查点，后续日志为 checks/u13recover0515.log、u14frecover0515.log、u14crecover0515.log。原 S63 的 W84、88 已各交 4 个，沿原脚本保留后续跑。远程未受影响。自然语料用[相同数组的只读视图](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/reused_natural.log) um1217_inputs_dclm、um1217_inputs_wiki，对应 ce1216_text、ce1216_corpus_wikimix。

### U15　在新世界定位粗查询、低层键和专家内容各自的价值 · 05:16 UTC

**AI 事前。** [U7](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u7/worlds.csv) 发现粗查询 C、浅层键 F、直接传值、变换读回内容能拟合父规则。U9 通过步长进一步提高未教色双答。反面是 U6 初步表明，近邻匹配加普通路由也有很强的学习能力。U10 强制分区及 U12 辅助专家反馈均未过。判别性的结果是 cf 在相同更新规则下，是否比 ff、mm、fc 及强平坦参照更好。若 cf 和 mf 类似，优先保留细 K 与读回通道，不能推断必须完全交给粗 Q。若 cf_c、cf_n、cf_p 没超过 cf，不再把路由多读一遍 C 说成有效。若旧题不达标，结果只作开发依据。

[配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u15.json)取未训练过方案的 82401–82403，um1217_inputs_books82401–03。输入文本、训练、标签、外推定义和统计同 U7，所有臂在 3024 步后统一词嵌入 2、专家 .5、其余 .1，至 3408 结束。每个世界两次交叉曝光，共 180 条，不带回看。30 个模型中 27 个精确等参等 MAC（354432，训练每预测题理想选中 23576832、实际掩码矩阵 40090176），3 个带近邻匹配的 joint 对手分别 356736、23887872、40401216。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u15_cost.csv)。同训练流、同形干线初始化和有效目标，注意跨设备不承诺逐位相同。对照留无负载与两种均衡，普通 FFN、仅换 V、仅换专家输入、匹配条件与方向反转。主比较 cf 对 ff、mm 和普通 std_aux；检验高剂量未教曲线和 H−L，再分开两个阶段的旧方案、新例外。联看各自最差臂。三世界用来筛选，不以参数量或单个种子胜负作科学验收。只在前一对 Spot 终态后运行。

```yaml
execution_surface: acp
resource_profile: 5090-2-spot
image_id: shphd-lite-0911
env_layer: dense_baseline_torch280_cu128_py310 + 1215_attention_update_allocation/env/runtime.tar
```

复用用户授权，所有 Reserved 合计上限四张。Spot 小试总量上限两张 5090。单节点各卡单独训练完整模型，DP=1，更新无累积。Codex 01a27e01-aa37-7fb2-9715-8db9f5cfade0 监控。[执行目录](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u15/)，代码、配方与本记录在 release 冻结。提交命令 `SCO_PROFILE=5090-2-spot bash Projects/small-model-moe/code/1217_unet_moe/launch.sh u15 dry` 审核后 action 设 submit，远程 job.sh 240 分钟超时。核验 acp_receipts 及 pod，results 的 devices、checked、smoke、train、DONE。每个模型 8 步小试，首项 4 + 4 模型与 Adam 逐位重放。正式状态需全量 loss、梯度、负载、Token、TB 和检查点验收，任一非有限、哈希或恢复失败均不通过。目标轴与更新轴见每模型 tensorboard。损失以所有有效目标加权，同步报告 CE 和负载正则，预检和评估不计入训练量。恢复只重跑未完成部分，保留已有证据。


### U14 结果，U16 从粗查询 U-Net 上检验保持 · 05:28 UTC

[U14f](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u14f/worlds.csv) 与 [U14c](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u14c/worlds.csv) 各 25 个设置，没有一个在 H/L 两向都达成老题 .90。分母下限 1e-6 的平坦与粗路由最差臂保持 67.9% 和 65.2%。[U13 续训核对](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/) replay 与 U9 e05 同两臂从头与 3024 分叉的续训权重、逐步损失和学习率相同。

**AI 事前。** 粗语境决定查询，细键匹配，只对读回的内容做变换。若共用变换的多个专家合力给出旧答案，保留其联合响应方向，有机会让模型利用其余方向学会例外。相关先例 [GPM](https://arxiv.org/abs/2103.09762) 用激活子空间约束梯度。本试验保护的是完成 AdamW 后的实际更新，允许不同专家相互抵消。取已见历史前缀 4096 条，不看答案或分组。令 z 为最后位置各专家输入经第一层和 GELU 后分别乘 Top-2 路由系数的串接。用未中心化主方向 U 保护 W2，ΔW 减 U(UᵀΔW)，相对同一个初始 W2 算。固定此前见过的嵌入行，新词 LR ×4、W2 ×1，其余为零。阶段时点已知，新词特例不直接外推自然文本。若主比较没有胜过仅新词、相同步长无投影、随机子空间和分开保护，不能归因于联合响应。若只保持旧题，新例外丢失也不能判胜。

[U16f](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u16f.json) 与 [U16c](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u16c.json) 取 um1217_models_u7_02_82400 和 um1217_models_u7_00_82400，um1217_inputs_books82400，本地各 34 组 × 两臂，从 3024 同一点做 384 次更新。先原样重放，另要求 shadow 与 free 同结果。主秩 64，按联合、各分块择优、均分、打乱槽位、随机对照，8 到 192 只作筛选。剂量、旧题和新例外判据沿用 U7，优先同时过两个方向最差旧题 90%、高剂量未教曲线、高剂量例外双对与复习后双对。与原版同参数、同推理、同梯度前后向。额外 4096 前向和 CPU 分解，K=64 时续训阶段每题另 147456 MAC，相比选中计量 +0.63%。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-9B88B45C96/handoff.md) [独立反例与图重放](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n74ind2.log)。


### U6、U13 结果，U17 同一头内联合匹配 · 05:33 UTC

[U6](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u6/arms.csv) 144 次完成，[平台和核验](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u6post.log)。两个世界高剂量下，cf_qk 的 82402 曲线 13.02%，普通路由、局部地址、复制初始化和球面读出的 joint_aux 却到 99.98% 和 99.99%。后者在低剂量一个世界为 99.89%，另一个只有 0.22%。不把单次差距解释成普遍获益。[U13](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u13/worlds.csv) 门控未过。粗门、局部门和保留无门的 H 未教曲线分别为 50.7、47.5 和 69.2%，最差臂的旧规则为 23.7、75.1 和 68.6%。[U16 预览](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/partial16a.log) 旧题保住时例外几乎丢尽。

**AI 事前。** 同一头内一段用粗查询匹配细键，另一段用当前细查询匹配细键，投影宽度总和不变，两个分数相加后再归一化。两个单独注意力分布相乘再归一化也给出同一答案。允许模型从预测误差决定各段的方向和信号大小。若 U-Net 缺少的是最后几个词与上层语境的共同约束，这会超过全粗查询、全细查询与先混合再查询。如果提高只来自改专家输入或者阅读收益消失在别的世界，不采纳联合匹配的解释。

[U17](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u17.json) um1217_inputs_books82400 本地开发，22 模型×双向。数据、初始化、阶段、代价和评分同 U15。主比较 q 对 cf、ff、mf、mm，联合分数对调两段作为敏感性检查，qk 改粗键，qv 改传值，qe 改专家输入。split 对应每步都留细节通道的组合版，要超过 split_ff 与 split_mm 才能确认粗查询有用。其余是宽度、路由、负载消融。未教曲线、H−L、例外和保持同时判断。一步一表，训练时无标签门控。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-F1E0581207/handoff.md) [独立等价验证](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n75ind.log)。

### N0 自然文本工程检验 · 05:33 UTC

[最短流程](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n0.json) 复用 um1217_inputs_dclm、ce1216_text。仅本地短程工程测试。两种随机起点和顺序，258×256 有效目标，9 次更新，最后只剩两篇，不能让其余 30 条空样本进入路由负载。用前 128 篇 dev 重算，核对种子与训练流、最终 token 数、最后 LR、原始损失、偏置、图重放。若数据流相同或汇总与逐词位置不符，先修复。所有数字禁用于科学比较。


05:34 UTC 运行前预算核算与模块验收收尾撞时。[U17](/data/250010109/MoE_Router/experiments/1217_unet_moe/logs/u17_preland.log)、[N0](/data/250010109/MoE_Router/experiments/1217_unet_moe/logs/n0_preland.log)、[N1](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n1budget_preland.log) 在 import 前结束。没有启动训练，核对文件一致后重新核算。


05:35 UTC [U17 第一次](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/u17_alloc/u17.log) 在第一个模型 3024 步后分组断言失败，无一交齐。为 U16 新增 W1 和 W2 步长后，合法键漏了父组 experts。并集校验修复，回归覆盖父组、子组优先级和未知键。前一份 U15 冻结源在变更之前，无此项影响。保留第一次清单、全部预检及中间权重。重跑对比至同一步的模型指纹，不使用失败尝试做筛选。


### U16 结果、N0 工程核对、U18 极少量复习 · 05:38 UTC

[U16f](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u16f/worlds.csv) 和 [U16c](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u16c/worlds.csv) 的四对 shadow 和 free 最终参数及逐步损失负载等完全相同。跨两剂量 23/34 和 20/34 组过保持。联合投影使两者的高剂量父规则复习末双对 100%，例外只剩 1.1%、0%。平坦路由放开原词表并更新 W2 时未教曲线 70.0%，复习末例外 70.3%，最差父规则 71.3%。投影没有同时解决学习与保持。U17 失败前和重跑的 3024 步检查点文件散列相同，9f3d9628 开头。[回归测试](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/test_alloc2.log) 用张量学习率，与实际训练相同；初版测试误用浮点数。N0 首次复核在登记结束前找不到新 ID，登记后[通过](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n0audit2.log)。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-F4F23A686E/handoff.md)、[独立逐词复核](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n76ind.log)、[计量，非质量结论](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n0/cells.csv)。训练 258 行，每行 256 个有效目标，8 个整批加两行，66048 目标，复算实际序列、末步学习率和 128 行开发计数正确。

**U18 AI 事前。** U11 只试了统一步长复习，U16 说明把全部旧输出锁死可能太强。为最有效的 U-Net 试少量旧样本加不同步长。若 U9 增大方案名更新并降低专家学习率后，少量混合旧题即可保住父规则又保住例外，则这是必须打败的简单基线。若例外再次在后期复习中丢失，改为学习能区分不同规则的特征和变换，不把严格投影当主线。

[U18f](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u18f.json) 和 [U18c](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u18c.json) 同 U16 输入、分叉、两次换位。各 33 个设置。每 1024 题在身份题中取 0、1、8、32 或 128 题换成均匀重抽的父阶段样本。稀有题位置、数量、总训练量不变。记录实际额外 H、L 各自曝光。主比较 e05_8 与 e05_0、single_8、high_8，另看 token、e10、e25、移动词表和单独改变解码 QK、VO 倍率。以 90% 保持门槛、H 未教曲线、H−L 及例外两阶段双对评估。不同复习量间 H−L 的公共剂量也有变化，不能作同一数据的纯结构比较。


### U19 粗条件共享，细节各自修正 · 05:43 UTC

**AI 事前。** 若一个新方案只在少数输入例外，整层 Top-2 可能迫使它更换整套计算。把每专家的 96 个隐藏通道分为四组，每组仍然 8 选 2。前一半路由权重根据粗 C 给各组同一批候选一个初分，后一半按组用当前状态 X 或读出 R 修正。每个通道组只需改自己的选择，权重和变换仍由交叉熵学习。若独立分组、共享 X 初分或全体复制一份选择可以追平，则对该粗条件不作收益归因。[Grouped MoE](https://arxiv.org/abs/2611.36205) 中各组有独立路由和专家；本试验在原矩阵内部按隐层分配计算，并直接比较共享初分来自何处。没有硬编码哪些方案属于同一类。

[配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u19.json) um1217_inputs_books82400，24 模型×双向。日程、H−L、旧题和例外门槛同 U17，U-Net 的 Q 来自 C、K 来自细层、V 来自词，路由负责变换读到的内容。主比较 cs 对 ind、ss、flat。其他有 2/8 组、非状态输入、粗细不同尺度、无负载和偏置均衡。组负载辅助项取组内计算再平均，偏置用跨组均值。选中通道和矩阵乘数不增，组内 Top-k 次数增加。BF16 在 W2 前加权与 W2 后加权可能不同，保留本实现 flat 同顺序基线，不能把浮点路径改变当结构提升。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-A25623C67B/handoff.md) [分组手算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n77ind2.log)。


### U17 和 U18 总结，U21 检验双条件 · 05:49 UTC

[U17](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u17/worlds.csv) 原主比较为负。q 的 H 未教双答曲线 38.2%，低于 cf 69.2%、mm 45.1%，并且旧题起点未达标。22 组全都没有过 .90 保持。探索发现，同一注意力头联合粗细查询，路由也用 X 加归一化 C，q_n 在 H 为 84.0%、L 为 0.4%，例外新题末 97.7%，复习末 80.7%。最差侧父规则保持只有 75.1%。[U18f](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u18f/worlds.csv) 和 [U18c](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u18c/worlds.csv) 分别有 13 和 9 项通过保持，然而 U18f 的 e05_8 新例外复习后 36.4%，e05_32 为 2.9%，e05_0 为 84.3%。加速 VO 后 vo_8 曲线 76.2%，例外两阶段 99.8% 和 1.4%。单靠复习不能解决问题。

**U21 AI 事前。** 若 U17 后验发现可复现，粗条件在同一头内指导查询，并在路由指导变换，应在新抽的 3 个世界优于仅一处使用。反例是只对 82400 的一次分配有效，或重新排列通道就消失。不能因为纯细查询没有学好旧方案，就认为粗条件促进知识迁移。

[U21 预定](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u21.json) 本地合成，um1217_inputs_books82404、05、06，3×20×2，日程和步长同 U17。主比较 q_n 对 q、cf、cf_n、mm、mm_n；ff、ff_n 判别细条件；把粗细通道对调 reverse_n 检验初始化敏感性。保留普通 U-Net MoE 和同读出口径 cf_state 各三种均衡与 joint 强对照。牛刀小试不外推。H 和 H−L 同向，逐世界同时看保持和例外，只有达到旧题起点才解释迁移。三个世界作为开发复核，82407–12 留给后续独立比较。


### U20 让跳连修正读回的值 · 05:50 UTC

**AI 事前。** U16 将整组旧变换固定会连带阻断新学习。改成保留原有变换，粗查询拿回 A 后，先让细支路 F 提供一笔只在特定上下文起效的修正，随后向原路由器和原专家送入修正后的内容。即 δ = W₃(GELU(W₁ norm(A)) ⊙ W₂ norm(F))，W₃ 初始为零。W₂ 的更新后正交于此前所见 F 的主子空间。令它在旧例上近似不生效，但允许新的输入改变读回。若等秩随机投影、同源门或无乘性结合也能追平，则不主张方向选择或交叉条件起关键作用。若只有窗口词均值通过，必须检查是否依赖新词，保留所有词都见过的反例。不给模型分部、词位、方案类、正误标签。首试仍知道阶段切换和词表中哪些输入行出现过，不能视作自然流算法。

[U20f](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u20f.json) 复用 um1217_models_u7_02_82400、um1217_inputs_books82400，开发集 50 个设置×换位两臂，384 步。主项 fine，源 F，保护前 24 维，旧词行固定，原网络只允许新词行 ×4，修正支路 ×4。以原相同步长不加支路的 U16f onlynew、U9 e05 和同宽 fine_off、fine_sham、fine_same、fine_add 为对照。另改粗语境、attention 后状态、读出自身、局部 8 词均值，路由或内容单独干预，步长与投影秩。宽度 64，额外 18432 参数，使用相同三次线性乘法。随机和方向投影都额外使用此前见过的 4096 个前缀，不增加带标签样本。分开报告新增计算与投影，不与预算更小的 U7 直接作等算力解释。最差之前和末尾旧规则门槛 .90，H 未教曲线与例外双对、H−L 同看。若发现强版本，在新世界、未分期训练、同预算普通 MoE 与新词消除下复验。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-FA75DEE8B5/handoff.md) [初态干预核验](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n78ind2.log)。首次独立投影检查误在 BF16 里用 1e-5 精度判据，改回实际投影 FP32 后通过。


### U22 再问一次，哪条线索决定变换 · 05:56 UTC

**AI 事前。** U21 第一轮的 82404 上，q_n 已教例外双答做到 98.3%，未教的颜色只有 14.0% 曲线，U17 的 84.0% 不可直接推广。U20f 局部词修正初步同时保住了已教的两类，但未教曲线 30.3%。假设是区分条件应由一条专门的读取学习，能解释目标的变换给选择分数正反馈，全部解释不好的例子先弱化它们对这项辅助目标的影响。保留完整损失。若交换样本与变换的对应关系仍有相同增益，则不支持功能反馈；若细查询追平，则不支持该读取需要粗条件。

[U22](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u22.json) um1217_inputs_books82400，开发 24×双向，阶段与 U17 同。第二条注意力用 C 查询 F、读回原词，学习宽 16 的 QK 和相对位置，无指定槽位或标签。初始化距离偏置每个位置 −.25，绝不屏蔽较远词。路由只接收读取的线索，专家变换第一条注意力拿回的内容。以每道训练题的真词为 y，g 是全专家 softmax，pₑ 是只用专家 e 时的预测概率，s=Σgₑpₑ(y)。额外损失 log(1+.01)−log(s+.01)，系数 .5。它对路由分数的梯度是常规混合模型的先验减后验，再乘 s/(s+.01)，仅训练阶段试算。U12 测过后期单独加信号，本轮从第一步即构造可用变换。cue_robust、cue_ce、cue_shuffled、cue_latent 对现有 base 和相同成本 fine，以旧知识、H、H−L 和例外一起裁决。不用训练样本作验证。成本另计四种目标。另看无相对先验、共享输入、专家端停止辅助梯度、负载调节和第一条查询位置。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-EE9090B2B8/handoff.md) [独立强制选专家、后验与梯度核对](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n79ind.log)。


### U19、U20f 小结与真实语料 N1 · 06:04 UTC

[U19](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u19/worlds.csv) 没有一个通过旧规则保持。主比较 cs 未教曲线 46.8%，ind 23.1%，但例外复习末分别为 17.2%、80.8%。cs8 曲线 91.6%，例外复习末只剩 23.9%。[U20f](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u20f/worlds.csv) 29/50 通过保持。fine 例外 0%，local 用最近八个词构造门后复习末例外 100%、H 父任务 100%，但 H 未教曲线仅 30.3%，复习末 27.9%。不投影 local_off 的父任务仅 68.4%。无投影隔离会遗忘，有投影隔离仍未解决找到应复用的变换。首次本地复核早于登记完成，保留未通过记录和[重验](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u20faudit2.log)。

**N1 AI 事前。** 并行检查这些具体结构在自然流的可用性，开发筛选与合成因果问题分开。U7 对某个功能的按需变换确实会改变旧题能否学成。U17 提示同一头粗细查询和路由都用粗条件值得检验。若 q_n 对同底座 q 和 std_aux 降低全部和文内首次出现的低频词 NLL，再在新起点和领域分配上复核。若普通平坦或只细条件更好，优先修复共享传值，拒绝将合成结果直接当作自然语言支持。若仅重复词好，不据此解释长尾迁移。此轮不碰 eval。

[配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n1.json) [预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n1b_cost.csv)。um1217_inputs_dclm 和 ce1216_text，原顺序按 702811 洗牌取前 65536 行，16777216 targets，32×256，2048 次，开发集 4096×256。44 种模型用相同数据。std 是 U-Net 内普通平坦 Top2，stack 为无降采样同宽普通网络，eq 为 d224，depth1，8 选 2，隐藏 528 的无降采样普通网络。均有 raw、aux .01、历史偏置均衡。std、q_n、cf、split 等 6623488 参数，每词训练 10475952 选中 MAC、11851776 实算稠密 MAC。eq 是 6626592、10458336 和 15230208，选中口径差 0.17%，实际在掩码实现更贵。stack 选中 13375488。主要横向归因仅用完全相同预算的 std、q_n、q、cf、ff 等，并列比较强平坦，报告实际时间。AdamW .002，wd .1，前 5% 预热后余弦至 .1 倍。分开首次低频和全部，低频定义沿用上一轮原语料分桶。无阶段切换、没有额外监督，不加输出端记忆。N1 仅一初始化。后续确认集需多种子并保留内容与查询消融。

```yaml
execution_surface: acp
resource_profile: 5090-4-reserved
image_id: shphd-lite-0911
env_layer: dense_baseline_torch280_cu128_py310 + 1215_attention_update_allocation/env/runtime.tar
```

复用用户授权，所有 Reserved 合计上限四张。Spot 小试总量上限两张 5090。单节点各卡单独训练完整模型，DP=1，更新无累积。Codex 01a27e01-aa37-7fb2-9715-8db9f5cfade0 监控。[执行目录](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n1/)，代码、配方与本记录在 release 冻结。提交命令 `SCO_PROFILE=5090-4-reserved bash Projects/small-model-moe/code/1217_unet_moe/launch.sh n1 dry` 审核后 action 设 submit，远程 job.sh 240 分钟超时。核验 acp_receipts 及 pod，results 的 devices、checked、smoke、train、DONE。每个模型 8 步小试，首项 4 + 4 模型与 Adam 逐位重放。正式状态需全量 loss、梯度、负载、Token、TB 和检查点验收，任一非有限、哈希或恢复失败均不通过。目标轴与更新轴见每模型 tensorboard。损失以所有有效目标加权，同步报告 CE 和负载正则，预检和评估不计入训练量。恢复只重跑未完成部分，保留已有证据。


### U23 共享变换与例外分开学 · 06:06 UTC

**AI 事前。** 若少数例外在学习早期把表示从可以复用的公共功能上拉开，只让基线给出较高真词概率的样本更强地更新公共功能的输入，有机会保留原来未教过的部分。若未教曲线仍约三成，直接调这条梯度不够，应试问不同旧语境下能否做对。U20f 局部门保住了例外，作完全相同支路的起点。

[U23](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u23.json) 本地 24×双向，复用 um1217_inputs_books82400、um1217_models_u7_02_82400，训练阶段与评估同 U20f。主项 clean 单独计算修正前的真词概率 p，加 log(1+.01)−log(p+.01)；对共享输入的交叉熵梯度乘 p/(p+.01)。修正后的交叉熵仅训练修正模块，修正前损失仅更新新词。plain 去掉噪声底，broken 将答案跨样本错配，local 无辅助信号重放 U20f，joint 允许两条路径共同更新。保持 .90 和 H 未教曲线、两阶段例外、H−L 同看。按真实重新前向另报代价。U15 已进入正式训练，N1 首次只预检没有提交，[保留原检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/n1_dry_preaddenda/release/plan.txt)，待 R17 评估结束使用最新日志及同一配方重新预检。


### U24 用预测效果选择隐层语境 · 06:08 UTC

U23 开发预览 clean 的 H 未教曲线从 local 30.3% 到 53.6%，复习后 30.0%，父题 99.8%，例外 95.9%。plain 只有 21.4%。[原记录](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/partial23a.log)。**AI 事前。** 如果共享变换已学会，选择能解释当前训练答案的已有语境比把新输入直接推到那里容易。用旧语境变换真实读回的 A，再独立让细层改少数内容。有机会同时保住旧和例外，改善未教样本。若打乱词与语境得分的对应、打乱矩阵坐标、屏蔽选择或纯修正后持平，则反驳预测功能引导选择。若起点不合格则拒绝解释迁移。

[配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u24.json) [代码](../../../../../Projects/small-model-moe/code/1217_unet_moe/functional.py)。同 U23 输入，40×双向。核心 transfer 原模型学习率全零，在已抽的 4096 个历史语境中取前 64 个 M=(F+C)/√2 作为固定隐藏向量，不抽答案、家族、词位、专家或同类信息。粗查询 C 配细键 F 读回 A。对同一个 A 试算 64 种 M_j，由原来的普通 Top2 路由和读取专家评估 p_j(y)，8 个专家各算一次，组合权重各异。局部语境 u 产生分数 s=4Wu 和概率 q，单独训练 log(1+.01)−log(Σq_j p_j(y)+.01)。梯度 q_j(Σqp−p_j)/(Σqp+.01)。越能解释训练题的选择越会增强。W 初始为零，步长 ×8，保护局部输入前 24 个主方向。强度 a=clip(2 RMS(s),0,1)。前向将 M 替为 (1−a)M+aΣq_j M_j，随后 U20f 的修正和原 MoE 照常预测。主损失只更新修正部分，测试不试预测、不需标签。候选状态数与输出维数无关。承认有阶段界限和固定隐向量，未解决端到端自然流。以打乱题目、错配条件、随机坐标、关闭选择、关闭修正、同预算 prior 为对照，其他超参和输入源只作探索。看 H 双答曲线、H−L、例外、复习后 H 未教与旧任务 .90。若通过，必须做其他世界和全熟词版本。

[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u24_first_cost.csv)。379008 参数，另有 6144 个固定数，续训每题主前向 14745792、附加 724992、实算稠密训练 43579968 MAC。主干已冻结但梯度仍计算后置零，统一对照。校准另计 4096 无标注前向、分解、两次投影。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-8CEA3ABCA6/handoff.md) [独立 CUDA Graph](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n80ind.log) [似然与梯度手算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/test_func2.log)。


### 附加数据对照 · 06:11 UTC

旧题未掌握会造成 H−L 几乎可以用旧题是否学成来解释。另一个问题是单个新词可以暴露样本新旧。分别做两个干预及其组合。对 82400、01、02 从 um1217_inputs_e15w 和 um1217_inputs_books 对应快照生成 balanced（10240/2048），pair（12160/128），pairmid（10240/2048）。[脚本](../../../../../Projects/small-model-moe/code/1217_unet_moe/alternates.py)逐项校验测试表、规则、稀有样本次序与答案一致。将旧名字与末尾词替换为一对词。高、低、新三个集合各自是连接左右各四个词的互不重合的一一配对。三组内再独立打乱与规则的对应。因此词对是新的，单词已见过。改变剂量时每个位置每个词的总出现次数不变。双答题切换整个名称，共变两词，表、问题、颜色不变。若只对单个新词成功或两种剂量都学会旧规则后差值消失，分别撤回一般新组合或额外熟练度假说。无分组标签给模型。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-F0B9DB3532/handoff.md) [500 次独立检验](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n81ind.log)。


### U23 最终与 U25 稀疏内容修正 · 06:14 UTC

[U23](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u23/worlds.csv) 22/24 通过保持。clean 相对错配 53.6% 对 8.2%，复习后未教 30.0% 对 8.1%。噪声底 .1 的 ind_high 曲线 68.1%，保持 99.6%，复习末未教 52.1%、例外 97.7%。修正门若用 F 或 C，曲线 88.0%、87.8%，但例外都 0%。原计划的 U24 语境选择 [初版](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/p2423a.log) 曲线 17.6%，复习末父题 13.8%，没有通过。无依据认为任意旧语境都能用来调用正确的预测功能。

**AI 事前。** 另一个可能是旧规则已经找对，允许强修正后，被训练到的少数例外连带改坏了没教过的输入。让读回值 A 只启动少数修正通道。如果同一支路对未教输入不再误改，同时例外仍对，则拓展真实重构字典。若稠密同宽也一样好，拒绝稀疏归因。若只有关掉修正才能未教高分，转向调整功能学习的顺序。

[U25](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u25.json)，同 U23 输入、开发分叉与指标。38×双向。以 ind_high 为起点，对读回 RMS(A) 用过去 4096 个无标注训练前缀的前 3072 个估计均值并去均值，使用相同冻结随机矩阵映到 384 维，ReLU 后只取 8 个，向量长度设 4。主比较 sparse 与 dense 使用相同随机矩阵，后者保留全部非负项，gelu 与 train、train_dense 看可学习版本，only_base 关闭修正作为共享预测的上限参照。另看 k、宽度、学习率、输入源、样本方向和随机正交基。普通随机稀疏特征未作重构训练，不能叫 SAE。[同宽预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u25_first.csv) 共 465024 参数，冻结投影 36864，仅更新门、输出和新词行。训练实际 50512896 稠密 MAC 每题，代价增加的只是分叉后。必须在等预算和多世界上再复验。


### U22 复核，U26 的内容字典与 U27 的两类反例 · 06:18 UTC

[U22](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u22/worlds.csv) 24 组无一过保持。cue_robust 曲线 30.3%，cue_shuffled 37.3%，cue_latent 72.1%，原始 base_ce 69.2%。线索加当前状态的 x 有 73.3%，复习末未教和例外为 100.0%、90.9%，但最差侧父规则 76.2%。不采用先验单独指导路由的解释。U25 的 [前半程](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/p25d.log) 从 8/384 到 64/384，复习后未教从 97.1% 到 86.9%，例外从 15.4% 到 85.7%。稀疏性可能只是减小了修正。

**U26 AI 事前。** 用相同宽度、激活数、输入归一化长度和后续更新比较真正的 SAE 特征与随机特征。假设重构能帮助发现更独立的内容特征。若只重构更好，或者密度与规模控制后预测收益消失，拒绝该假设。若随机也有收益，只保留稀疏化。[Top-K SAE](https://arxiv.org/abs/2406.04093) 提供带固定活跃数的重构参照，[SAE 分析专家](https://arxiv.org/abs/2611.08089) 提醒要看贡献。此处测训练后功能与保持。辅助方向试验不等于验证单义性。

[U26](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u26.json)，同 U25 输入与评分，40×双向，U7.02 分叉，UM1217 旧资产不变。每个校准分支用 3072 条训练前缀的解码注意力 O 投影输出 A 最后位置，RMS 归一化，字典 384，Top8，Adam 256×256，.003；另 1024 条历史前缀只看重构。每分支实际耗时单列，无标签。训练后丢弃解码器，使用冻结编码器，除了初始化和稀疏度，乘性修正同 U25。主项 sae16 对 rand16、sample16、dense16，末尾 16 表示归一化后长度。其余看强度、宽度与 k。相同宽度 384 的冻结投影和修正代价同 U25，SAE 在分叉时另算拟合与评估。注意有效性看早期曲线以及例外、未教、保持分别和最弱项。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-1DFF0C8D40/handoff.md) 的首次 CUDA 外部随机数被改动，另初始 FP32 用双精度误差限导致误报，[初版](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n82ind.log) [修正后](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n82ind2.log)。两次 CUDA 拟合逐位相同。

**U27 AI 事前。** 先在新的文字对照里测试原有粗查询和内容变换能否独立学成旧能力。若 U7 的前提在词对任务上不成立，必须重建内部计算，不能把失败归给例外学习。若两种剂量旧规则都学会，且 H−L 消失，则说明原任务主要区别在旧知识是否已学会。若更接近剂量的获益方向稳定，再做机制复核。 [p](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u27p.json)、[b](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u27b.json)、[m](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u27m.json) 分别为 um1217_inputs_pair82400、balanced82400、pairmid82400，开发 20×双向×3，本地同 U15 步数与成本，保留三类均衡与联合强对照。主要比较 cf、cf_n、mm、ff、std_aux、flat_aux，分别看起点、曲线与遗忘。若同父模型继续训练，空覆盖表示恢复原切换步长并逐位重放。

N1 的[第二次预检](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/n1_dry_await_release/release/plan.txt) 没有提交。R17 仍等最后全量归档，追加本条记录后用相同配方和最新日志重新冻结。


### U24 结论、两层版本 U28 · 06:24 UTC

[U24](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u24/worlds.csv) 全部 40 个完成，8 个通过保持。这八个中最佳 rank48 的未教曲线也只有 22.4%。保留有功能的旧状态并不保证能找对适用情形。后续停掉这条候选选择，优先保留原粗查询和内容修正。U25 与 [U26 部分结果](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/p262715.log) 给出相反证据。匹配范数后，直接用 384 个无标注旧读回方向，Top8，未教曲线 95.4%，复习末 99.9% 和 99.4%。训练 SAE 仅 89.2%，复习末 83.8% 和 85.6%。均限开发 82400。N1 在 R17 平台 SUCCEEDED 后提交 [pt-99xnq4u6](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n1/acp_receipts/)，提交前仅 U15 两卡 Spot 在运行。

**U28 AI 事前。** [1216 第二段 00:51](/root/.codex/attachments/40521c73-934b-4b8f-8656-f076fd23938e/1216-小模型训练11-主要讨论-勘误转写稿.md#L181) 指出可把模型控制到两层。此前主要是两种尺度，包含细层、粗层和解码共三次 Attention。严格两层时只留粗层和解码器，细表示从原输入直接跳连，或先过每通道独立、由损失学权重的因果卷积。没有特定行、名称、窗口金标。若用粗 Q 细 K 的效用来自粗条件，拿掉一次细层 Attention 仍应优于细 Q 与合并版本；若只有加上卷积才成，需将局部组合与粗条件单独解释。若只有两层普通堆叠学成，则说明此版 U-Net 前提太弱。

[U28](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u28.json) 与 U17 相同数据 um1217_inputs_books82400、曝光、日程和步长，43 项×双向。主比较 signed_cf 对 signed_ff、signed_mm、signed_cf_n、signed_flat_aux 和三类 signed_std。按同序比较 local。identity 对照完全无输入滤波，stack 为原生两层，joint 给局部寻址与预注意力专家。另看初始复制、去均值、QK、VO 与粗路由。旧题起点与保持 90%，比较 H 和 H−L，起点不合格时只报可学性。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u28_first_cost.csv) 281664 参数，13587840 选中与 29126016 实算 MAC 每题。与多层复验分开。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-6AB98F1406/handoff.md) [独立检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n83ind.log)。核实全网只有两个 Attention，四个前端逐位不依赖未来，所有参数梯度有限。


### U25 稀疏修正与 U29 冻结词表 · 06:29 UTC

[U25](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u25/worlds.csv) 主项 sparse 的 H 复习末未教 97.1% 例外 15.4%，dense 是 66.3%、50.6%，不能据此判胜。探索项 rate8 用同样 384 维随机矩阵，仅把修正学习率从 ×4 改到 ×8，就在开发世界同时达到未教曲线 92.6%、复习后 90.1%、97.8% 与两侧最差保持 100%。U26 当前 sample16 的曲线 95.4%、复习后 99.9%、99.4%。对比需放入多世界，初始模型没有学会旧知识的世界单列，仍计入无条件总结果。[R17 结果](../1216_causal_experts/log.md) 支持分开绝对性能与相关资料贡献，N1 预检见四张 5090。

**U29 AI 事前。** 若使用旧词组成的新名字，仅给新词学习率无法学到新的输入。试用相邻两词的联合表示来调整 U-Net 语境，而词嵌入全部固定。如果两词相加或仅依赖单词也一样好，就不把收益归给交互。只在原版单词上成功则不主张摆脱了新词。若只学例外但未教学不动，检查旧功能究竟需要在语境还是在检索前对齐。

[U29](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u29.json)，同 U26 分叉与数据，开发 40×双向。每位置将词向量和前词分别归一化并乘随机固定正交矩阵，逐通道相乘，再作因果 8 项加权和，衰减 .75。无位置编号和外部标签。取旧训练前缀上该表示前 24 主方向的正交补，学习零初始线性映射乘当前 M 的均方根后加回 M，共享分支损失同 ind_high，学习率 ×2。新规则修正沿用 sample16 的稀疏读回内容乘对应的局部投影，学习率 ×4。原网络包括词表零步长。比较 product、add、self、word、ordered，位置改为 query 或 both，另看禁止更新、噪声、支路宽度、投影与速率。判据同 U25。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u29_first.csv)，product 474240 参数，实算训练 53899776 MAC，另 3×96² 固定系数。主假设以 U30 的熟词版为准。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-A572726C23/handoff.md) [独立整网梯度与因果检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n84ind.log)。


### U21 否定结果与 U30 跨世界复验 · 06:30 UTC

[U21](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u21/worlds.csv) 给出了 U17 的明确反例。q_n 在 82404、05、06 的未教曲线 14.0%、27.0%、34.0%，只把 82400 的 84.0% 当成发现。三个世界的高剂量父题在新学习前均为 100%，结束后最差一侧依次是 75.5%、61.5%、71.2%。cf 在 82405 有一侧高剂量父题只有 0.8%。不按效果弃掉某个世界。U25 主项不通过，而 rate8 后验有效，U26 sample16 在 82400 同时保住了两项，需检验是否能离开这个模型。

**U30 AI 事前。** 若粗查询取回的内容能重复使用，使用无标注读回方向使修正只影响少数输入，应在新模型上优于同等个数下的稠密修正。若收益仅在 82400，或取胜来源是只对方没学会旧知识，不能通过。具体主比较 sample16 对 sample_dense、rand16、sae16、dense16、orig。sample_dense 也用 384 个历史读回方向，但保留全部正项。另有 rate8、ind_high、only_base、PCA、无噪声和小噪声。product、add、word、both 按 U29 比较词对。以原切换点开始，空覆盖重现原最终参数、步损失、各组 LR 和负载。主指标保持不变。每个世界两臂、基线、H 未教曲线、H−L、复习末父、例外及未教分别列出。精确要求对每世界看双向旧知识 .90，H 曲线、末次未教和例外各至少 .80 作为开发目标。全部世界都给结果，起点合格的做条件性说明。目标是新世界一致增益，不能把本轮当独立留出。

[U30b](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u30b.json) 本地复用 um1217_models_u21_06_82404–06、um1217_inputs_books82404–06，16×双向×3。另 [U30a](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u30a.json) 复用 um1217_models_u15_00_82401–03 和相同编号 books，16×双向×3，等 U15 完成后同平台同卡型做回放。[p](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u30p.json)、[d](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u30d.json)、[m](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u30m.json) 用 um1217_models_u27p_00_82400、u27b、u27m 对应资产和同一原数据，各 16×双向。全部本地部分沿用 U23 分叉协议，合成任务训练不借用 N1 资源。


### U30b 预检及 U30n · 06:31 UTC

[第一次预算核算](/data/250010109/MoE_Router/experiments/1217_unet_moe/logs/u30b_precheck.log) 早于训练停止。U21 的 cf 与 U15 的 cf 虽都从 C 查询 F、用读回作为专家输入，但 U21 走两个投影段的通用程序。补足 MultiScale 在两段专家都作用于读回时的接口并对齐梯度隔离。[同位点回归](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u30bfix.log) 覆盖原模型逐位一致、旧损失手算、梯度隔离和多尺度测试，未改原数据或参数。沿用原配方启动。

**U30n AI 事前。** 相同 82404–06 高剂量双向父规则全过线的 q_n 可排除大部分起点失败。如果它接入同一支路后也不优于不修正或稠密修正，说明 U7 成果依赖原分工。若它比 cf 更好，要分开报告起点和后续学习，不能将总体提升解释成嵌套路由效果。[配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u30n.json) um1217_models_u21_00_82404–06 与对应 books，指标、支路、预算同 U30b，优先看 sample16、sample_dense、rand16、sae16、orig。


### U15、U26 与 U30a 切换 · 06:34 UTC

[U15](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u15/worlds.csv) 与[执行证书](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u15/execution_certificate.json)，两卡 5090 Spot，180 次完成。cf 在 82401、02、03 的曲线 63.9、35.9、7.9%，ff 为 29.2、31.3、20.3%。cf 第三世界旧题起点最差侧仅 0.1%。粗查询本身并不稳定。未变更预定 U30a 选择标准，不剔除失败世界。先恢复与原始后半程完全相同的更新。其余 15 种从同样步骤分叉，每项 384 步、24576 题，含 1024 稀有题，严格核对所接预训练 SHA、曲线、恢复与题序。依照上条 U30a 协议。与 U15 同卡型与 Torch，可改变发现的条件是跨起点的共享收益加保持。

[U26](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u26/worlds.csv) 39/40 项通过保持。sample16、sae16、rand16、dense16 的曲线依次 95.4%、89.2%、92.5%、65.2%，复习后未教依次 99.9%、83.8%、89.8%、50.9%，例外依次 99.4%、85.6%、98.7%、98.5%。此轮不支持重构损失带来额外增益。保存分支 SAE 权重、训练/检验重构误差与激活宽度。

```yaml
execution_surface: acp
resource_profile: 5090-2-spot
image_id: shphd-lite-0911
env_layer: dense_baseline_torch280_cu128_py310 + 1215_attention_update_allocation/env/runtime.tar
```

复用用户授权，所有 Reserved 合计上限四张。Spot 小试总量上限两张 5090。单节点各卡单独训练完整模型，DP=1，更新无累积。Codex 01a27e01-aa37-7fb2-9715-8db9f5cfade0 监控。[执行目录](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u30a/)，代码、配方与本记录在 release 冻结。提交命令 `SCO_PROFILE=5090-2-spot bash Projects/small-model-moe/code/1217_unet_moe/launch.sh u30a dry` 审核后 action 设 submit，远程 job.sh 240 分钟超时。核验 acp_receipts 及 pod，results 的 devices、checked、smoke、train、DONE。每个模型 8 步小试，首项 4 + 4 模型与 Adam 逐位重放。正式状态需全量 loss、梯度、负载、Token、TB 和检查点验收，任一非有限、哈希或恢复失败均不通过。目标轴与更新轴见每模型 tensorboard。损失以所有有效目标加权，同步报告 CE 和负载正则，预检和评估不计入训练量。恢复只重跑未完成部分，保留已有证据。


### N1 完成与 N2 提高自然流上的预测能力 · 06:35 UTC

N1 [pt-99xnq4u6](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n1/acp_receipts/states/) 已成功。4×5090，06:27:57–06:34:19，44 个正式模型均过训练检查。前两个的训练首尾损失为 9.15779→4.51184、9.14492→4.59741；末步均为 2048，16777216 个目标。开发单种子读数显示 q_n 4.43686，不及 std_l 4.35840，后者的路由仍是平坦，QK 同时使用粗细、V 只带词与位置、专家再处理完整状态。普通 std_aux 4.46038，纯粗 Q 的 cf_aux 4.62709。在低频首见上 std_l 6.97009 高于 joint 的 6.95116，不能主张全面最优。主要改进可能只是解决重复内容搬运。U30a [pt-s5xi5xl1](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u30a/acp_receipts/) 在 U15 释放两卡后已提交。

**AI 事前。** 粗条件不能覆盖掉最近的词。保留当前局部证据，允许粗层帮助给查询加权，而值直接从浅层传回，专家处理传回值与当前语境的组合。在同一路径上，当前题需要哪种预测功能，可能仍值得由粗层与当前信息共同确定。若融合旧线索只能让文内见过的词获益，不能说能促进首次长尾学习。若局部匹配或融合配平坦路由追平，就不归功于嵌套门。若仅靠调节步长就能追平，保留更简单方案。若整体与首次低频都有提升才把候选带到固定主题曝光和独立长训练。

[N2](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n2.json) DCLM 开发，um1217_inputs_dclm 与 ce1216_text，同 N1 序列长度、优化与验证抽样，两个新根 2812、2813，各按 700000 加根打乱取 65536 序列。每模型 16777216 预测。80 配置×2，独立训练。主比较 lex_aux 即原 std_l 对 std_aux、std_raw、std_bal、eq 三种、fine_aux。QK 用 M 和 F 两个输入的 mixed_aux 与 cond_aux 只改门。nested 对 lex_aux，nf 对 fine_aux；均衡分组按配方提供。强对照保留 stack。q_scale 对 q_fscale、q_add、fine_aux，Q/K/V 前做无参数幅度调节，尺度 .5，主条件分别来自上层 C 或本层 F。two/dual 在同一头内联合匹配，另把 read 与 state 分入不同通道。对 lex 和 std 分别做同一八个步长对照。只独立改解码器的 QK 和 VO，0.5、1、2，输入与粗层不动。匹配宽度 128 至 384，值取 512 减匹配宽度。该操作只检验分配，不是有效秩测量。各项探索按全部与首次低频、已见低频分别报告，后续不能用本轮挑选过的资料当独立验证。

[逐模型预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n2_cost.csv) 与 [独立测试](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n2_tests.log)。除原 stack、eq 对照外，核心为 6623488 参数、10475952 选中与 11851776 实算稠密每词训练 MAC。比较真实耗时，尤其 QK/VO 不等宽时内核不同。

```yaml
execution_surface: acp
resource_profile: 5090-4-reserved
image_id: shphd-lite-0911
env_layer: dense_baseline_torch280_cu128_py310 + 1215_attention_update_allocation/env/runtime.tar
```

复用用户授权，所有 Reserved 合计上限四张。Spot 小试总量上限两张 5090。单节点各卡单独训练完整模型，DP=1，更新无累积。Codex 01a27e01-aa37-7fb2-9715-8db9f5cfade0 监控。[执行目录](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n2/)，代码、配方与本记录在 release 冻结。提交命令 `SCO_PROFILE=5090-4-reserved bash Projects/small-model-moe/code/1217_unet_moe/launch.sh n2 dry` 审核后 action 设 submit，远程 job.sh 240 分钟超时。核验 acp_receipts 及 pod，results 的 devices、checked、smoke、train、DONE。每个模型 8 步小试，首项 4 + 4 模型与 Adam 逐位重放。正式状态需全量 loss、梯度、负载、Token、TB 和检查点验收，任一非有限、哈希或恢复失败均不通过。目标轴与更新轴见每模型 tensorboard。损失以所有有效目标加权，同步报告 CE 和负载正则，预检和评估不计入训练量。恢复只重跑未完成部分，保留已有证据。


### U27p、U30 与 U31 的同预算专家计算 · 06:45 UTC

[U27p](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u27p/worlds.csv) 在熟词新配对下，cf 的 H 未教学习曲线为 58.7%，复习后高剂量两个家族之间的双答 29.2%，未教 58.6%，例外 67.9%。[U30p 预览](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/preview31.log) 的 sample16 双向均值分别为 50.0%、99.6%、50.0%、99.7%。only_base 也只有 50.0% 未教。词行冻结，近八词乘积再改 M 的 product 为 38.0%。这和 U29 原词表冻结的 0.3% 是两个不同数据条件。N1 [独立逐文档复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n1/scores.csv) 已通过。N2 [pt-adehjwd4](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n2/acp_receipts/) 已提交，U30a [实卡](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u30a/results/devices.csv) 为两张 5090，首两项原模型和 sample16 均从 1.09767 到小于 1e-5，最终 3408 步、218112 目标、权重哈希通过，不据训练尾损作判断。

**U31 AI 事前。** S30 的读回内容可以按需求变换。上轮的修正路径依赖新词和训练阶段。这里改成从第一步就让内容和条件在专家内部相乘。粗层让同一批信息在不同需求下执行不同的变换，可能让冷启动的方案复用一部分计算。若门控只依靠当前状态或读回内容也能做成，不能把收益归到粗层。若必须切阶段才能学例外，保留持续学习为附加条件，不声称端到端有效。

[U31 配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u31.json) 本地 82400，um1217_inputs_books82400，63 配置双向。主比较 silu_rc 和 silu_rx、silu_rf、silu_rr、普通 SwiGLU silu_xx、普通 cf、flat、std。r 是 A，c 是 C，f 是 F，x 是 M+A，m 是 M，均先归一化。每个专家的 96 GELU 通道换成 64 个带条件通道。前一字母激活线性投影，乘上后一字母投影经 SiLU 后的值。每次 8 选 2。_n 是粗和后状态共同路由，_s 为仅保留绝对值前 8 通道。另有调制 GELU、正值和直接乘积，强对照保留原 aux、bal 和 raw。统一 U15 日程与切换后步长，不准用新增标签，无分叉或特殊支路。旧题四项均 ≥.90，H 未教曲线、末次未教、例外均 ≥.80 且 H−L 正，才作为下一轮主候选。还需换世界和新组合验证。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u31_cost.csv) 普通和条件专家均为 354432 参数，23576832 选中与 40090176 实算稠密 MAC 每题。[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-4E4CB5692E/handoff.md) 第一次 CUDA FP32 求和的类型断言有误，[修改后](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n85retry.log) 与独立手算、梯度、因果和预算测试共九项通过。


### U30p 复核与 U32 粗层涵盖范围 · 06:47 UTC

[U30p 两臂](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u30p/arms.csv) 和 [均值](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u30p/worlds.csv)。最终双向平均和上述预览一致。sample16 旧父规则两臂中较低的为 99.3%，直接续训 27.5%。未教 50.0% 对 58.7%。全熟词时教师支路没有可直接更新的词行，CE 和小噪声均为 50%。product 修改合并状态后例外接近全对但牺牲未教。

**U32 AI 事前。** 原始步长 4 从第 1 个词起分块，45 词前缀只看到前 44 词的粗状态。双词名只有第一个词进入本次粗层。在序列头部给 3 个不可关注的左补位，首块只有 1 个词，此后仍 4 个一块。最后一个粗汇总覆盖第 45 词。若粗层视野至关重要，p3_cf 对 U27p cf 的未教曲线和旧任务应提高，p3_ff 和其他相位不应全有同样幅度的改善。若同幅，优先考虑分块均衡、名称记忆或词际组合。全局相位也改变了早期记录分块，不能孤立归因于最后一词。

[配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u32.json) 本地 um1217_inputs_pair82400，32 配置双向。p3 与 U27p 各 20 个对应模型，其余 p1、p2 各 6 个。参数初始化、数据、每一步学习率、12 个粗块及训练预算不变。H 未教曲线和末次 ≥.80，例外 ≥.80，双向旧题门槛 ≥.90，H−L 正。[前缀因果、同起点及精确预算测试](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u32ind.log) 独立改末词，在 p3 才改变粗状态。其余相位末次语境的细层仍能看见全部方案名。


### U29、U27b、U30a/b 与 U33 怎样在熟词上迁移 · 06:51 UTC

[U29](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u29/worlds.csv) 40 项全部完成。冻结词行、在 M 或粗查询更新的主项 product 只有 0.3% 未教。其余组合变体全未达到 U26。[U27b](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u27b/worlds.csv) 低剂量 2048 以后 cf 的 H 与 L 分别为 13.3%、30.2%，方向相反。q_n 有 68.1% 和 10.8%，末次旧父双向最低 65.5%。仍需区分共同结构已学会之后再增加相关量是否有帮助。

[U30a](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u30a/worlds.csv) pt-s5xi5xl1 已成功，96 项训练核验通过。[U30b](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u30b/worlds.csv) 96 项本地。按 82401–06 保留每个世界，sample16 的 H 未教曲线分别 93.4、90.7、50.1、98.7、51.2、98.2%，原版 63.9、35.9、7.9、33.6、0.3、25.5%。03 与 05 在接入前旧父起点只有 0.1、0.8%。复习后例外为 61.8、87.2、47.9、66.7、34.9、90.5%。即使起点合格也只有 06 满足所有主门槛。N2 已核实 4×5090，80 个配置完成重放及短试检查，首两个训练 2048 步各 16777216 目标、首末损失为 9.13828→4.57187 与 9.12616→4.63843，权重哈希通过。

**U33 AI 事前。** 之前能把新词路由到旧变换。只改深层无法重现这一收益。若关键是学会将前缀的局部组合送进完整 U-Net，而非拥有新词本身，在入口处学习一个组合依赖的小变化应当比后置的 product 更有效。若只在专用旧词保护下成，写清先验。若熟词只靠两词中第二词就同样好，不能说发现组合。

在 [U33](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u33.json) 与 [U33p](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u33p.json) 本地复用 um1217_models_u7_02_82400、um1217_models_u27p_00_82400 及 books、pair 资产。30 配置各双向，指标、切点与曝光同 U30。[Engram](https://arxiv.org/abs/2601.07372) 的静态 N-gram 检索只作为最邻近对手的启发。本轮不存答案或可学习短语表。主项 pair 对当前、前一个词的嵌入分别做固定正交映射、相乘、归一化成单位向量，位置无关。学习单个 96×96 线性变换并加到原词向量上，零初始化，×0.5 的步长，使用 U23 的鲁棒交叉熵。历史位图仅标记切换前见过的键，16384 个布尔值，86² 以内无冲突，主项遇到旧键时置零。普通交叉熵继续训练 U26 的读回修正。全部已知词嵌入冻结。word、sum、self、permit、reverse、base、skip、不同步长和稀疏性作对照。直接比较 sample16、product、pair 的 H−L、H 未教曲线、复习末 H 未教与例外、双向最差保持。只有熟词也过 .9/.8 原门槛才考虑推广。若新词有效但全熟词失败，先纠正子词组合的公共表示。每个阶段结果各给单独口径。
[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-3AC50F7D94/handoff.md) [独立检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n86ind.log) [预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u33p_first_cost.csv) pair 含冻结共 474240 参数，后阶段每题稠密 52171776 训练 MAC，位图、两组正交矩阵、4096 无标签校准和投影另记。


### U34 必要的结构条件和同预算对手 · 06:53 UTC

**AI 事前。** [U30a](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u30a/worlds.csv) 和 [U30b](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u30b/worlds.csv) 仅对已能直接学出符号变换的粗 Q / 细 K 接入额外修正。要排除训练方式或额外容量解释，普通平坦也应能用上它。若任一同预算对手接入后追平，则把差距分给可学性和训练方法，不能声称 Nested 路由必需。若各有优势就看 H−L 和复习后的兼得。多头更可能保住起点，但未必在下游更好。

[U34](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u34.json) 3 个开发世界 82401–03 × 双向 × 9 个主干 × 5 个续训。复用 U15 的 ff、mf、cf_n、cf_p、flat_aux、flat_raw、flat_bal、cf4、mm4。U30a 同平台同显卡类型作为原 cf，先比完全相同的 sample16，再比保持不变的 only_base、sample_dense，faster 只改修正 LR 从 4 到 8。所有原样复现续训均须与对应原版逐步完全相等。空操作时用原优化器与每组步长，存源权重哈希。采用同一前后分流，ordinary flat 的专家接收全状态，读回型只收 A。强平坦只与同起点类别做额外分支因果对比。起点失败的架构保留。按原 U30 门槛看世界通过数、H 与 H−L、最差保持率、复习后的未教与例外，主看三世界全体和四项起点可比的条件性结果，后者不覆盖全体。

[输入归档](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u34prep.log) um1217_inputs_books82401–03、um1217_models_u15_{01,04,07,08,12,15,20,28,29}_82401–03。[54 个源起点的完整检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u34verify.log)。原模型与接入后先前预测逐项相等、辅助预测与原 logits 误差小于容限、梯度分流可复算。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u34_cost.csv)。所有接入项为 465024 参数，33999552 选中和 50512896 稠密训练 MAC，统一只重跑 384 步。实际成本另包含校准及保持投影，均按 U26。此前 U30a 已通过平台和训练双重终检。本次 2×5090 Spot，与 N2 四卡 Reserved 分别限额。

```yaml
execution_surface: acp
resource_profile: 5090-2-spot
image_id: shphd-lite-0911
env_layer: dense_baseline_torch280_cu128_py310 + 1215_attention_update_allocation/env/runtime.tar
```

复用用户授权，所有 Reserved 合计上限四张。Spot 小试总量上限两张 5090。单节点各卡单独训练完整模型，DP=1，更新无累积。Codex 01a27e01-aa37-7fb2-9715-8db9f5cfade0 监控。[执行目录](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u34/)，代码、配方与本记录在 release 冻结。提交命令 `SCO_PROFILE=5090-2-spot bash Projects/small-model-moe/code/1217_unet_moe/launch.sh u34 dry` 审核后 action 设 submit，远程 job.sh 240 分钟超时。核验 acp_receipts 及 pod，results 的 devices、checked、smoke、train、DONE。每个模型 8 步小试，首项 4 + 4 模型与 Adam 逐位重放。正式状态需全量 loss、梯度、负载、Token、TB 和检查点验收，任一非有限、哈希或恢复失败均不通过。目标轴与更新轴见每模型 tensorboard。损失以所有有效目标加权，同步报告 CE 和负载正则，预检和评估不计入训练量。恢复只重跑未完成部分，保留已有证据。


### U30n、U30d 与 N3　把粗信息用于选择检索块 · 07:01 UTC

[U30n](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u30n/worlds.csv) 全三世界起点均合格。q_n 上 sample16 使 H 未教曲线从 14.0、27.0、34.0% 到 76.4、94.4、99.0%。旧父双向最低 100、100、99.4%，末次例外 98.6、91.0、76.5%。04 未教末次只有 75%，06 例外不及 .80，只有 05 过全部标准。sample_dense 的曲线是 40.4、30.3、40.8%，不如 sample16。[U30d](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u30d/worlds.csv) 提高低剂量后，sample16 在 H、L 得 100、97.1%，复习后 H 未教 99.9、例外 84.3%，最差旧父 99.8%。only_base 的 H、L 也有 100、98.4%，但例外为零。补充阶段性结论，存在性迁移和增加已学会的公共知识量是两个效应，大剂量比较近饱和。U27m 进程返回 143。[中断档案](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/u27m/0658/proof.json) 记录保留的 17 个模型与未完成的检查点，在原快照继续。U34 [pt-dmi47xhj](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u34/acp_receipts/) 已提交，当时仅有 N2 四卡 Reserved。

**N3 AI 事前。** N2 两个种子已完成的配置显示 qk_add 4.33713 对 fine_aux 4.33751，平均差很小，两个种子方向不一致。低频文内首个词元 6.96166 对 6.97017，低于 std_aux 的 7.01734。仅输入相加可能无法稳定利用跨块匹配。将局部语义与已经完成的粗块匹配分开计算，二者共同决定对哪个旧词做检索。注意力得分为 fine query 和 fine key 的点积，加上最近已完成块对候选所在完整块的点积乘 .5。都除以各自头宽的平方根。两个点积共享 QK 矩阵，不完整候选只给细分。值保留最浅词和位置。若对齐的粗块比粗块记错一位、只用细层摘要、只用局部注意力或简单相加更好，且低频首见有同向增益，才作主题迁移候选。若只靠浅 V 有收益，要看堆叠后也拿到浅 V 是否追平。若专家内的条件通道有效，要求超过同通道数的普通 SwiGLU 和低成本 GELU。任意单一表现均需新数据复验。

[N3](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n3.json) 78 项，DCLM 同一开发评估及训练抽样程序，2814、2815 两个新根。保留 std、eq、fine、mixed、cond 的三种均衡，eq_lex、stack_lex 把浅词值路径也给正常无分块堆叠。主比较 coarse_flat 对 fine_flat、bias_same、bias_previous、bias_past_query、fine_aux 与 qk_add。主指标全体与 tail_first 防止只学会文内重复。另有低频已见、专家负载和实耗。coarse_nested 和 coarse_flat 只改路由。其余整组修正、其他局部或粗条件、倍率、通道是探索性。g_ff_xx 等预算普通门，对 g_ff_xc、g_ff_rc、g_ff_rx 与 g_silu_n_xx、g_silu_n_rc。_n_ 表示路由直接接收粗状态。每模型 16777216 目标，um1217_inputs_dclm、ce1216_text。

[Neon](/data/250010109/Research_System/.research/runtime/astra-neon/AN-9A24B4D3F8/handoff.md) [矩阵、因果、实卡与梯度验证](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n87final.log) [成本](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n3_cost.csv)。bias 项 6623488 参数，10580496 选中、11962368 稠密每词训练 MAC，和同组旧块、无效或本地摘要精确相等。比 fine_aux 选中多 1.00%，含掩码核耗时另算。通道门 6624512 参数，10477488 选中和 11854848 稠密。eq_lex 6626592、10458336、15230208。stack_lex 同宽但开销更高。

```yaml
execution_surface: acp
resource_profile: 5090-4-reserved
image_id: shphd-lite-0911
env_layer: dense_baseline_torch280_cu128_py310 + 1215_attention_update_allocation/env/runtime.tar
```

复用用户授权，所有 Reserved 合计上限四张。Spot 小试总量上限两张 5090。单节点各卡单独训练完整模型，DP=1，更新无累积。Codex 01a27e01-aa37-7fb2-9715-8db9f5cfade0 监控。[执行目录](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n3/)，代码、配方与本记录在 release 冻结。提交命令 `SCO_PROFILE=5090-4-reserved bash Projects/small-model-moe/code/1217_unet_moe/launch.sh n3 dry` 审核后 action 设 submit，远程 job.sh 240 分钟超时。核验 acp_receipts 及 pod，results 的 devices、checked、smoke、train、DONE。每个模型 8 步小试，首项 4 + 4 模型与 Adam 逐位重放。正式状态需全量 loss、梯度、负载、Token、TB 和检查点验收，任一非有限、哈希或恢复失败均不通过。目标轴与更新轴见每模型 tensorboard。损失以所有有效目标加权，同步报告 CE 和负载正则，预检和评估不计入训练量。恢复只重跑未完成部分，保留已有证据。


### N2 复核，U34f 修正反向传播　07:05 UTC

[N2](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n2/paired.csv) pt-adehjwd4 已过全部验收。160 个模型。对两个新起点和 4096 篇相同开发文档做 2000 次配对抽样，顺序为全部 1048576 个目标 / 文内低频首见 168573 个 / 已见 40901 个。lex_aux − std_aux = −.13222 / −.05878 / −.90422。width128 − lex_aux = −.00995 / −.00704 / −.11027，前两项区间均穿零。qk_add − fine_aux = −.00038 [−.00563,+.00479] / −.00851 [−.01135,−.00545] / −.00496。只把 gate 改成显式嵌套后 nested − lex_aux 为 −.00095 / +.00581 / +.00587。最直接确认的是保留浅词 V 的作用。std_fq − std_aux 全体 −.00062，区间跨零，lex_fq − lex_aux 全体 +.01203，没理由统一给 QK 提学习率。N3 [pt-1laizs09](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n3/acp_receipts/) 已在 N2 结束后提交。

**U34f 工程更正与事前。** 在结果产生前核查 U34 冻结源码。第一世界 H 的前 16 个新方案题上，主损失对词表的梯度范数，cf_n 和 cf_p 为 .006916 和 .054741，另七个为零。原因是 repair 路径通过 C_route 回传。见[复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u34fconfirm.log)。U34 中这两个只能解释为联合更新。其余七个、U26 的平坦门、U30n 的 MultiScale 不走这条路径。新代码在修正路径截断 C_route，保留教师用原 C 的路径，并在每个起点检查主损失不能更新词。54 起点通过。原始轨迹和无修正普通训练不变。

[U34f 补测](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u34f.json) 只重做受影响两类含原始精确重放共 10×3×2，模型、来源、起点、输入、预算、判断同 U34，只有反向不同。um1217_models_u15_{07,08}_82401–03 及对应 books。若更正后嵌套门优势消失，则只能记为更新效果。若它仍比 cf 强，需再测错配粗状态。待 U34 结束才申请同两张卡。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u34f_cost.csv)。

```yaml
execution_surface: acp
resource_profile: 5090-2-spot
image_id: shphd-lite-0911
env_layer: dense_baseline_torch280_cu128_py310 + 1215_attention_update_allocation/env/runtime.tar
```

复用用户授权，所有 Reserved 合计上限四张。Spot 小试总量上限两张 5090。单节点各卡单独训练完整模型，DP=1，更新无累积。Codex 01a27e01-aa37-7fb2-9715-8db9f5cfade0 监控。[执行目录](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u34f/)，代码、配方与本记录在 release 冻结。提交命令 `SCO_PROFILE=5090-2-spot bash Projects/small-model-moe/code/1217_unet_moe/launch.sh u34f dry` 审核后 action 设 submit，远程 job.sh 240 分钟超时。核验 acp_receipts 及 pod，results 的 devices、checked、smoke、train、DONE。每个模型 8 步小试，首项 4 + 4 模型与 Adam 逐位重放。正式状态需全量 loss、梯度、负载、Token、TB 和检查点验收，任一非有限、哈希或恢复失败均不通过。目标轴与更新轴见每模型 tensorboard。损失以所有有效目标加权，同步报告 CE 和负载正则，预检和评估不计入训练量。恢复只重跑未完成部分，保留已有证据。


### U28、工程续接与 U35　哪一部分该随例外改 · 07:08 UTC

[U28](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u28/worlds.csv) 严格两次 Attention 的 43 项无一完整通过四项旧题门槛。带局部卷积的 local_cf、local_ff、local_mm、local_q_n 旧父起点双向最低 93.4、99.8、99.6、99.7%，但未教曲线只有 11.5、17.1、11.1、22.4%。去局部处理的 identity_cf 连老题也没学会。先看同一轨迹能否靠分工修复。U31、U33 进程 143，分别[保留 29 个](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/u31/0705/proof.json)、[10 个](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/u33/0705/proof.json)，原快照、相同命令和资产复核后用 tmux 继续，未重开已完成模型。

**U35 AI 事前。** 现有修正同时改变给专家的读回内容、给门控的依据和直达残差。若改掉已有的正确选路会伤害未教组合，只改读回内容比全改更可能兼顾例外。若直接把同一个条件变换并联在已有专家上更强，新内容经过旧函数会限制修正。若只改门就足够，则不再加大专家。若只扩大步长或换激活数量有用，归因于优化或稀疏性。全程看旧任务保持。

[U35n](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u35n.json) 与 [U35b](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u35b.json)，本地 82404–06，对应 um1217_models_u21_00 和 06 的权重、um1217_inputs_books，沿用 U30 起点、曝光、指标。每种 21 项双向，从 3024 步各续 384 步。all 即 sample16。value 只改 E(A) 里的 A，gate 只改门输入，write 只改直达相加，parallel 并联到 MoE 输出，relative 用原隐藏状态 RMS 缩放并联改变量，另有两两组合，步长、K=4、16 和全通道对照。主看 value 与 all、relative 与 all。必须先满足双向旧题四项均 ≥.90，H 未教曲线、复习末未教与例外各 ≥.80，H−L 正，再换新世界。parent 已学不会的模型仍报告。[独立复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/flowind.log) 校验逐项计算与分流；[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u35n_first_cost.csv) 全部 465024 参数，主前向一样。all 等训练每目标 50512896 实算稠密 MAC，parallel、relative 把基底专家输出截断至 37241856，教师仍传梯度，分支成本不能当作全程训练成本。


### U36 在严格两层中复用同一修正 · 07:11 UTC

**AI 事前。** U28 同一种局部卷积前端下，多个主干接入前已经会做常规题。若关键在下游学习分工，严格两层选择了合适的内容后应能像三次 Attention 一样兼顾复用和修正。若平坦 + 同一修正追平，保留更简单门；若局部版本各自都失败，不能声称两层已经足够。只比较起点相同的直接续训与变体，模型间另报旧题起点与联合结果。

[U36](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u36.json) 本地，um1217_inputs_books82400 和 um1217_models_u28_{13,14,15,16,18,20,21,22,23,27,40}_82400。每项用上述同一快照只补 384 步。严格两次 Attention。比较 local_cf、local_cf_n、local_ff、local_mf、local_q_n、local_flat_aux、local_std_aux/raw/bal。signed_q_n 和 identity_free 分开。新增支路与 U35 相同，主试 sample16，与 orig、only_base、sample_dense、relative 比较，H、H−L 与 .9/.8 判据不变。先看最强普通平坦是否能通过，再看匹配和门是否各有增益。只在此单个世界上开发。[旧版预算检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u36verify.log) 对普通专家并联输出触发仅适用于内容专家的约束。放宽并联两种，保留其他约束。[新检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u36verify2.log) 44 次前向和梯度比对，普通主干用等价的合并状态接口。参数组顺序、未修正的得分和后续学习起点一致。原轨迹还要位级重放。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u36_first_cost.csv) 同前端起点 281664，修正后 392256 个参数。


### U33p 与 U37 哪个状态足以复用 · 07:13 UTC

[U33p](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u33p/worlds.csv) 30 配置，27 个旧题通过。pair 的未教曲线 50.0%，与不给短语变化的 skip 一样。放开历史词组能到 64.9%，复习后旧父平均只剩 36.1%，不是有效替换。新组合识别器本身不解决跨组合迁移。已完成 U27m 的首次中断补齐与验收。U34 的 [实卡与训练](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u34/results/) 两张 5090，前两个 ff 续训均由 0.94686 到 .000005、.007416，3408 步、218112 目标，检查点哈希正确。

**U37 AI 事前，只测量。** 在 U26 与 U30 已能兼顾部分模型后，先判定熟词复用的障碍在检索前还是检索后。仅用切点现有权重，取同表、同分部和物品、两种新方案的前缀，分别替成两个同义旧名。A 为读取后 O 的输出。M 为粗细合并。保持新方案 A 不动、换入匹配旧 M，若在未教同规则内容上能恢复到旧名答对率，替换粗细语境在功能上足够。进一步换成另一张表、不同输入颜色的相同旧名 M；若也能恢复，历史语境有望用作独立于本题的功能信号。若只在换 A 时能恢复，则把定位往前移。若同题有用，跨题失败，应避免用无关样本原状态作中心。错配成配对方案的旧名、只换门、只换粗或细残差，以及完整替换旧输入为对照。例外应不再符合旧名。替换显式使用测验真值关系，不能用于训练或声称自主识别。

本地，um1217_models_u7_02_82400、u27p_00、u27b_00、u27m_00 和对应 books、pair、balanced、pairmid，两个剂量、每名 2048 个 E15 新表情形。每个跨方案配对都要求两解同时正确，分别报告高低剂量、未教和例外。主报告高剂量。使用 fp32 重算，校验同题全替的输出和载入权重哈希。


### U33、U37 结果与 U38、U39 事前　07:18 UTC

[U33](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u33/worlds.csv) 已补齐，单新词可由词组 remap 加修正完成，pair 与 word 曲线 90.9、92.8%。故未证明两词特征本身有优势。[U37 置换](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u37/swaps.csv) 82400，常规高曝光，同表同物的未教题两名都对。每个条件两种旧别名、两个反向世界、每项实际 1052 对，重复的表不能当独立样本。单词极偏、双词极偏、单词中偏、双词中偏四行，原始 1.28 / 50.00 / 11.74 / 50.00%，只换 M 为 .78 / 50.00 / 11.83 / 50.26，只换 A 为 100 / 99.81 / 100 / 49.43，只换门为 2.40 / 50.00 / 23.55 / 60.81。完整旧名为 100 / 100 / 100 / 99.43。异表同方案的 M 不够。旧名总会错例外。对第一类双词任务先解决 A，不能把旧上下文当成通用的路由标签。第二类要同时改变读回和语境。

**U38p AI 事前。** 如果罕见词组难在粗层形成时少看一个词，把完整词组映射回前一个输入，胜过原位或错前两位。同一时间内改两处检验联合需求。若新位置也无帮助，检验 Q、K 和 V 是否需要训练时直接给不同的功能信号。若只无历史过滤通过或牺牲常规题，不能视为成功。每题只看已有 45 个输入，训练与推断均只取末位，显式拒绝全部位置同时预测。它是诊断，整段重算不适合直接用于可缓存语言模型。

本地 [U38p](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u38p.json)，um1217_inputs_pair82400 与 um1217_models_u27p_00_82400。承接 U33p。按切点 3024 步至 3408 步共 384 步。current / previous / earlier 为主对照，各 474240 参数，每目标实算 52171776 训练 MAC。另有共享两次与不共享两次、学习率、组合、稳健性等开发组。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u38p_first_cost.csv)。保持 .9 与 .8 门槛，H 与 L 分开。

**U39 AI 事前。** 只对 U37 的权重和输入分解 A。换同题旧 Q，若 Q 独立恢复，先改粗层查询。换 K 或 V 独立恢复，优先改写或选择细层携带的内容。若两者交互，比较联合替换。再固定 M 为旧名、量化交互。按 K 与 V 的位置把差异定位到最后两位置，直接重建注意力输出和 logits 对照。禁止将旧名配对用于真实训练。


### U34、U30m 与 U39，内容与语境何时协作　07:25 UTC

[U34 配对复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u34/worlds.csv) [pt-dmi47xhj](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u34/) 两张 5090 Spot 已结束。270 项验收。82401–03 同一 mf（粗细合成查询，细键、浅词值）三个起点，H 未教曲线均值直接续训 32.5%，同宽稠密 32.1%，只学公共提取 87.5%（例外复习后均为零），加 sample16 为 85.1%。后者逐个为 82.0、85.9、87.5，复习后未教 76.6、88.3、70.2，例外 78.3、88.4、80.3，旧题最低 99.1、100、100。不能据此说已经跨世界通过全部门槛。只用细查询 ff 的同一修正为 49.2、73.0、24.8。flat_aux 在两次老任务已经学会的起点可以有 95.6、98.0 未教曲线，但复习后例外仅 4.1、2.2。另一起点旧题未学会。cf_n 和 cf_p 仅按联合更新，修正后版本 [U34f pt-220f7tco](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u34f/) 继承已结束的 2×5090 Spot。首两个 3408 步检查点通过，首末 CE .77736→.000005、.011124。N3 [真机](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n3/results/devices.csv) 4×5090 Reserved，前两个各 16777216 目标，更新 2048，CE 9.1618→4.70253、4.69982，检查点相符。

[U30m](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u30m/worlds.csv) 82400 双词中偏，sample16 从直接续训的 26.9% 提至 50.0%，复习后例外 98.0%，旧题最低 94.2%，组合未过。[U39](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u39/swaps.csv) 与 U37 同口径。双词极偏未教的 50.0% 问题只换 Q、K 和 QK 都不动，换第一个词的 V 到 99.81%，第二个词 V 仍 50%。中偏只换 V 为 49.38%，换 M 加 V 为 98.55%。单词极偏与中偏只换 V 为 99.33% 和 100%。极偏两词中别表同名的 Q 投到本题只余 3.68%，说明 Q 与题目绑定，换规则时它不是主要障碍。旧名与真值的映射仅诊断。

**U40p AI 事前。** 只延迟更新 V。对位置 j 的内容，只有 i≥j+1 的查询能看到由 j 与 j+1 的共同信号修正后的 V。原位置只能看到原 V，QK 不变。附加把同一修正的变化量在 j+1 传给下游稀疏修正门（不改变公共路由）。如果原有粗查询能找到正确位置，应在 H 未教上优于给当前位置和给再前一位置，且可同时修正例外。若修正门使用更新后的输入才奏效，位置的内容与例外区分都重要。若未教仍不动，再查训练信号是否足以从多个同词旧义中发现正确的功能。先前整段重编的 U38 只作诊断。若 V 单独有用再试 M 与 V 两处一起改。

本地 [U40p](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u40p.json)，同 U38p 切点与输入 um1217_inputs_pair82400、um1217_models_u27p_00_82400，H/L，阈值同前。三种位置各 474240 参数，前向一致，原位无需对角 V 反传，实算 52586496 对 53415936 训练 MAC。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u40p_first_cost.csv)。Neon AN-F1C6D313A0 写内核与单测。独立整网测试第一次错误使用大于 86 的测试词号，第二次在切断主梯度的分支查词梯度，[修正](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u40test3.log) 为单独打开路径检查因果导数，再关闭检查分流。八项通过。


### U41 跨六个新世界固定预算的底座与原续训　07:27 UTC

U32 64 项完成。第一次验收早于资产注册，[保留失败](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u32audit.log)，注册后只重新[验收](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u32audit2.log)。

**AI 事前。** U34 的 mf 比 ff 三次未教曲线都高，但起点和联合效果有波动。对 82407 至 82412 六个新世界，先从头训练并保留原续训和切点，后续从切点给平坦、显式粗门与粗细查询同一修正。全报含旧知识没学会者。若只有 mf 对比 ff 增益，支持把粗语境用于查询。若 mf_n 和 q_n 对各自平坦门再赢，保留嵌套门。若给同一修正后标准平坦模型追平，收益归学习方法。若 H−L 变大只因为 L 降低，不能说改善。若直接续训已通过，后续修正须有正增量才保留。

[U41](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u41.json) 第一阶段。um1217_inputs_books82407–82412，六个世界 × 双向换量 × 18 组。与 U15、U21 同步长与顺序。标准 std、浅词 cf 全状态给专家 flat、读回给专家 mf 均测 raw、aux、bal。另有 ff、mm、cf、cf_n、mf_n、mf_state、q、q_n、qk_add（沿用 N2 的归一化粗引导，但单读头与内容专家同于 ff）。非标准 mlp 以外的 U-Net 结构固定，std 是同主干平坦 MoE。每个 354432 参数，实算 40090176 训练 MAC/目标，理想 23576832。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u41_cost.csv)。与 U15 一致，3024 步切点、3408 步复习末，218112 目标。比较高曝光曲线、H−L、复习后例外与未教、旧题最低，报告联合通过（每世界 .9 与 .8 同前），另看高水平起点上的差，逐世界配对。对比标准平坦与同架构平坦门的证据分开。各子项不单凭最优点选择。U34f 的两卡已确认 SUCCEEDED 后复用。

```yaml
execution_surface: acp
resource_profile: 5090-2-spot
image_id: shphd-lite-0911
env_layer: dense_baseline_torch280_cu128_py310 + 1215_attention_update_allocation/env/runtime.tar
```

复用用户授权，所有 Reserved 合计上限四张。Spot 小试总量上限两张 5090。单节点各卡单独训练完整模型，DP=1，更新无累积。Codex 01a27e01-aa37-7fb2-9715-8db9f5cfade0 监控。[执行目录](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u41/)，代码、配方与本记录在 release 冻结。提交命令 `SCO_PROFILE=5090-2-spot bash Projects/small-model-moe/code/1217_unet_moe/launch.sh u41 dry` 审核后 action 设 submit，远程 job.sh 240 分钟超时。核验 acp_receipts 及 pod，results 的 devices、checked、smoke、train、DONE。每个模型 8 步小试，首项 4 + 4 模型与 Adam 逐位重放。正式状态需全量 loss、梯度、负载、Token、TB 和检查点验收，任一非有限、哈希或恢复失败均不通过。目标轴与更新轴见每模型 tensorboard。损失以所有有效目标加权，同步报告 CE 和负载正则，预检和评估不计入训练量。恢复只重跑未完成部分，保留已有证据。


### U32、U34f 复核与 N4 真文本主题交叉　07:30 UTC

[U32](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u32/worlds.csv) 32 个起点均未完整通过旧题线。相位 3 的 mf 在 H 为 71.0，原始 ff 为 20.6。mf 复习后例外 91.0，旧父只余 56.5。把组合都放在同一完整块内有机会改善，不能仅靠这样排输入。[U34f](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u34f/worlds.csv) 60 项完成，pt-220f7tco 成功。修正后 cf_n 的 H 未教为 90.7、47.4、95.6，中间一个旧父最低仅 1.0%。第一项复习后例外 44.5%，末项 92.8%。不能说门本身稳定解决例外。U41 [pt-blic3ahc](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/u41/acp_receipts/) 两张 5090 Spot，先两项 std_aux、std_raw 4.55835→1.41089、1.41003，3408 步，各 218112，哈希正确。旧题未学好不剔除。

**N4 AI 事前。** N3 已有两个新起点的轨迹中，mixed_aux（粗细 Q，细 K，浅词 V）平均 4.34364 对 std_aux 4.47957，但 fine_aux 同有浅词 V 的 4.34953 离它很近。N3 直接叠加块打分的 coarse_flat 虽低频首见 6.95382，但整体恶化至 4.55491，未达到共同目标，放弃这类候选。换成真实相关主题来比较绝对预测和利用公共知识的增量。在固定低曝光下，若粗细结构在有相关主题和无相关主题之间的 NLL 差更负，同时有相关主题时绝对 NLL 更低，才支持它更会利用这部分公共信息。如果只是整体更好，就保留其语言建模价值，继续找促进迁移的结构。若仅重复词更好，不算低频首见通过。若只有平坦版本做到，拒绝显式粗门有益的断言。

[N4](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n4.json)，um1217_inputs_wiki 与 ce1216_corpus_wikimix。R17 原有真实混合语料。九个主题，每轮把三个低频主题各固定为 256 个片段，九次轮换中每个主题三次低频，原始身份和训练位置相同。该组另外两个主题有两次 1024+4096，一次 0，挪走的 5120 个片段由另一组补齐。其余背景 65536，详见[核查](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n4design.json)（最初交互式检查未指定 bincount 长度，已修正）。各起点相同洗牌。每模型 76544 × 256 = 19595264 个目标，2392 次更新，DEV 2304 × 256，保留独立 EVAL。三个新起点 2911–2913，20 模型，540 次。无主题标签。每主题等权。主读出 rare（所有低曝光）及 transfer（with−without），并报告 with、without，全部与文内低频首见。区间按同一起点和主题内部文档配对抽样 2000 次，主题固定。

主要对比 mixed_aux 对 std_aux、fine_aux，cond_aux 对 mixed_aux，lex_aux 对 std_aux 及 eq_lex_aux。保留 std_raw、std_bal、eq_aux、eq_raw、eq_lex_raw、mixed_raw 和 mixed_bal。另加 cond_raw、nested、qk_add、width128，和仿合成读取专家的 mixed_read、fine_read、cond_read。区别粗匹配、浅 V 和粗门。主组均 6623488 参数，每目标理想训练 MAC 10475952，实际稠密 11851776。eq 普通堆叠 6626592 / 10458336 / 15230208。把激活计算和真实耗时区分开。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n4_cost.csv)。N3 确认结束后才提交。

```yaml
execution_surface: acp
resource_profile: 5090-4-reserved
image_id: shphd-lite-0911
env_layer: dense_baseline_torch280_cu128_py310 + 1215_attention_update_allocation/env/runtime.tar
```

复用用户授权，所有 Reserved 合计上限四张。Spot 小试总量上限两张 5090。单节点各卡单独训练完整模型，DP=1，更新无累积。Codex 01a27e01-aa37-7fb2-9715-8db9f5cfade0 监控。[执行目录](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n4/)，代码、配方与本记录在 release 冻结。提交命令 `SCO_PROFILE=5090-4-reserved bash Projects/small-model-moe/code/1217_unet_moe/launch.sh n4 dry` 审核后 action 设 submit，远程 job.sh 240 分钟超时。核验 acp_receipts 及 pod，results 的 devices、checked、smoke、train、DONE。每个模型 8 步小试，首项 4 + 4 模型与 Adam 逐位重放。正式状态需全量 loss、梯度、负载、Token、TB 和检查点验收，任一非有限、哈希或恢复失败均不通过。目标轴与更新轴见每模型 tensorboard。损失以所有有效目标加权，同步报告 CE 和负载正则，预检和评估不计入训练量。恢复只重跑未完成部分，保留已有证据。


### U35 和 U36 结果，浮点复核　07:34 UTC

[U35n](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u35n/worlds.csv) q_n 三个世界（六个起点），四项旧题线全过的这些方法在 H 的未教曲线、复习末未教、复习末例外均值依次为 all 90.1/76.2/77.3，gate 88.8/84.5/3.1，value 90.0/76.8/66.7，write 90.9/83.2/83.0，parallel 91.1/85.9/86.1，relative 89.1/83.5/92.7，all_dense 36.6/20.4/71.7。门只能选择已有变换。此处单独变门没能修好例外。并联更新也能做到，后续把它给强基线。[U35b](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u35b/worlds.csv) cf 有一个未学到旧父，三世界含失败时 gate 例外是 0，relative 例外 84.4%，末未教仅 67.0%。不能据此判定任何一种修正跨底座有效。

[U36](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u36/worlds.csv) 55 配置含四项旧题线通过的 40 项。严格两次 Attention 可以做到一次，signed_q_n + relative 为 96.6/89.4/94.2，旧父最低 98.9。普通 local_std_raw + sample16 为 91.3/95.7/15.0，local_std_aux 70.3/90.9/3.7。两种前端不同，不能归因于门。测试多世界前不升级为主线。

**U35rn、U35rb 工程事前。** U35 的 all 与 U30 的 sample16 配置数值相同，旧状态、4096 校准样本、投影和字典哈希相同，但十二条 final 均不逐位一致。观察最早差异在第 1 至 3 步，11/12 仅梯度范数，1/12 还含辅助项。AI 事后假说为 all 把用于残差与门的同一次加法变成两个加法节点，改变了梯度累加顺序。新增只用同一个节点的 replay，其他分支保持，严格比较每步 rows/count/lr、完整终点和 checkpoint 中模型与 Adam。若一致，保留 U35 内部对照，并标记小扰动可放大。若不一致继续定位，不能当成完全复制。um1217_inputs_books82404–06、um1217_models_u21_00 和 06 对应三个世界，仅原续训与 shared 两组，每个 384 步。本地 [U35rn](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u35rn.json) 与 [U35rb](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u35rb.json)。


### U35r、U38p、N3 完成与 U43 联合特征　07:39 UTC

[U35r](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u35_rounding/results.csv) 两个底座各三世界两方向都恢复每一步、模型、Adam 和计数的逐位一致。唯一工程变化是共用加法节点，原 U35 中两次加法反传顺序的微小差会传到学习结果。保留同一版本内部比较，跨版本不宣称更新完全一致。高分不能只看一个起点。[U38p](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u38p/worlds.csv) 全部 88 通过复算，前移一位 84.9%，当前位 50.0%，错前两位 58.3%，复习后前移一位未教 88.1%，例外 98.6%，旧父最低 99.9%。拿掉历史屏蔽未教 60.2，旧父最低 69.9。只用第二个词的特征，同时保留两词新旧标记，仍有 87.4%，说明这组还可利用单词捷径。U40p 前五个完整配对已复算，尚未全批验收，严格因果前移 90.3，原位 50.0，错位 51.7，不更新 50.0。详见最终表。

[N3](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n3/paired.csv) pt-1laizs09 已验收 156 项。两起点 DCLM 每项 16777216 目标，开发集同 N2。mixed_aux−std_aux 全部 −.13593 [−.13911,−.13295]，低频首见 −.02950 [−.03770,−.02131]，仅改用浅词 V 的 lex_aux−std_aux 为 −.12733、−.03271。普通堆叠 eq_lex_aux−eq_aux 为 +.00626、−.02356。mixed_aux−fine_aux 为 −.00588、−.00341，两项均跨零。cond_aux−mixed_aux 为 +.00771、+.00169。qk_add−fine_aux 首见 +.00082，未复现 N2 首见优势。coarse_flat−bias_same 全部 +.20266、首见 −.02558，不保留。探索的 g_ff_xm−g_ff_xx 只把专家 SiLU 门从读后状态改为读前粗细残差，全部 −.01095 [−.01237,−.00951]、首见 −.00763 [−.01100,−.00392]，两起点都为负。所有对比处于开发筛选，未经多重比较校正。N4 已于 N3 结束后提交 [pt-84y8m8xu](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n4/acp_receipts/)。

**U43p AI 事前。** 不查词表，不给短语或功能标签。把已有两个词向量二次交互映到 384 维，所有位置用同一变换。由 4096 条已有前缀的所有相邻激活拟合二阶矩 S，P=λ(S+λI)⁻¹，λ=.01。已反复见过的方向被压低。新信号 φP 经过同一个 16 维可学投影，两个输出各自修正原位或上一个 V。它们同时有资格计算。仅从预测损失学习，无旧词硬查表。只有在第二个词已经可见时才可读新值。无未来信息。参数总数固定。假设可由误差自行找到需要修正的位置。若与只改前一位接近，且优于只改当前位，保留双路。若不保护和打乱保护方向也同样有效，去掉二阶矩。若优于它们但仍不能通过旧题和例外，需找压力没落到相应组合的原因。高低曝光和旧题判据同 U40p，低曝光父规则可能未学会，另报而不算知识保持成功。

[U43p](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u43p.json)，本地同 U40p 两方向起点与数据，um1217_inputs_pair82400、um1217_models_u27p_00_82400。both/previous/current/tie 主对照各 474240 参数，58401792 实算训练 MAC/目标，二阶矩在 power=1 时折进小矩阵，校准另计。另有可学软选择、同宽稠密、SAE、低维和学习率控制，非等算的只做开发。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u43p_first_cost.csv)。Neon AN-2FED3161AC 实现连续特征及控制。Astra 核查折叠、全网络未来位置零梯度、重放与两类损失分流，[11 项通过](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u43test1.log)。


### U44 两个单词各自都不能识别功能　07:41 UTC

**AI 事前。** U38 的单词捷径使“学到了组合”的结论不成立。复用同一个 E15 世界和原来的 4 个变换，将同一组两个新方案的名字改成两行两列四种搭配。第一种名称取对角线两种写法，另一种取另两种。每个组成词在两种不同规则中完全同频。每个方案、输入颜色、阶段内 4 次不变，两个写法各 2 次；训练前后使用的组合完全不重合。老规则的 8 个词组也保持 H/L 词频相同。本实验单词捷径和同义词曝光分摊同时变化，不能从新旧准确率差认定原因。直接以同表同色四次全对检验联合识别，不根据词频或簇形状推断。

[生成与验证](../../../../../Projects/small-model-moe/code/1217_unet_moe/square.py)，um1217_inputs_e15w82400 与 um1217_inputs_books82400。生成 um1217_inputs_square82400，每个父方案 10240 对 2048；另有 um1217_inputs_sqextreme82400，12160 对 128。后者有低剂量旧题未学会的风险，前者用于看常规题先会做时是否仍有收益。常规后切入新规则时间、测试表、真值、三个阶段和固定长尾曝光同 U15。尾部评估 4 方案 × 2 写法 × 2048 相同题。每组同一题两方案四个答案联合记一次，跨组及 H/L 双向等权。先复测直接续训及保存切点。如果旧任务本身未通过，后续结果仅解释学习障碍。如果切点两边都学会，重点比较新学习与复习后旧题。四项旧题线仍按原定义，额外明确低曝光起点与复习末。后续修正只能用已授权的无标签信号。

[U44](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u44.json)、[U44x](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u44x.json) 本地。每种各 16 个主干 × H/L。完整训练参数、每目标 MAC、更新与冻结点、模型定义均继承 U41，full report 含标准三基线、平坦、显式粗门和合成最稳的 mf。技术预期为逐色、逐段核对别名平衡，两处任一词独立预测不能让四个全对。只读旧证据。


### 跨名称类型复核同一个位置学习器与 U45 事前　07:43 UTC

[U40p](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u40p/worlds.csv) 98 项完成。按 H 曲线 / 复习后未教 / 例外 / 旧父最低，value_gate_previous 90.3/90.1/99.2/99.6，current 50.0/50.1/99.2/99.6，earlier 51.7/54.9/99.9/99.7。仅 V 不额外给修正门位移时 previous 91.8/96.4/90.5/99.7。取消历史保护 76.3/81.2/77.1/55.3。只更新旧功能不学例外 92.3/97.9/0/100。稠密支路 32.4/12.5/99.8/99.8。[N4 pt-84y8m8xu](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n4/results/) 首两个 2911 下 std_aux 2392 步，共 19595264 目标，CE 9.22449→4.30377 及 9.22479→4.28687，哈希正确。

**U43b、s、m AI 事前。** U43p 前七项配对复算显示双路 89.1/88.8/89.3/99.4，强制前一位 89.6/85.1/97.2/99.5，强制原位 81.5/91.3/81.1/46.0。去保护 79.8/64.5/73.7/10.6。若确实总结到当前和前一位两种作用时机，单词数据新词一到就能用，双词则需协调前后。原任务单词的下一词也是已知的，故不预设它只能利用原位。若常规规则两组都已学会时 H 与 L 追平，则证明的最多是学会后可复用，并未证明超过学会阈值后增加公共知识还会放大收益。若双词中偏两处都不够，复核旧上下文也要改变的 U39 诊断。

本地，配方 [单词中偏](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u43b.json) um1217_models_u27b_00_82400、um1217_inputs_balanced82400，[单词极偏](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u43s.json) um1217_models_u7_02_82400、um1217_inputs_books82400，[双词中偏](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u43m.json) um1217_models_u27m_00_82400、um1217_inputs_pairmid82400，20×2 各从 3024 步开始，主对照同 U43p。所有低曝光旧父另报。

**U45 AI 事前，冻结干预。** 对 U43 四组 both 的已验收 3152 和 3408 权重。禁用原位贡献，禁用前一位贡献，两者都停，单独关闭读后修正，单独阻止修正门读取位移，交换位置。有一支关闭导致高曝光未教下降而另一支作用小，才支持它读了相应位置。若必须两支则写协同。与低曝光及复习后保持比较。若取消读后修正保留未教、破坏例外，支持两职分工。查看两个方案各自的贡献强度，不从范数直接推断功能。只做前向，逐点核对原模型与保存预测。


### 工程续接　07:49 UTC

07:47 左右本地多条日志停在同一时间，u43p、u43s 没有退出码，tmux 和进程均已消失。保留 35 和 8 个已生成 metrics 的配置与未完成分支原始痕迹，在 [中断目录](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/) 写校验证据。沿用各自 U43 事前、原冻结源码和相同参数，先查每份来源与代码哈希，仅恢复未完成项，完整性核查后才引用。其他仍在运行的作业不重启。


### 07:58 UTC 技术续接和最新优先级

07:47 共享盘本地续跑明确两次报 ENOSPC，07:56 和 07:57 ACP 容器确认原 n4 四个进程都等待 futex，四卡均为 0% 利用率。U41 两卡也一样。保持 N4 作业和原目录不变，在原作业以同一 release 和同卡数续接，无新排队。依照 [修复脚本](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/recovery0758/recover.sh)，严格重检发布、数据、物理卡、已完成 final SHA，只重新计算缺失项，临时盘独立目录，核对后归档。U41 同。当地 u31、u43p、s、b、m、u44、u44x 用同一办法。已完成 n4 60/540、u41 120/216，挂起与补跑耗时不作为算法收益。当前研究者锁定 fine_aux 和 mixed_aux，下一批优先逐层 Top-2 全局 Transformer 的原生值、同浅层值与三种均衡。延后 N5 关于相邻值的计划。


### N5p　强基线与 V 的最小交叉对照　08:12 UTC 事前

**研究者最新决定。** 先解决「多尺度语境与细粒度信息的分工，能否促进 Common Knowledge 的复用与 Long-tail Knowledge 的学习」。先测标准逐层 MoE 与 U-Net，各自只切换最后一层 V。再验证 QK，最后验证 Router。冻结 fine_aux 和 mixed_aux。停止扩展其他结构，历史保护和 KV Shift 归入旁支。主模型为 pre-RMSNorm，三层全局因果 Attention，每层独立 Top-2 GELU MoE，四头四专家。上轮 std_aux 是 U-Net 基线，早层没有路由，不能算逐层强对手。

**已有证据。** N3 相同两根 DEV，fine_aux 和 mixed_aux 整体 4.34953、4.34364，逐根胜负互换。两者都是平坦路由，只差末层 Q 从细层 F 到混合 M。旧 [F2](/data/250010109/MoE_Router/experiments/1216_causal_experts/f2_decision/scores.csv) 的 fair_top_plain_dense 组 aux、bal、raw 为 3.84078、3.85383、3.86078。N3 的 eq、std、fine、mixed 同组三者中 aux 整体都最低。N2 有反例，不能假定所有模型都偏爱 aux。按研究者指示固定 aux 作主表，逐层对手另测 raw 和 bal 以确定是否更强。均衡来自各层自己的选择，aux 为层均损失，系数 0.01，bal 为逐层独立选路偏置，步幅 0.001。

**AI 预测和反例。** 浅层 V 能把先前的词直接传给末层。若主要靠词形复用，则两种骨干换 V 后低频重复都下降，而首见不稳定。若多尺度确有额外价值，给普通骨干同样的 V 后，U-Net 在首见和整体仍应获益。若只赢重复，不能声称常识迁移。若 U-Net 输，撤回该优势。若只有本身有利的总参预算获胜或只在同一代理数据上赢，结论限于该条件。任何单次自然语料频率分桶都无法识别公共知识复用。后续以固定尾部曝光、相关常规结构换量与旧题保持验证。

[冻结配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n5p.json)，[代码](../../../../../Projects/small-model-moe/code/1217_unet_moe/per_layer.py)，[逐项账本](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n5p_cost.csv)。DCLM um1217_inputs_dclm、ce1216_text。三个新根 2831–33，DEV 4096 篇。训练流每根一致，65536 篇×256 预测，2048 更新，单卡 32 篇。bf16 AdamW 0.002 余弦，5% 预热，衰减 0.1。每构型一套超参，相同训练时长，不调 LR、不早停。先用授权的两卡 5090 Spot 小试，共 16×3 单卡独立训练。提交前验输入和时钟，原冻结要求内完成工程测试与恢复验证。

等参 P 6624000 / 3870464，等激活 A 5868288 / 3492608，原 U 6623488 / 3491984，分别是总参 / 每目标前向理想 MAC。均含完整词表投影，含全部因果边和被选的两个专家。实际实现三者都用固定形状 BMM 计算全部专家并遮罩，吞吐按实测训练时钟，另报完整用时。P 和 A 都是三层，FFN 隐宽分别为 256 和 133。U 的高分辨率局部层和两个粗层原先是 dense，最后一层 MoE。矩阵只裁定现有完整骨干与浅 V 的实用收益，不能将骨干差直接归为压缩。随后用相同逐层子模块改变中间层的信息路径消除混杂。

主比较固定 aux，分别在 P、A 预算表内算普通原生 / 普通浅 V / U 原生 / U 浅 V。浅 V 只把末层 V 的输入换为同一词嵌入加位置，保持同一层归一化及 V 投影。比较两边各自差和差中差。在原 U 内第二步固定浅 V，从 Q=K=M 仅把 K 换 F 得到 mixed_aux，再仅把 Q 换 F 得到 fine_aux。锁定三者的差及两种 V 的主差，暂不增加新门。低频按原训练集累计词频后 20% 质量，首见指此前在当前前缀没有同 token。预先区分 DEV 与后续独立 8192 篇 EVAL。按文档和训练根配对，主按整体和低频首见，低频重复单列。报告所有设置和同方向根数。无论开发输赢都进独立对照。


### U47　错指证据时能否保留细粒度匹配　08:29 UTC 事前

**研究者问题。** 结合恒杰的报告，避免把两个已经分过票的注意力分布相加。检验能否在同一证据池内减少粗匹配的误导，并独立改变细匹配的学习率。[问题 12.14](../../problem_anchors/12_attention_update_allocation/subanchors/12_14_unet_moe_anchor.md) 的核心仍是多尺度语境能否促进公共知识复用并加快低频学习。先方法收益，再看原因。

**AI 依据。** [恒杰的报告](../../../../../Projects/small_model/users/HengjieCao/code/loop/LOOP_V3_BREAKTHROUGH_REPORT.md) 中三种独立归一化的 loss 3.7326、3.7307、3.7295 比 3.7222 差。他的槽位联合竞争与浅层 V 是复合对照，不能推出同位置的粗细匹配怎样融合。U41 已验收 216/216。[逐根结果](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u41/worlds.csv) 中高量 mf 的未见映射配对准确率曲线均值 37.3%，q 为 20.7%，增加 Nested 的 q_n 为 32.6%。mf 高低两组进入长尾前的父规则配对正确率 98.9% 和 5.7%。原先高低迁移差混入了低量组没有学会的因素。U27b 82400 的均衡剂量下 mf 为 100% 和 99.6%，且低量 AUC 28.5% 比高量 25.7% 高。增加 Common 不必带来额外收益。

**AI 方案。** 同一头把 QK 切为宽度 1/4 的 C→F 和 3/4 的 F→F，分别除以各自宽度的平方根得到 c 与 f。所有合法位置按 exp(f) × [1/8 + 7/8 sigmoid(c)] 一次归一并取同一浅层 V。任意一对位置的相对权重只被 c 改变 1/8 到 8 倍。细路分差超过 ln(8) 才有两两保序保证。没有证据、伪相关、多个干扰项或错误的 f 都能破坏实际预测。C 和 F 是信息来源，不能直接解释为已自动分离出 Common 和 Tail。

[配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u47.json) 复用 um1217_inputs_balanced82400 至 82402。三根训练、双方向交叉，82400 兼作复现。每个旧功能每根两次训练交换相关量 10,240 对 2,048，表格和总量配平，对应后段完全相同。45 个输入只预测最后一个输出，共 218,112 次预测。四种新政策各有 4 个见过且相同、4 个见过但应翻转、8 个未训练变换。每种政策 256 个训练样本，合计 1,024 次长尾。三个世界 8 组 × 双向，共 48 个单卡训练。本地 MIG 顺序。沿用 U27b 中的读出专家与 aux。旧书本任务仅作受控机制筛选，逐层强基线比较见 N5p/e。无人工位置门、无输出记忆、无新增教师或显式簇标签。

对手 ff、mf。dot 复现拼接缩放，glob 按 exp(c)+exp(f) 归一，gate 按上述有限粗支持。以原训练的后段 all=0.1、token=2、experts=0.5 为准。fast 只把末层细 QK 的 AdamW 组 0.1 改成 0.15。both 两路改成 0.15。local 与 fast 仅将 C→F 改成 F→F。前段必须逐位同起点，gate、fast、both 切换前同权重。各项参数 354432，每目标理想 MAC 7858944，实做非矩阵开销另计。[计数](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u47_cost.csv)。Neon AN-9D1BDD7907 提供算子和单测，Astra 对接模型、AdamW、计数和独立验收。

**事前预测与取舍。** 未见映射配对正确率随固定曝光的曲线均值与例外正确率同时改善才考虑复用。若只能复述旧规则，翻转题必败。fast 相对 gate、both 比较加速是否特异，和 local 比较是否需要粗条件。检查新旧规则、原题、父规则的前后配对准确率及高低量差中差。双剂量起点父规则未过 90% 则不能声称学会之后的复用。原题或已会父规则掉至 90% 以下不称保持。三根只作筛选。若 gate 输给 dot 和 mf，停止把有限支持当作有效方法。若非线性只靠速度或额外容量获益，则进入等更新或更简单的对照。


### N5p 开发结果、N5e 强对手复验和 N6p QK 对照　08:32 UTC 事前

**已测。** pt-wyt4eb5t 的 48 个单卡训练完成，首批回读 DEV 共 1,048,576 个目标，其中低频首见 168,573，低频重复 40,901。普通逐层 P 的原生 V 与浅 V 整体 4.56375、4.58507，U-Net 为 4.44718、4.34552。给 U-Net 换浅层 V，重复 6.04006 → 5.30393，首见 6.99333 → 6.96024。P 的首见 7.00226 → 6.96851，首见改善与 U-Net 接近，重复差很小。fine_aux 和 mixed_aux 为 4.34246、4.34209。P、A 原生和浅 V 分别比较三均衡，按整体事前选择标准每组均为 aux。逐项回查见 [独立复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n5p/scores.csv)。

**判断变化与反例。** 浅 V 不是给所有骨干通用的整体增益。尤其重复词，当前差异很大。不能从这组比较推出优势由压缩或粗匹配带来。若给旧 U-Net 同样的浅 V 后 fine 与 mixed 仍接近，撤回显著粗匹配效应。若同三层逐层模型跳接就已解释改善，不能归因于多尺度。后续限定只对齐同一组模块改分辨率。

**独立复验。** [N5e 配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n5e.json) 完整保留 N5p 全部 16 款，不删败者。2841–2845 五根各 65,536 篇训练，单模型 16,777,216 目标。N5p、N5e 每模型一个超参方案。末步一次评估独立 8192 篇，共 2097152 目标。工程短测仍用 DEV，训练中途不看 EVAL。EVAL 与训练、DEV 无重复完整 token 行，是本轮固定对照的留出集，1216 的其他方法曾评它。P、A 分别看总参和有效 MAC。主要先问原生与同浅 V 的 U-Net 是否同时胜 aux 的 P、A，逐根报告整体、低频首见、低频重复、吞吐和配对重采样区间。另看两边 V 的差中差和 fine 与 mixed。若未在首见胜，不把重复复用外推到 Common 帮助长尾。锁定 N4 全部验收及释放之后、单节点 4 × 5090 Reserved，80 训练。未授权改变训练长度或调参来挽救 EVAL。

**AI 预测。** N6p 检验 U47 的打分方法在自然文本是否比已有效的 mixed_aux 有独立贡献。若粗路错指时的主因是过度支配，gate 应优于 dot，特别是低频首见。若细粒度更新不足，fast 应优于 gate 和 both。若 fast 不能赢 local，不能认定运用了粗语境。若更简单的 mixed_aux 或 fine_aux 整体和低频首见仍更好，停止推广此变体。保留 glob 作为只做全局共同竞争的对照。

[N6p 配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n6p.json) 用 um1217_inputs_dclm、ce1216_text，复用 N5p 三个开发根、同输入顺序、预算、浅 V、平坦 aux、训练与评估协议。QK 每头切 16/48，VO 不变，末层专家作用在注意力后的状态。与 U47 不同，自然语料没有明确阶段，全程只用下一词损失与相同负载均衡。末层细 QK 学习率乘 1.5，both 两路一起乘。正常模型每目标理想 MAC 3491984，共 6623488 参数。显式分数逐元素成本与实测吞吐另报。N5p 已成功结束，申请原两卡 5090 Spot，6×3 项。与 N5e 均预先独立锁定，N6p 不参与 N5e 的选择。


### N4 已验收，N6p 与 N6s 尺度控制　08:39 UTC

**工程与失败记录。** [N4 回执](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/recovery0758/n4_acceptance.json) 原始 60、在原作业内补齐 480 项，持久存储独立复核 960 份新快照、所有 540 份最终权重、训练记录与流，未动四个卡在写盘的旧进程。确认训练及回传退出码均零，四卡利用率为零，原四个进程仍在 futex_wait_queue。用户已明确授权，08:37:11 释放 pt-84y8m8xu。平台 SUSPENDED。此前 U41 同条件已释放。保留中断文件与原始日志。[独立 EVAL 四卡回执](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n5e/acp_receipts/) pt-m22cput4 已提交，资源核算时仅另有两卡 Spot。

**AI 判断变化。** pt-3rlf1i86 的 N6p 18 项已完成。[三根 DEV](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n6p/scores.csv) 的 gate、fast、both、local 整体 4.34992、4.34568、4.35111、4.35435。dot 和 glob 为 4.34373、4.34335。低频首见 fast 6.96876 仍高于 gate 6.96622、dot 6.96158 与 mixed_aux 6.95561。有限粗权重可以防止极端粗分盖过已经足够强的细分，但未使模型学会更好找证据。显式分数比 fused 注意力还慢。否定此变体的实际改进。U47 第一根 fast 高量未见映射均值 66.9%，第二根 0.5%，第二根原父规则仅 75.1%。保留联合匹配比从头固定位宽硬分更有价值。

**N6s AI 事前。** 复用 [N5p](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n5p.json) 已验收的 p_native_aux 和 p_shallow_aux，单独补上同样三层全局注意力逐层 Top-2 的全长跳接与四倍压缩，二者各普通 V 和浅 V。四个新增构型使用同一初始化顺序和完全同一批数据。先看跳接本身是否改变预判，再看压缩相对跳接。若压缩促进公共知识复用，至少对低频首见应有一致净益。若仅重复好则限于文本内复用。若同模块压缩不胜，不能用早层为 dense 的 U-Net 整体优势给尺度归因。即使出现正差异，也仍需排除中间层有效 token 减少等效应，不能证明语义层次形成。[实现](../../../../../Projects/small-model-moe/code/1217_unet_moe/scale_control.py) AN-90E3FFF337。末层收到 (F+C)/√2，C 为中层处理完整前缀或最近已完成 4 词块的因果表示。只在末层替换 V 输入。保留三层 load、aux 独立归一和步数。

[配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n6s.json) 复用 DCLM 的 um1217_inputs_dclm 与 ce1216_text。DEV 三根 2831–33，单项 16,777,216，2048 步。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n6s_cost.csv) 同为 6,624,000 参数。每目标 3,870,464 或 3,414,848 理想前向 MAC。按同参数判断，并与原 A 低成本基线同报。两卡 5090 Spot 12 项。


### U47 完成与 U48 同起点更新位置　08:42 UTC 事前

**测量。** [U47](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u47/arms.csv) 48 项已验收。高低量父规则在切换前，mf 为 98.2% 和 97.1%，六次配对训练的十二个剂量分项全部超过 90%。gate 和 fast 为 75.8% 和 35.1%。未见映射曲线取八个非零曝光点平均，高量 mf 38.5%，gate 37.4%，fast 34.1%。高量例外结束准确率分别为 91.7%、39.7%、41.2%。三个世界同剂量训练，gate、fast、both 使用同一个前段状态，首世界加速的正方向没有延续。拒绝把此法推到确认集。mf 复习后父规则只有 72.6% / 63.2%，未解保持。

**AI 预测。** 先在原来会做的状态上区分「更新 QK 更容易找对证据」与「需要 VO 改写内容或专家新变换」。复用三个 mf 训练根与交换剂量两方向，在第 3024 步保存的网络、优化器、学习率时钟、RNG 和数据游标上分叉。只续最后 384 次更新，第一组须逐步和结尾完全复现，否则不裁定。若 QK 加速相对 VO 加速更早学会例外且同时改善未见映射、旧规则保持，在真实语料做阶段无关的对应方法。若在含其他更新或只开专家的配对中都不占优，不再单独许诺快 QK 有利。若不让其余路径更新也会忘，不能把干扰归给粗匹配。干预的是优化器参数组，并非输入标签。

[U48 配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u48.json) 原方案、末层 QK 或 VO 单项 0.1→0.15，三者其余更新不变。再看词嵌入与专家可训时关闭或分别开启末层 QK 和 VO，最后去掉专家更新。所有倍率相对 0.0012 后段基础步长。词嵌入一直乘 2、开放的专家乘 0.5。零倍率仍算梯度并更新 Adam 状态，实际计算同额。只改变末层两个等宽投影时参数预算完全相同。每组两剂量交叉三世界，42 项本地训练。测原题、父功能旧正确集合条件遗忘、未教映射与翻转的八点均值和复习后表现。可用起点是从已知 U47 中选出的，不作独立确认。资产 um1217_models_u47_01_82400–02 和 um1217_inputs_balanced82400–02。


### N6s 同模块压缩失败与 N7s 最小定位　08:45 UTC 事前

**测量。** [N6s](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n6s/scores.csv) pt-epnvrc3d 12/12 项，三层全局逐层 MoE，原生 V 的 skip / pool 为 4.53926 / 4.69570，浅 V 为 4.56066 / 4.62038。浅 V 的首见 6.95572 / 6.99459，重复 6.60923 / 6.71864。否定只需将中层均值压缩即可复制收益。旧 U-Net 仍有局部前层、学习池化、不同深度及专家位置。

**AI 预测。** 固定 mixed_aux 的细 K、混合 Q、浅 V、辅助均衡专家与完全相同初始化。用三格补齐原 U-Net 首层因果窗口 16 / 256 × 步长 4 / 1，保留原跳接。步长 1 时块内 softmax 恒为 1，因此保留池化的 1024 个名义参数但没有有效梯度。若主要是局部检索带来可用的细键，改 256 时应退化，改成全长中段则不一定。若需要粗语境，局部首层的四倍压缩必须比全长的同模块更好。若主要只有压缩节省成本，按质量和实测成本分别记录。另给原逐层 P 的两种 V 都换首层窗口 16。若这已追平，不归因于 U-Net 独有结构。原 P 每层全局的强基线始终保留。原生 V 和浅 V 不在此处再调参。

[配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n7s.json) DEV 2831–33，与 N5p 逐根相同轨迹，um1217_inputs_dclm、ce1216_text，16,777,216 个训练目标。沿用 N5p 的三组已验收权重和预测作对照。5×3 小试，两张 5090 Spot。全长中段约 4.40–4.46M MAC，原压缩约 3.49–3.55M，只作等参解释。局部 P 约 3.81M。[计数](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n7s_cost.csv)。另外 N4 首次评分在 V32 文档哈希的 Python set 报错。已验证 bytes 与 numpy.unique 对 DEV/EVAL 都返回 2304，改为先核哈希再转固定字节，保留[原失败日志](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n4post.log)，不改训练。


### N4、U48 判断变化与 U49 调制位置　08:53 UTC 事前

**N4。** [20 构型×9 分配×3 根](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n4/paired.csv) 完成独立原始计数和配对不确定性。每个主题稀有状态固定 256 段，比较同一主题有无同父类另两主题共 5120 段，九主题等权。稀有主题的低频首见 mixed_aux 比 fine_aux 低 0.01793，配对 95% 区间 −0.02689 至 −0.00979。但从增加同类材料获得的下降为 0.01665 对 0.02321，差中差 +0.00656，区间 +0.00106 至 +0.01203。三根方向均不利。不能从绝对准确推导更强迁移。九个主题固定，不代表所有主题。eq_lex_aux 是旧的末层 MoE 对照。nested 的 QK 为 mm，只能与 lex_aux 分离路由效应。N4 不能替代 N5 的逐层强基线。

**U48。** [同起点 42 项](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u48/arms.csv)。原始六条续训逐步复现。高量组未教映射八点配对正确率，原版 38.5%，末层 QK 加速 38.0%，VO 加速 38.9%。从原来正确的 12067 对里，复习时分别失去 3275、3433、3380。相同基础上只放开词嵌入与末层 QK，失去 2043，但高量复习后例外仅 2.3%。检索原色与按政策换色是不同功能。如果一个前缀里原文只有粉、红、银、紫，换不同计划可能输出蓝或琥珀。真实输入见 balanced82400 中 tail_x 第 0、2048 行。训练没有位置标注或答案门。仅调整相似度无法保证学成变换。仍需检验匹配调制与内容调制。

**U49 AI 事前。** [配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u49.json) 保留完整的 q(M)·k(F) 联合匹配及一次归一化。每头将已完成块 C 或逐词 F 从 96 维投至 192 维 ReLU，保留最高 12，按头 RMS 归一，经零初始下投影后给出 g = 1 + tanh(Wz)。q 组对查询逐维乘 g，再与同一细键算分，低质量粗信息没有独立的票。v 组在一次归一化读取后、O 之前逐维乘 g，相当于当前查询决定所读内容哪几维进入变换。both 两处用同一个 g。比较同参数的细语境、稠密 ReLU 和低步长。没有额外归一化注意力、输出记忆、教师、历史激活或词位标签。是稀疏编码启发，无重构目标，不称 SAE。Gated Attention 的头输出门提供邻近的技术对照，[论文](https://arxiv.org/abs/2505.06708) 不能替代粗条件和局部条件的等费用试验。

沿用 U48 三个 mf 双向世界和原模型快照，base 与数据资产同 U48。先完全恢复 Adam，再在参数组最后追加增益参数。主干遵循 U48 expert 配置，仅词嵌入和专家倍率 2、0.5，增益倍率 1.5，慢速对照 0.5。关闭增益的 expert 已评估，可作为较小模型旁证。新模型互比为同额 391296 参数、每目标 9517824 MAC，比原版多 36864 个参数、1658880 MAC。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u49_cost.csv)。本地 7×3×2 组。Neon AN-23472B3C34 模块，Astra 集成与独立单测。验证初始函数逐位一致、站点隔离和因果性。

**判据。** 预计粗语境调制读回内容优于只调查询，主要改善例外，保住旧映射并不降低未见映射。比较同位置同容量细语境、稠密版才归因于粗路或稀疏竞争。例外没有同步提升或原先会的父规则仍大量遗忘，不能称有效。若所有加速设置都不及简单控制，回到学习信号和真实证据是否存在的问题，不再扩大打分切片。


### N5e、N7s、U49 完成，U50 隔离更新　08:59 UTC 事前

**N5e。** [预算与吞吐](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n5e_contrasts/summary.csv)、[配对差](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n5e_contrasts/contrasts.csv)。pt-m22cput4 已验收，80 项五个新种子。首次调用评分时漏传阶段参数，保留[报错](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n5epost.log)。未触发重训，显式传参完成。8192 段 2097152 目标，低频首见 338456，低频重复 81685。mixed_aux 对同浅 V 的 P aux，整体、低频首见与重复 NLL 差 −0.24825、−0.02587、−1.35223，五根均更低。训练阶段 165.9 对 142.6 万有效目标/秒。与 fine_aux 的整体差只有 −0.00084，95% 配对区间 −0.00688 至 +0.00621。胜指定的全局基线，没有证明独立的粗查询效果。

**N7s。** [跨批同流核验](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/dev_scale/contrasts.csv) pt-o41c6eht 15 项。普通逐层等参骨干仅开放首层 16 词窗口，给同样的浅 V 后，整体 4.30164、首见 6.91354。原 mixed_aux 两项均输，差 +0.04044、+0.04206，三根同方向。local_full 4.29387、6.91450，更多计算但优势不稳定。原 U-Net 本身保留局部首层与跳接，仅把步长从 1 到 4，损失增加 0.04822。首层局部信息至关重要，压缩只是成本与质量交换。此后保留更强的局部逐层基线和原全局基线并报。不可跨 DEV 与 EVAL 比绝对值。

**U49** [同起点双剂量](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u49/arms.csv) 42 项。高量例外双对率的八点均值，语境调 Q 为 31.3%，调读回为 44.2%，同参稠密内容 46.8%。高量未教映射均值分别为 34.2%、38.9%、45.0%，细路调内容 46.9%。粗语境和稀疏性的必要性均未证实。调内容时高量旧正确父对仍失去 32.4%。

**U50 AI 事前。** 原专家更新可能承担了全部的换色，也可能破坏了旧映射。在完全相同的起点，仅关闭 U49 专家更新，比较 q、v、fine_v、dense_v 和只开放词嵌入。若 v 与 dense_v 维持例外、条件遗忘下降，继续优先组织内容。若只开词嵌入已得到同效，不能归在新算子上。若能保旧却不会例外，冻结不足。原判据不变，两个剂量都要守住 90% 原先会的旧父对并同时改善未教和例外学习。三个 mf 父档及 balanced82400–02，5×6 次本地续训，每次 384 更新，不读取真实位置、词频和功能标签。[配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u50.json)。


### U50 和 N8p 的跨层匹配　09:06 UTC

**U50。** [完整续训 30 项](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u50/arms.csv)。只开词嵌入，高、低量组复习后的旧题双对率为 83.2%、79.2%。粗语境给读回维度调幅，例外学习期八点均值 19.2%、19.6%，U49 对应 44.2%、46.1%。高量组期终旧题正确率由 67.3% 变成 68.2%，词嵌入仍可改写共享解释。冻结专家不足。后续保留从头训练的强逐层对照，并把“证据匹配”和“将证据变成答案”分别列出。旧题绝对准确率与原来答对现在仍答对的条件保持分母不同。

**N8p AI 事前。** N7s 显示首层局部窗口很重要。原来把 U-Net 整个包的收益归给粗指细不成立。当前优先在最强逐层 Top-2 上保留细粒度跳接，拆开末层 Q 和 K 的来源。F 是第一层 16 词局部编码，G 是第二层从全因果历史得到的逐位置状态。G 没有下采样，含远处信息不等价于已发现 Common。V 取输入层，残差仍 G，最终读一次。al_gf 用 G 提问、F 作地址，al_ff、al_fg、N7s p_local_shallow 即 gg 构成二乘二。al_mf 复用原 U-Net 的两路联合查询。没有给两个归一化后的分布投票。若“利用远程语境区分局部证据”的方向有效，gf 应对 gg 与 ff 都降低首见损失且整体不退，fg 不应复制结果。若仅 ff 改善则应优先保留细节，不能声称 G 在指导。若改变位置编码后，仅局部首层的优势消失，先修正基线。负结果停止扩大匹配组合。

[配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n8p.json) 是 N5p/N7s 的同流 2831–33，DCLM DEV，65536×256 目标，2048 步，AdamW 0.002，aux 0.01，相同数据、初始化和调参机会，每模型一个配置。以 [RoPE](https://arxiv.org/abs/2104.09864) 替代学习位置，给全局与首层局部各普通 V/浅 V，再在局部分支看 gf 和 ff。位置编码内所有训练参数匹配，跨位置移除 65536 位置参数，消耗相同初始化随机数。局部每词有效 3812624 MAC，全局 3870464，稠密算子清单同为 4852736，不含 RoPE、规范化和路由点操作，时间实测。N5p 与 N7s 复用，新增 10×3，四张 5090 Reserved 顺排。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n8p_cost.csv)与[测试](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n8p_unit.log)。Neon AN-E64885FDD5 已核对。原逐层实现与新默认路径 24 条组合逐位一致。修复末次单行与整矩阵浮点比较及旧 trace 键检查。实际证据只有 DEV，阶段筛选不据此宣布独立胜利。


### U51 真正逐层 Top-2 合成对照　09:08 UTC 事前

把上面真实语料的同一模型放进换色任务，保留相同的学习与评估预算。U47 mf 的旧父规则高低组均能学习，但多世界低频映射和旧知识保持不足。先测试更强的普通模型是否已经同样好。若局部和浅 V 已同样改善未教映射，后续必须相对这个组合看 QK。若只改善旧规则而未教与例外没有受益，不能说促进了复用。旧题学习前提、学习期八点均值、复习后保留沿用 U47，未达到前提的模型不做同起点迁移结论。

[配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u51.json)与[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u51pr_cost.csv)。三层逐层 Top-2，8 个专家，aux 0.01。全局与首层局部各给普通 V / 浅 V，局部浅 V 加一个相同参数的 gf。p 355584 参数，比原 354432 多 0.33%，a 的 7862016 或 7882176 MAC/目标，比原 7858944 高 0.04% 或 0.30%。每项实测吞吐另记。保留原 3 个世界和 H/L，预处理数据 um1217_inputs_balanced82400–02，10×6 条本地，逐条 3408 次更新。每条 218112 个预测，1024 稀有曝光固定。仅输出最后位置损失。按层核验选择次数和条件。模拟数据里无轨迹记忆、答题位置或同源标签供模型用。


### N8p 首次结果和 N8s 位置与内容的分工　09:13 UTC 事前

[N8p 原始正式记录](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n8p/results/train) pt-1lger2vw 已完成 30/30，复算配对中。三根均值。首层局部且同浅 V，学习绝对位置下，gf 的整体、首见、重复为 4.29159、6.90369、5.14296，ff 为 4.29029、6.90532、5.14882，mf 为 4.28972、6.90050、5.15085。全 RoPE 下，gf 4.44194、6.80384、6.48626，gg 4.43574、6.79953、6.46371。Q 取 G 与否影响小得多。先解决位置与内容错配的竞争解释。长尾首见是段内首次出现低频词，不是从未训练过某预测规律。

**N8s AI 事前。** [RNoPE-SWA](https://arxiv.org/abs/2501.18795) 的混合结构是必须对照的已有方法。其长上下文收益不直接外推到 256 个词元。按本研究的三层尺度比较。前两层保留 RoPE，最后一层不施加位置旋转。全局和局部各给普通 V 或输入 V，局部浅 V 比较 qk=gg/gf/ff/mf，再以首层旋转、后两层均不旋转 ll_gg 作邻近边界。仍有原模型位置线索进入深层，不能称完全消除了位置。与 N8p 全 RoPE 同初始可训练参数 6558464，局部 3812624 MAC、全局 3870464。三根×8 项，um1217_inputs_dclm、ce1216_text，DEV 数据、训练长度、配对种子、优化超参全部沿用 N8p，4 卡 5090 Reserved。[配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n8s.json)，[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n8s_cost.csv)，[69 个测试通过](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n8s_retest.log)。测试配置初次遗漏 balance 字段已补。先以 hl_gg 对 rl_gg 看撤去最后旋转是否恢复重复且不明显损害首见，另对原 p_local_shallow 同报三项。若只在第二层也去掉时好，不归给末层。如果首见回退，不认定解决。若已有混合对照与新 QK 相当，就把前者作为新的强参照，后续还需比它更好。


### 技术续接与只读容量清点　09:24 UTC

本地容器切换，U51 已有 21/60 项 metrics，进程和原 tmux 已不存在，第 22 项截至第 2048 步。沿用同一事前判据，先查文件哈希和正式配方，不重跑完成项。第 22 项不完整存档单独留在 interruptions/u51/0924，按原种子从头做该项及剩余项，避免拼接不完整的学习曲线。预期最终仍是 60 个有效项目。N8s pt-ze3v7kn4 已成功，24 项开始验收。研究者要求自行腾空间，止于只读候选清单。只核对目录和研究登记，不执行新清理。


### N8s 结果与 N8q 条件查询　09:27 UTC 事前

**认识变化。** [N8p 复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/dev_n8/contrasts.csv) 绝对位置的跨层 mf 胜首层局部的 gg，三项下降 0.01192、0.01304、0.03048。对 ff 的首见差 −0.00482，95% 区间 −0.01443 至 +0.00902。粗语境的必要性未过关。[N8s 复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/dev_n8s/contrasts.csv) pt-ze3v7kn4 已验收 24/24。只对前两层做旋转、末层深 QK 和浅 V 的 hl_gg 为 4.21010、6.83237、4.74031。胜过 N7s 首层局部和绝对位置的 gg 三项，差 −0.09154、−0.08117、−0.44103。对全旋转的 rl_gg 为 −0.22564、+0.03284、−1.72340。末层旋转去掉没有无损保住首见。将 K 换成 F 的 hl_gf 使重复损失上升 1.25043，区间 +1.13438 至 +1.40052。先前把浅 K 默认看作更可靠受到反驳。把前层显式编码位置、末层按内容读回作为强基线。此处继承已发表的混合位置思想，不算本文新结构。尚无严格的压缩 U 形获益证据。

**N8q AI 事前。** 保留 hl_gg 的完整深层 K、浅 V、路由及 16 词首层窗口。只拆最后一层每头 64 维 Q 的前后两半。u 从局部 F 取，v 从有全局上下文的 G 取。k 是同一位置深层 K，分成 a,b 两段。stack 对照为 [u,v] 点 [a,b]，仍一次归一。bind 令 Q=[u,u⊙tanh(v)]，分数为 u·(a+tanh(v)⊙b)/8。v 能改变打分维度，不可在 u 为零的维度独立投票。细证据错误、缺失、或预测并不需要精确旧词时可能无效。两个源都取 F 及交换两源，是角色和非线性的对照。保留单一路径 fg 和联合查询 mg。只给前半查询或条件查询的 AdamW 乘 1.5，余下不动，比较能否缓解首见代价。Q 来自 F 并不保证只学习长尾。两组都加速的共同收益不能归给长尾通路。不把两份归一化概率相加。

**判定。** bind 对 stack、对同源 F、对 hl_gg 需先看低频首见，再要求整体与低频重复不恶化。若胜利只来自共享乘法或统一加速，保留较简单方法。三根配对先筛选，复验另取独立随机种子。若只在缩小版窄任务胜出，不声称超过真实语言强对手。[配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n8q.json)，[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n8q_cost.csv)，相同 6558464 参数、3812624 选中 MAC、4852736 稠密矩阵 MAC 每词。三根各 16777216 目标，沿用 N8p DEV 和 um1217_inputs_dclm、ce1216_text。拆投影逐头恢复顺序并验哈希，保留拆分前后两套指纹。基准步长 0.002，aux 0.01，持续报告 1.5 倍更新的探索额外机会。4 卡 5090 Reserved，新增正式训练 24 条。Neon AN-FCA61D7F0E。


### N8q 结果和 N8e 固定复验　09:34 UTC 事前

[N8q 配对](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/dev_n8q/contrasts.csv)。pt-ig3hnw1k 24/24，三根。bind 比 stack 在整体、首见、重复分别 +0.01535、+0.00560、+0.11676，整体和重复三根均更差。只加速来自局部的半查询后比 bind 整体 −0.00432，重复 −0.03018，首见 −0.00474 但区间跨零。不能说这种解除干扰更有效，仍保留学习率线索。联合状态查询 mg 对 gg 整体 −0.00360、低频首见 −0.00349、重复 −0.01238，首见区间 −0.01050 至 +0.00299。联合查询保留同一个候选的两种线索，只有一次归一化。下一项先复验这一简单方法。不将收益归给稀疏查询或乘法。底座借鉴已有的混合位置信号，新增的跨尺度方法按相对该底座的增量评判。

**N8e AI 事前。** [15 项配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n8e.json)，同 N5e 的独立于本轮开发的 2841–45，5×15 次，EVAL 8192 段。N5e 曾读过这份数据，不称从未打开的最终测试集。um1217_inputs_dclm、ce1216_text，65536×256 训练，2048 步，AdamW 0.002，辅助损失系数 0.01。无额外超参搜索。固定首层局部、末层不旋转和相同浅 V，主对照 hl_mg 对 hl_gg。若要将增量解释为跨尺度，mg 还要同时优于 hl_fg。h_stack_fg 是分开算分一次归一的机制对照。hg/hl 与 native/shallow 对照定位窗口与 V。保留全旋转、全局、局部绝对位置；使用原 N5e 已验收 16 项作交叉校验。额外给 hl_gg 无均衡与无辅助损失策略。全宽 6558464 参数，本地首层 3812624 MAC，全局 3870464。对原 U-Net 另给 ha_gg、ha_mg 5919488 参数，3493136 MAC（原 3491984，差 0.033%）。[计数](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n8e_cost.csv)。比较整体低频首见、重复、实测吞吐。期望局部编码保留首见、深地址和浅内容恢复重复。若独立增量不复现不再强调拆 Q；若强基线反转，保留强者。相关 Common 剂量另测。

**节约存储。** 不对既有文件做变更。新工程验证在节点临时盘执行，原验收逻辑先完成，回传验证哈希、重启核对与日志。正式臂只有末步的完整检查点需要持久保存，全部训练和评估原始记录保留。预计 75 份正式末档约 5.8 GB，加原始预测等。4 张 5090 Reserved。对比每轮额外存中档，失去续接单臂中点，单臂故障可由相同输入重跑。完整测试 441 项通过，节约存储变更后[核心 84 项](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n8e_tests.log)、[布局和配对 2 项](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/compact.log) 通过。


### U51 复算与 U52 真实语料上的候选能否学会换色　09:42 UTC 事前

U51 已经完成 60 条并校验终点。[按世界预览](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u51_all_preview.log) 中 p_skip 的高量旧规则起始双对率在 82400、82401、82402 依次为 99.8%、98.6%、0.3%。单看第一根会得出错误的稳定性判断。普通全局模型 p_native 更差，三个世界都不支持同起点迁移解释。要用强的旧 U47 mf 和新位置基线，不把弱者当主对手。

**U52 AI 事前。** [配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u52.json)，[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u52pre_cost.csv)。合成数据 um1217_inputs_balanced82400–02，三世界 H/L ×7，本地逐一，输入、曝光、总步数、专家、前后段训练均与 U51 相同。351264 参数，用旋转位置去掉了 4320 个学习参数，活跃 8089536（首层局部）或 8173056（全局）MAC/预测。全旋转全局普通 V、首层局部浅 V，前两层旋转重复全局普通 V 和首层局部浅 V。只在后者深键分支改 fg、mg、stack。若真实语料有效的地址和内容分工也能稳定找到合成表格证据，应改善 6 个起点已学会旧规则的比例。起点通过后才比较低频未教、例外和保持。若只会查表，说明内容传递与用共享知识学例外之间仍有别的瓶颈。仍按 >90% 原来正确配对条件保留判定。若当前结构弱于 U47，继续以旧有效结构为机制对照，不在弱者身上解释迁移。


### N9r　保持检索不变，检验预测功能路由　09:50 UTC 事前

**AI 预测。** S30、S59、S61 表明相同读回值在不同条件下可以学到不同变换。N8q 的末层联合查询整体和重复略有提升，低频首见仍不确定。先固定 hl_mg 的每一项和 Top-2 逐层 MoE。若按“本次语境和读回证据是否吻合”分配专家对新语料有用，则 route_c64 同时优于普通 hl_mg 及同宽同稀疏度、分别编码两者的 route_csep，尤其是低频首见。若只有 g 有效，不能宣称粗层决定专家。若 dense 同样好，不能宣称稀疏性有效。若持平或损害首见，保留普通路由。改善只出现于重复则只记为复读。先看独立增量，暂不解释簇。

[配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n9r.json)。最后一层的 MoE 从读后残差向量选专家。在原始打分加上零初始化的判别项。用相同通道的乘积、差和反号经过 ReLU，在 1024 维中保留前 64 维激活后归一。c 为最近已完成的 4 词块的 G 均值，g 为 G，f 为 F。第二组控制为 g 与 c 的分开编码，另给 c 不截断。无词频、目标或元数据，无额外输出路径。仅借用 SAE 的过完备、稀疏思路，未拟合字典。特别检查读到的值和条件坐标是否适合逐通道比较，负结果只约束此做法。[Neon 实现和验收](../../../../../.research/runtime/astra-neon/AN-9A4B404F07/handoff.md) 同一 Google 会话 `0c3902e6-c207-4b5a-895f-ab09f4508532`，Astra 做对接。[共 71 项单测](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n9rpre.log) 含初始等价、梯度、无未来、组别、参数量、矩阵计算。

2×5090 Spot，6×3 个 2048 步短跑，um1217_inputs_dclm、ce1216_text。复用 N8q 的三组 DEV 和相同 AdamW、lr、激活设置，未调超参。主判据为首见和整体都改善，先报三种子和配对区间。重复、实测时间同时报告，不能靠牺牲其他项大幅换取单项。比 hl_mg 每个增加 4,096 个参数和每词元 4,096 个矩阵乘加，额外归一、Top-k 以真实耗时为准。[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n9r_cost.csv)。


### N9w　只替换相关公共材料，区分绝对精度与额外迁移　09:52 UTC 事前

N8e 已写出 75/75，原始均值提示分半查询 h_stack_fg 对 hl_gg 有小增量，全旋转 rl_gg 的低频首见仍更低。这个比较无法辨识有无借用公共信息。N4 旧结论是 mixed_aux 的绝对损失更好，但相关 Common 带来的改善比 fine_aux 更小。与继续增加 Q 分支相比，在原 N4 轮转里做固定剂量对照可直接判定迁移。[配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n9w.json) 固定在 N9r 结果前。

**AI 预测。** 在三组主题中，每组的一项低频主题始终给 256 个训练片段。把其他组的 5,120 段换成同组相邻主题的 4,096 加 1,024 段，保持总量、目标题和对应低频内容不变。每个主题轮转 3 种低频条件，两种有相邻材料，一种无。分别算每个主题留出段的「有减无」再对九主题等权平均，越负表示迁移越大。主检验是 h_stack_fg 比 hl_gg 的这一差值在低频首见上更负，且低频主题绝对损失更低。前者不成立就只认绝对收益。还需优于 hl_fg 才能归因联合条件。hl_mg 为不分半的联合查询。rl_gg 保护低频首见竞争，hg_shallow 分离首层局部与全局的影响。N4 同流旧 U-Net 作为跨批竞争者，须先重核验配对。固定九主题，三种子配对重抽，再在每个主题内重抽独立文段，不外推所有语义簇。其余主题、常用词和低频重复同步报。不能用本实验声称旧知识保持。

4 张 5090 Reserved，待 N8e 退出后。um1217_inputs_wiki、ce1216_corpus_wikimix，2911–13，DEV，9 个配置 × 3 根 × 6 模型共 162 次，每次 76,544 × 256 = 19,595,264 目标，2,392 步，batch 32。[相同 6,558,464 参数](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n9w_cost.csv)，除全局首层 3,870,464 外均为 3,812,624 有效 MAC/目标。每层 Top-2/4 与辅助均衡 0.01，AdamW 0.002。工程试跑权重仅节点本地，正式仅保留终点、日志和完整评测，估计 12.8 GB 权重。若低频首见因旋转呈取舍，接下来优先测试一次归一化中的相对位置和内容分工，保持 V 和路由不变。


### N8e、N9r、U52 复核与 N10p 位置和更新分工　10:00 UTC 事前

**原来以为。** 既然深查询和浅内容明显优于原压缩模型，内部细分 Q 的增量可能极小。N8e 的 [31 个复用与新增对照](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/eval_n8/summary.csv) 和[配对](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/eval_n8/contrasts.csv)改变了后一条判断。pt-8zdbi2o7 已终验，5 根 75/75，加 N5e 80 次。h_stack_fg 对同预算 hl_gg 整体、低频首见、低频重复差为 −0.00610 [−.00765,−.00459]、−.00672 [−.00997,−.00334]、−.02333 [−.03454,−.01018]，每项 5/5 更低。hl_mg 对 hl_gg 整体与低频首见下降、重复不确定。h_stack_fg 对 hl_mg 只有整体区间稳定在零下。首层局部和浅 V 仍是更大来源。对全旋转 rl_gg，h_stack_fg 低频首见仍差 +.03187 [+.02604,+.03815]，整体和低频重复则低 .22599、1.72508。hl_gg 保留辅助均衡优于无辅助损失的整体和首见。该组多项区间未校正多重比较，区间以 5 根和独立 EVAL 8192 段配对重抽。没有拿不同模型的最优单项拼成一条基线。

**改掉的解释。** [N9r](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/dev_n9/contrasts.csv) pt-ljy4adkd，18/18。route_c64 比 hl_mg 整体 +.00582、首见 +.00282、重复 +.01215，三根全差。分别输入的等宽 csep 和密集 cfull 均没有得出比较特征或稀疏化有效的证据。整体吞吐约 113 万，原模型约 129 万目标/秒。未训练 SAE，不把失败扩大到所有稀疏表征。后续保留普通路由，仅对有效骨干做 SAE 读出。[U52](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u52/arms.csv) 42/42 已验收。H/L 两个子群平均起始父规则双对率 h_stack_fg 为 82.7/22.3，hl_mg 76.0/51.2，U47 mf 98.2/97.1。新结构不具备稳定等起点，无法据此说它会借用 Common 学例外。合成任务回到有效 U-Net。历史保护与 KV 位移仍另列，不作为这条因果链的证据。

**N10p AI 预测。** 一个末层查询只做一次归一化。F 关心当前局部语境，可利用相对距离。G 在第二层读过整个前缀，应保留按内容定位。若成立，限定 F 那半 QK 旋转比限定 G 旋转降低首见损失，重复仍接近无位置末层。主要竞争者是普通头分工、整头和通道间隔分配，以及全旋转和不旋转两端。前三种半通道模式共享同组角频率，整头组有完整频谱，故头与通道比较有频谱混杂。ph_heads_gg 校验同位置模式普通查询。若只整头有效，不能归因某半查询。另改最后一层局部和全局半查询学习率为 1.5 倍，对原速 h_stack_fg 的增量同时对照两者，若都有效，仅归因一般 Q 学习率。qs_coarse 让最近已完成的四词 G 均值替换逐词深条件，若失败则区分感受野层次和实际压缩。所有打分仍由同一个候选的 Q·K 得到。未给两条 softmax 分布相加，未预设 F 就是长尾。参考 [部分位置编码](https://arxiv.org/abs/2603.11611) 与 [位置和语义寻址的取舍](https://arxiv.org/abs/2609.38530)，文献未直接验证此处的跨尺度 Q 或学习率。

[配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n10p.json)，同 N8q 的 DEV 三根基线，9×3 次，2 张 5090 Spot，um1217_inputs_dclm、ce1216_text，2048 步每步 8192 目标。[相同总参数与有效计算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n10p_cost.csv)，6558464、3812624。正式只存末档。先看整体与低频首见，重复不以大幅恶化换首见，时间同时报。若没有共同改善，改测局部信号是否先在粗层破坏可寻址证据。Neon [AN-536372B12F](../../../../../.research/runtime/astra-neon/AN-536372B12F/handoff.md) 复用 Google 会话。首轮 18 个 GPU 断言错把 cuda:0 和未指定序号的 cuda 比较，[失败](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/phase_0.log)保留。修改设备校验后全部通过。Astra 核查并接入，[108 项测试](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/pre_n10p.log)。


### U53　把联合查询装回真实下采样的 U-Net　10:03 UTC 事前

**AI 预测。** 在真实文本 N8e 上，同预算给位置级 F 与 G 各半个 Q 能改善检索。U52 表明直接搬整套逐层结构到换色任务会使父规则起点很低。回到已过门槛的 U47 mf，保留细粒度 K、浅 V、读后专家、单头一次归一和既有后段更新。末层 Q 分两等份，mm 的两半都看原融合 M，fc 第一半看局部 F 第二半看真正下采样再因果上采样的 C，fm 第二半看 M。比较 fc 是否能在保有起点时增加 H 减 L 的未教继承并减少复习后损失。若只 fm 有效，说明细粒度信息需保留在条件支路，不能认定压缩状态本身足够。若低于 90% 起点，撤回这项跨任务解释。对已经会旧题的配对，另核查复习后仍对的比例。先看原速，只有满足起点的组才考虑对半查询增速。mm 跟旧 mf 比较以捕捉重排与数值误差，不默认 BF16 逐位一致。

本机 [3×2×3 配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u53.json)。um1217_inputs_balanced82400–02。H/L 对调哪个父函数有 10240 或 2048 个样本，四个新函数的 1024 次曝光和原读表任务不变。预测 218112 步内目标，3408 次更新。[同 354432 参数，7858944 有效 MAC/预测](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u53pre_cost.csv)。复用 Neon 已验收的联合 Q 投影，Astra 对接已存在的 U-Net 模块。[13 项 CPU 接口、同起点、预算与因果核对](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/pre_u53.log)。本地工程短跑在私有临时空间验收，保留摘要和重启哈希。正式分叉点及终点保留在研究盘。


### U53 的起点、复习与 U54 的学习率对照　10:09 UTC 事前

[U53](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u53/arms.csv) 18 条验收。两半 Q 均来自融合状态的 mm 高低量父规则起点 99.8、97.5%。fc 高低为 99.9、53.5%，有一根低量为零，拒绝“压缩后的条件本身足够”。fm 两侧均约 99.9%，六次 × 两剂量各自的最低起点为 99.3%。高低量未教八点均值，mm 为 16.4/36.0，fc 为 46.6/6.9，fm 为 37.9/25.3。复习后 fm 在旧题原对 12274 和 12278 对中丢失 3071 和 2768 对，保留约 75.0%、77.5%。高量组联合结束例外 99.2%，复习后 85.2%。原来 U47 的 mf 未教均值为 38.5/29.5。相同初值不保证分开矩阵乘法和旧整矩阵有相同训练轨迹。mm 与旧 mf 的原始初值重排一致，切点权重不同，不能把相对 mm 的胜利说成已稳定超过旧方法。

**U54 AI 事前。** 复用 U53 fm 的 6 个第 3024 步切点，从三根两方向状态原样复原模型、Adam、学习率、RNG 和曝光游标。只在新规则和复习阶段更新 384 步，四臂。原速必须逐更新复现。第一半 F、第二半 M，缩放倍率为 (.10,.10)、(.15,.10)、(.10,.15) 和 (.125,.125)。后面三者按参数平均倍率相同，不保证实际更新范数相同。若 F 加速增加未教或例外八点双对率，又不降低父任务保持，并优于另外两种加速位置，支持优先给细支路提速。若速度都不帮忙，保留原速，将瓶颈转向新规则与旧规则是否竞争同一预测变换。其余与 U53 相同。[配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/u54.json)和[预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/u54pre_cost.csv)，本机 um1217_inputs_balanced82400–02、um1217_models_u53_02_82400–02。


### N10p 结果与 N11u　压缩部分头能否保住逐词证据　10:10 UTC 事前

[开发集配对](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/dev_n10/contrasts.csv) 与[成本和吞吐](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/dev_n10/summary.csv)。pt-ubzlhvyb，27/27。按通道在每个头放一半位置没有解除重复词损失。交错、局部半和语境半分别 6.40277、6.39074、6.11286，按头分 4.65973。ph_heads 比末层无旋转的 h_stack_fg 在整体、低频首见、重复分别 −.01218、−.01467、−.05008，三根全低。对同一位置分工但共享查询的 ph_heads_gg 分别 −.00523、−.00477、−.04610，首见区间跨零。全旋转 ph_all 低频首见仍好 .02260。qs_fast 对 h_stack_fg 三个区间均跨零，对 qs_deep 首见反而差 .00352。禁止从这次实验得出细粒度提速更好。qs_coarse 把完整深条件换成四词均值使整体 +.01927，重复 +.16433。拒绝整条查询支路强行接受粗压缩。

**N11u AI 事前。** [配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n11u.json)。U-Net 的前部在 16 词内编码，保留输入与逐词状态。第二层先对所有词投影 QKV。末尾一个头对每四个连续位置分别均值，旋转位置使用原块尾，再在较短序列上做完整因果注意力。仅回填最近已结束的块，首块完成前为零。其余三个头按完整前缀逐词读取。残差和专家仍处理每词。末层沿用 ph_heads，查询半取浅层半取中层，深 K、浅 V，两个头完整保留相对位置、两个头不旋转。依旧做一次证据竞争。该结构把下采样上采样限制于部分头，保留短路。不同于 [Hourglass](https://arxiv.org/abs/2110.13711) 在整个中段缩短序列，此处只减少部分注意力的长度。

主比较 scale_1mean 对已验收 ph_heads。如果分层确有收益，在低频首见和整体应优于保留全部细节的模型，同时避免重复大幅恶化。若只有末项更好，不能归因均值聚合。增加到 2 和 4 头是为了判定压缩会不会挤掉证据。同一 1 头压缩给普通共享 Q，区分压缩与查询来源。无改善则保留有效的分辨率安排，单独报告强制池化的限制。DEV 2831–33，um1217_inputs_dclm、ce1216_text，5×3 次 2048 步，2 张 5090 Spot。[成本](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n11u_cost.csv)，所有模型 6558464 参数，单头 3797216 有效 MAC，约比不压缩少 0.40%。压缩四头约少 1.62%。额外池化与访存计时另报。Neon [AN-810D0FB51A](../../../../../.research/runtime/astra-neon/AN-810D0FB51A/handoff.md) 复用 Google 会话，Astra 对接。[299 项](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/pre_n11u.log)通过。


### U54 复核与 N10e　相同位置配置下还有没有跨层查询增量　10:12 UTC 事前

[U54](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/u54/arms.csv) 24 条验收，六条新规则段原速续训与 U53 逐更新复现。高量组，原速未教与例外学习均值分别为 37.9%、50.6%，fine_fast 为 37.7%、51.1%，mix_fast 为 38.0%、50.7%，even_fast 为 38.1%、50.8%。复习后例外正确率依次为 85.2、68.2、83.2、80.2%。原来答对 12274 对里分别失去 3071、2927、3021、2899 对，提速没有解决保持。低量组未教均值 25.3、24.6、25.5、24.9%。原假设没有获得有意义的支持。不能把整体准确率略变说成稳定加速。

**N10e AI 事前。** N10p 中把整头分工和各头混在一起的做法比较，只有整头分工有兼顾两类预测的信号；这可能只是保住了能按内容检索的头。为隔离这个贡献，用相同划分分别给末层普通深查询 ph_heads_gg、局部查询 ph_heads_fg、局部和深层分半查询 ph_heads。主比较是最后一项对前两者。若三项损失都对二者更低且首见区间排零，支持联合条件额外有用。若只改善重复则保留更窄的检索结论。ph_all、N8e 的 h_stack_fg 和同位置下的 ph_global_gg、ph_global_native 用于区分全旋转、全不旋转、全局首层、浅 V。对新位置分工不再调参。另给 ph_a_gg、ph_a 对齐原 U-Net 的计算。与 N8e 同一 8192 条 EVAL 及 5 根，事先比较 DEV 后的跨种子复核，EVAL 在前轮已使用过。所有跨批结论必须重核配置、初始化、训练流和各目标计数。

[配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n10e.json) · [预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n10e_cost.csv)。4×5090 Reserved 在 N9w 正常退出后运行。40 次独立训练，数据资产 um1217_inputs_dclm、ce1216_text，2841–45，每次 16777216 预测目标，AdamW 0.002。主对照 6558464 参数，3812624 有效 MAC，全局首层 3870464；等计算 5919488 参数，3493136 有效 MAC。记录实测吞吐。


### N9w 与 N11u 续跑　10:22 UTC

N9w 训练作业 pt-0gmgm8ny 验收 162/162，与 N4 已验收的 540 项逐训练流、目标位置和评估组配对。[逐主题与种子配对](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/wiki_n9/paired.csv) · [均值](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/wiki_n9/scores.csv)。每次 19,595,264 目标。九个低曝光主题各 256 条训练样本，把 5120 条无关替换成相关文本。DEV 每主题 256 篇，共 589824 个目标，低频首见 98835，重复 31260，按主题等权。h_stack_fg 比同位置的 hl_gg，低曝光主题整体、首见、重复分别低 .00222、.00546、.01265。首见三种子、九主题方向一致。但加相关资料后，首见改善量之差 −.00158，区间 [−.00820,+.00587]，只有 4/9 主题更好。普通 fine_aux 由于起点更差，首见改善 .02321，甚至高于 .01545。AI 判断，较低的绝对损失不够支持提高公共知识利用效率。主题相关也未必有相同预测功能。

N11u 原作业 pt-m7vt09br 的平台终态 FAILED，结束于训练中，日志未给出足以归因的异常。[原状态](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n11u/acp_receipts/states/)和[恢复证明](/data/250010109/MoE_Router/experiments/1217_unet_moe/models/n11u_verified/proof.json)。精确校验原发布代码、数据和每个已完成格的配置、更新、事件、最终模型与指标。4 格完整，只读链接并严格注册 um1217_models_n11u_verified。未保存完整结果的两格从原起点重训。补 11 格，原预测、样本、配方、步骤和设备配置不变，仍为两卡 5090 Spot。验收时必须有 4 个 kept 和 15 条终点。[恢复配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n11ur.json)。


### N10e 核对与 N12w　更多相关资料对首见词有额外帮助吗　10:23 UTC 事前

N10e pt-f3wkvlnh 成功 40/40，合并 N5e 与 N8e 共 39 个模型、195 个终点。[同起点与同训练流核对](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/eval_n10/manifest.json) · [逐模型](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/eval_n10/summary.csv) · [配对区间](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/eval_n10/contrasts.csv)。EVAL 8192×256 个目标中，低频首见 338456、重复 81685。ph_heads 的三项 NLL 是 4.19906 / 6.82229 / 4.69550。相对只用浅层查询，差 −.00639 / −.00669 / −.04237，均五根同向。对只用深层查询，差 −.00291 / −.00466 / −.01493，首见 [−.00978,+.00023]，整体也跨零，重复上限 −.00031。对全部旋转的 rl_gg，首见仍差 .02675，五根同向。比 h_stack_fg 整体低 .00533，首见及重复区间跨零。与 mixed_aux 对齐有效 MAC 的 ph_a 三项低 .12510 / .11512 / .57780，但对同宽 ph_a_gg 首见上限 +.00008。AI 裁定前的判断，事前要求的联合查询优势未过关。强基线的首见优势与重复代价同时存在。位置选择是重要因素，路由贡献尚未确认。

**N12w AI 事前。** N9w 已显示总体改善与利用额外公共信息可以分开。不新增结构，用 [七个已跑配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n12w.json) 和新的三个种子 2921–23。旧 Wiki 九组分配，固定每个低频主题相同 256 篇、位置与次序，其他主题 5120 条同量替换，独立 EVAL 九主题各 256 篇。主指标先算每模型每主题有相关资料减无相关资料的首见 NLL，再比较 ph_heads 减 ph_heads_gg。预期负且配对 95% 区间不含零、低曝光主题首见绝对损失也更低，才支持双来源查询促进这一代理任务的迁移。若仅绝对损失降低，保留查询收益，停止宣称更会利用 Common。若只赢浅层查询 ph_heads_fg，说明深语境重要。ph_all、rl_gg 比较保留全部相对位置后首见与重复的取舍。ph_global_gg、rg_shallow 是相同浅 V 的全局逐层基线。所有对照均三层逐词 Top-2/4，辅助均衡 0.01。每次 19595264 个目标，2392 更新，189 个终点，总计 3703504896 个训练目标。单机四张 5090 Reserved，um1217_inputs_wiki、ce1216_corpus_wikimix。[成本](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n12w_cost.csv)与[固定位置及划分检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/pre_n12w.log)。新种子与评估篇章独立于 N9w，九主题和训练文本沿用，不能推广成所有知识关系。


### N11u 复核与 N11a　两种特征假设能否指导专家选择　10:34 UTC 事前

N11ur pt-htjm1o7n 成功并验收 15/15。4 格直接引用，11 格新训练。[证书](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n11ur/execution_certificate.json) · [同流配对](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/dev_n11/contrasts.csv)。最初配对程序缺少重试文件名的预算表，重算后与原预算逐字节相等。与 ph_heads 比，单头压缩平均的整体差 +.00348，区间跨零。低频首见 +.00344、重复 +.03205，三种子都差。块尾替换均值也没赢。四头全压缩重复 +.99233。单头压缩时改成联合查询比深查询好 .00860 首见、.05381 重复。AI 判断，在同一压缩条件下保留跨层检索有用，未见必须压缩的证据。保留全分辨率多尺度短路，不再扩张压缩格。

**N11a 事前。** [假设与判据](nested_probe.md) · [配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n11a.json) · [捕获与逐位置强制对照](../../../../../Projects/small-model-moe/code/1217_unet_moe/probe_capture.py)。1216 主讨论尚老师 09:44 要用特征是否成簇、公共和长尾特征是否嵌套来决定怎样加专家和设计门控。借 N10e 的 ph_heads、普通深查询 ph_heads_gg，各 2841、2842，冻结语言模型。先检验新文章里同功能特征能否相互借用专家收益，后检验短窗细节与全局公共特征的共同出现、条件组合有无独立增量。若同词打乱或同频错配追平，不支持对应说法。即便成立，还需优于原生选择才支持直接替换 Router。按用户最新要求，额外公共材料的因果增益与架构效果分开裁定。

取最后一层 norm1 后的第一层输出 F、第二层输出 G 和 norm2 后的路由输入 X。前两者对联合 Q 是真实输入。深查询对照只用 G，F 为同位点读数。分别取 DCLM train 前 2048 篇，共 524288 位置，按隐向量重构训练 256→1024 取 16 的 SAE，Adam 峰值 .001，批 1024，四轮 2048 步，种子 61、62。训练段是训练库的独立选样，未要求逐篇等于该 LM 见过的子集。共 24 个字典。DEV 前 1024 篇拟合六对专家的相对损失，EVAL 前 1024 篇评分。先按当前词校正，同样的输入换末层四取二配对，保留对应原 router logits 的二元 softmax。下一个词只在标定和计算损失时用。金标选最优仅作事后界。额外查随机字典、X 线性、X SAE、重构路由的上限。对结构有选择的 EVAL 仅作机制留出。用共同的篇章抽样、模型与字典种子分层，分别标示单元差异。两张 5090 Spot，um1217_remote_n10e_results、um1217_inputs_dclm、ce1216_text。先核对六种干预的原生选择与原前向、原 EVAL，平均绝对误差 <.001，重启误差 <1e-5，最高层损失单列。Neon [干预](../../../../../.research/runtime/astra-neon/AN-E51A790EB2/handoff.md)、[标定](../../../../../.research/runtime/astra-neon/AN-443C5EEC53/handoff.md)与[共现](../../../../../.research/runtime/astra-neon/AN-B5C1CEDCFC/handoff.md)。[四权重 CPU 回放](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/pre_n11a.log)，仅作工程检查。


### N11a 验收与 A13　全长双来源查询能否在 A0 规模成立　10:47 UTC 事前

N11a pt-56dsmhu4，2 张 5090，成功验收 24 个 SAE，全部 8 组专家选择对照。逐项核对原路由的六选一读数，四个 LM 的 262144 个真实位置与已保存 CE 最大差均为零。没有训练 LM。[两项假设与事前判据](nested_probe.md) · [配对证据](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n11a/paired.csv) · [独立复算与覆盖率](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n11a_nested/coverage.csv) · [执行回执](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n11a/execution_certificate.json)。对 LM 种子重新抽样，再在每 LM 内抽字典，交叉抽同批文章。区间较固定四组只重采文章更宽。

ph_heads 同簇借用对同频错配总体 −.003301 [−.005262,−.001499]，对只用当前词 −.003895，对原生 +.010939。低频首见对错配 −.004274，42,023 个位置。ph_heads_gg 该首见对照 −.005072，总体 −.002445 的跨种子区间覆盖零。全局高频与局部低频特征可同现，却未见加入特定组合有稳定收益。联合 Q 上多加一项相对两项主效应 +.000234 [−.000032,+.000485]，四组全高，跟错配差 −.000006。X 的 SAE 比同宽随机低 .000776，但比按 X 线性拟合高 .004255。AI 判断，部分特征的专家选择规律可共享。分组基于 DEV 专家效用，因此不能说特征天然分成六簇。没有依据把共现直接固化成专家树。[Nestor §2](https://arxiv.org/pdf/2610.31818#page=4) 先选注意力列和该列可见的历史，再选列内专家，已研究嵌套的稀疏计算。[反事实路由](https://arxiv.org/abs/2605.07260) 也有先例。我们要检验同词语境下共享的专家收益是否能预测未见数据中应做的变换，及能否改善原生门控。单凭结构分工和换专家本身不构成新意。

**A13 事前，AI。** 采用 [1031 原版 A0](/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline/runs/formal/resolved_config.json) 的 500M/1B 精确掩码，不能错用每步 262144 至 3815 步的 1109 R03。每次四张 RTX 5090 Reserved，先 [A13p](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/a13p.json)，再 [A13b](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/a13b.json)。仅在前作业终态后提交下一条。A13p 先对齐历史，再以同硬件 A13b 为直接对照。对 10 亿有效目标，若双来源版在整体和低频首见的差都小于零，配对区间上限小于零且重复不退化，支持这组结构改变在这个尺度获益。若只赢整体、重复，收窄到重复检索。若整体相等或变差，检查学习曲线及末层 X、浅 V、Q/K 位置分工是否需要调整。仅有一个共同初始化，不推断标度律或跨种子稳定性。500M 为中期，低频首见和重复分别 167779 与 68972，全部 2097152 个位置。首见以 2048 词元段为界。原 1119 分桶按训练库 unigram 位次，≤500、501–10000、>10000。两个预算均按相同 EVAL 序列配对抽样，另报告训练时长与吞吐。

**复用与改动。** 初态、Qwen 分词、DCLM 30B 训练视图、四路采样器、原生 8 选 2 专家、SwiGLU、共享词表头、无辅助损失的偏置均衡、RoPE、GQA、QK 的 RMSNorm 和 AdamW 直接用原 A0。标准对照保持 8 层全局。候选保持所有位置，第一层只看最近 16，第二至第七层全局。最后一层将每头原 Q 的 64 个旋转对按前后各半分配，前 32 对由第一层状态提供，后 32 对由第七层状态提供。深层 K、输入嵌入 V，末层前 8 个 Q 头及对应 4 个 KV 头保留位置旋转，其余不旋转。同一键只算一次竞争。全部层数、专家与初态相同。计算口径为理论投影和可见位置矩阵 MAC，激活参数约 2.815 亿，总量 507988992，每词 310916880 对 315047936 MAC，实际掩码可能采用整矩阵。前七层同样激活重算以适配 32 GiB，不把理论减少换算成吞吐收益。单卡 16×2048，累积 2 次，四卡 128 序列。第 1908 和 3816 步各 91392 个有效目标。学习率从零线性升至 .0003，再保持，权重衰减 .1，梯度裁剪 1，BF16 计算，FP32 参数。仅 NLL，加载均衡不参与损失。每 500 步记录恢复点，保留一个滚动新点。两个固定里程碑各保留完整模型、优化器与采样状态。工程校验用节点临时盘做步骤 2 到 3 的恢复回放，保留持久化回执。完整运行按新目录从零开始。

[输入及历史](/data/250010109/MoE_Router/experiments/1217_unet_moe/inputs/a0/manifest.json) · [7 个原始资产](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/a0_inputs.json)及 um1217_inputs_a0 · [关键步真实采样复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/a0_dry_inputs.log) · [模型严格回载](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/preload_a13.log) · [52 项测试](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/test_a13.log) · [Neon GQA 交接](../../../../../.research/runtime/astra-neon/AN-FDC4AD6B74/handoff.md)。A0 与小模型的宽度、分词、序列长、训练目标数、GQA 与均衡机制不同。跨尺度比较各自配对的增量，不能用绝对损失横比。


### N11b　专家第二名和第三名难分时，功能簇能否纠正原生选择　10:55 UTC 事前

N11a 全量换对不如原生 Top-2。更有区分力的比较是保留第一，只决定是否交换第二与第三。通过校准段估计新对相对原对的损失变化。若功能共享足够稳定，真簇应同时赢原生、相同边界函数下的分差和错配簇。若只改分差同样有效，收益归于标定。若不能改善就不改变原路由。此项与 [独立合成训练线](synthetic_structure.md) 以及 A13 分开判定。用户指定合成线分开操纵特征共享和条件关系，复用 Learned Router、U35n、U43b、U53 比较四类组织。

[冻结配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n11b.json) · [实现](../../../../../Projects/small-model-moe/code/1217_unet_moe/boundary_replay.py)。分析只占两张 5090 Spot。um1217_inputs_dclm、ce1216_text、um1217_remote_n10e_results、um1217_remote_n11a_results。使用 N11a 相同 4 个 LM、8 份字典组。DEV [0,1024) 拟合的簇和统计量沿用，DEV [1024,2048) 再标定、EVAL [1024,3072) 只评分，共 524288 个目标。它们此前参与了 LM 评估，未用于专家干预测量。标定段原生分数第二、三名差的底部 20% 为行动区。完全打平不动。输入含三相邻分差和两个候选对编号，不加任何特征是第一基线。第二基线加当前词效应。其余各添一个无未来信号，取 F、G、主效应、指定父子、真簇、错配簇或 X 线性所预测的 B 减 A。统一标准化岭回归，非截距惩罚 32，仅在预测损失下降时交换。主单位为全部 EVAL 位置，另报行动占比和低频首见。不得把看答案选最优的界限算为收益。[Neon](../../../../../.research/runtime/astra-neon/AN-CD1014BADB/handoff.md) 原测试中 FP32 相减后再转双精度，与规定的先转后减不符，4 项失败，修正测试后 7 项通过。单元试算首轮误将 CPU 的合成输入给 GPU 字典，改同设备后通过。[验收](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/test_n11b_device.log)。


### N12w 对照验收　10:59 UTC

[作业 pt-hwfv7026](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n12w) 已成功退出，189/189 已验。9 个主题，3 组训练种子，独立 EVAL 589824 个目标，97830 个低频首见，32808 个低频重复。[分母及配对规则](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/wiki_n12/manifest.json) · [逐项数值](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/wiki_n12/scores.csv) · [差和区间](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/wiki_n12/paired.csv)。

**AI 解读。** 旧判断是只要让同一查询同时利用粗细两种表示，相关资料可能对低曝光主题格外有用。对只用深 Q 的同构模型，混合 Q 在低曝光主题的整体、低频首见、低频重复 NLL 差为 −.00462 / −.00046 / −.03019，首见区间 [−.00344,+.00292]。有相关资料减没有时，首见为 −.02169 对 −.01940，主比较 −.00230 [−.01016,+.00614]。比只给浅 Q 的绝对损失三个指标都低，但首见迁移差 +.00122 [−.00378,+.00604]。相比 rl_gg 绝对重复降低 1.37177，首见迁移反而少了 .00725 [.00250,.01172]。联合查询的绝对重复改善复现，额外迁移未达约定标准。主题相关不等同于功能共享。停止把自然主题代理当作 Nested 的直接检验，转向合成独立开关与真实专家干预。训练与评估位置在同批配置间对齐，区间不覆盖其他主题库。A13p pt-d6c35ukx 在 N12w 释放后占用四卡 Reserved，N11b pt-fzjypmv8 另用两卡 Spot，提交不计作训练进展。


**N11b 恢复　11:00 UTC。** [pt-fzjypmv8](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n11b/results/FAILED) 在读取配置时入口把列表当成了标签字符串，0/4 个模型开始测量，无参数更新。改为直接传入首个参数，保留原始现场。[父子两条入口均能读取配置](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n11br_cli.log)，[重试 n11br](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n11br.json) 仅加入 retry_of，原预测、数据与两张 Spot 不变。


### F1　让方案选择与证据计算各司其职　11:09 UTC 事前

[问题 12.14](../../problem_anchors/12_attention_update_allocation/subanchors/12_14_unet_moe_anchor.md) · [合成设计与独立重放](synthetic_structure.md) · [实现](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/) · [Neon 同一会话](../../../../../.research/runtime/astra-neon/AN-D518AADB87/handoff.md)。

**AI 提案。** S59/S61 曾学到方案选择，U35n 提示必须让不同分支执行预测变换，U43b 暴露历史损失，U53 提供冻结读表结果。若名字和读出的证据直接混合，专家可以用名字记住每个已教组合。F1 让名字只决定要用的函数。名字对两组各四个函数打分，各选第一。证据决定两边权重，再加所选函数各自的名称分数后做一次两项归一化。专家在同一读数上计算，输出残差只与读数相加。推理没有表号、已知父表、颜色分区、规则编号、投票答案或指定的新旧标记。两组不预设哪一组是公共功能。

**如何反驳。** 若专家只看证据有利于迁移，name 对 joint 在 C+ 的留出修改与 N+ 的留出基础都应提高，并能竞争平坦辅助均衡基线。joint 在专家内也读名字，其余相同。另看 st 对 st_joint，训练时使用两个组内的软选择作为名称评分的额外直通梯度，前向仍取两个专家。若仅加代理梯度才行，必须列出查看八个输出所需的训练计算。若只提高已教题，或旧题前测不足 95%，不能据此主张迁移和保持。若所有方法在负控接近随机，先按不可辨识处理。门控身份是否共享是诊断，不作通过条件。

[独立开关的数据](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/inputs/ss_d1/manifest.json) 与 [同一训练器](../../../../../Projects/small-model-moe/code/1217_unet_moe/synthetic_structure/ss_train.py)。本地一张 H100 3g.40GB MIG，接力使用。um1217_inputs_ss_reader、um1217_inputs_ss_d1。开发 34001、34002 两个世界，各四个开关组合，复用 ss_p1 中的普通强基线。检验模型输入、初值与预算。四个新分支每次 448 步、每步 128 个答案，AdamW .003、8 步预热、.01 辅助损失，沿用 SS1 完整协议。冻结 U53 共 354432 个参数，训练对应头。只决定是否值得进入新世界。


### N11b 再测验收　11:11 UTC

[pt-vbxdm94f 证书](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n11br/execution_certificate.json) · [每组行动与收益](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n11br/by_seed.csv) · [配对差](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n11br/paired.csv)。4 个 LM 均成功，N11a 的每份字典固定使用，校准和评估分开。每种骨干的 EVAL 含 524288 位置，其中 85441 低频首见，20799 低频重复。ph_heads 的 2 个 LM 种子和每个 2 个 SAE 种子共 2097152 个模型位置，允许更换 419876 次，真簇改选了 133029 次，65176 次损失降低，67838 次升高，15 次持平。仅有 524288 个不同的评估位置。两端按相同位置、模型初始化配对，每一 LM 下两次 SAE 取平均。

**AI 解读。** 原以为保留最强专家，只改原生最难区分的选择能让功能簇的作用显现。真簇相对原生整体 −.000021 [−.000067,+.000014]，对分差 +.000004 [−.000016,+.000030]，对同频错簇 −.000002 [−.000022,+.000016]。首见对原生 −.000015，重复 +.000075。只用深 Q 的相对原生整体 +.000002。区间不能排除零。放弃在冻结模型上按这些簇纠正既有 Top-2 的策略。共现与可借用的预测系数仍是有用线索，不作为改门控的充分依据。切回独立操纵功能及上下位关系的训练问题。
    
**A13 工程。** pt-d6c35ukx 实际四卡 RTX 5090。四个进程重放第 3 步时专家计数完全相同，每个进程抽样 2128 个参数值，最大差 0，CE 12.133354544639587，恢复前后相同。[工程回执](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/a13p/results/engineering_checked.json) · [配对统计的实现](../../../../../Projects/small-model-moe/code/1217_unet_moe/a0_scores.py) · [历史检查点及 Adam](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/a0_reader_test.log) · [同位置复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/a0_pair_full.log) · [Neon](../../../../../.research/runtime/astra-neon/AN-DA0835A480/handoff.md)。


### F1 初测与 F2　保留多少方案信息　11:13 UTC 事前

[基准](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/ss_p1) 的 48 次和 [F1](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/ss_tf1) 的 32 次已验。两个开发根，C+N+ 的全量条件残差 / 平坦无均衡 / 平坦有均衡 / name / joint / st / st_joint 未见准确率 36.89 / 26.83 / 25.49 / 32.98 / 28.56 / 65.72 / 35.69%。st 未见基础 86.08%，修改 45.36%，已教学习曲线均值 60.19%，复习后已教 70.61%，对应 st_joint 58.69 / 12.70 / 68.80 / 97.68%。没有额外梯度时隔离名字的收益不可靠。只教路由选公共变换时，留出的新组合可能更好，却丢失处理各自例外及复习后的稳定性。

**AI 预测。** 只把输入专家的归一化名字 z 系数改成 β，(x+βz)/√(1+β²)，原输入、原门控、原残差不变。对 β=.25 和 .50，分别有无梯度代理，追加中等强度 .25 的逐维相乘版本，检验保留变化但避免直接加名字的可能。其余完全沿用 F1 的同两根、四格及原训练器。预计 .25 能让 st 的留出题维持高于 50%，学习均值超过同曝光普通平坦无均衡，且复习后的已教题超过 90%。若未取得共同改进，不再扫系数。它是选择用的开发试验，不能拿最佳根冒充独立测试。


### F2 初测与 F3 复验　11:16 UTC 事前

[ss_tf2](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/ss_tf2/manifest.json) 的 48 次已验。原定 β=.25 直通梯度的未见准确率 63.50%，已教学得更慢，学习曲线均值 59.24%，复习后 76.79%，共同门槛未过。停止继续扫强度。有两个值得保留的端点。st 只给专家证据，并额外计算组内其他候选的直通梯度。h50 给一半归一化名称，无额外候选梯度，C+N+ 未见 44.14%，已教曲线 67.12%，旧题复习后新题已教 92.75%。它在开发集的未见绝对分数落后前者，保留理由是普通硬选择的训练计算和记忆表现。均从同两根选择，复验前冻结。

**F3 AI 预测。** [新数据 ss_v1](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/inputs/ss_v1/manifest.json) 世界 34101 至 34108，共用 [SS1 训练器](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/ss_p1/src/ss_train.py) 和 ss_r1 的六种对照，新加 st / h50。um1217_inputs_ss_reader、um1217_ss_p1、um1217_inputs_ss_v1。单张本地 H100 3g.40GB。每根四格，8×4×2=64 个新增终点。同初态，同训练流，参数、激活宽度、用掩码算全部专家的线性部分不变，直通梯度只在训练接触所有激活。每个根 16 个新名称，192 个已教和 64 个未见组合，每组合 32 条新文档。已教曲线取每组合 1、2、4、8、16 次后正确率平均，未见在第 16 次后测。另看 8192 个旧题位置中从对变错的条件风险和纯旧复习 64 步后仍会的新题。
    
主测 C+N+。st 的未见应赢平坦两臂及全量条件残差，重点看基础和修改分别是否同向。h50 的曲线与未见都须赢普通两臂，复习后已教题不退，才值得按跨指标改进报告。两者旧题前测均需达 95%，旧题风险增幅限 0.5 个百分点，同时报告实际差。即使未见胜出，若学习效率或保持明显更差则仅作取舍。比较打开 N 对未见基础、打开 C 对未见修改的额外效果，平均另一开关。关掉开关的留出格可能不可辨认，单独给出，不能直接判为模型失败。8 根配对重抽 10000 次，区间为探索性，不把复用的三个 U53 读表器当 8 个独立预训练，也不把文档复问当作独立函数。随后的可识别同题实验另作判断。


### F4　能否把候选直接用于同题双重变换　11:18 UTC 事前

[SS2 的证书](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/certificates/ss_d2/report.json)。首 2 个世界的 8 格中，给定任务族约束、名字、已教前缀的 U53 读数及其标签，512/512 个留出组合有唯一答案。N+ 和 N− 分别复用已教旧映射和另抽的映射，C+ 共享整个修改函数，C− 各父表下的修改函数不同。所有格均有潜在四分区及可见的同父提示。N− 的“原样”指另抽的映射原值，不等于旧题的答案未变。每格 64 个未见中 16 个原样、48 个改写，重复 32 条新文档。这里的指标和 [F1/F2 开发对照](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/f2_dev/summary.csv) 对应不同任务。

[同题六臂](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/ss_p2) 在 C+N+ 上平坦无均衡已教 99.59%，未见 6.45%，Nested 未见 2.93%，都接近或低于均匀猜测的期望 6.25%。**AI 预测。** st 与 h50 只能把同一输入分给两种函数，预计更可能赢在原样，若改写未见同样赢两种平坦模型且能超过均匀猜测，再复验并区分受益于哪项结构。若未过，第一阶段只说明两种需求分别作用于不同题目时可以借用信息。转到可显式串行执行两个函数、区分更新的设计。直接复用 [全部条件与预算](synthetic_structure.md) 和 ss_p2 对照，不再调参。um1217_ss_p2、um1217_inputs_ss_reader、um1217_inputs_ss_d2。本地 F3 后 2×4×2=16 次。


### F3 与 F4 验收、F5 调整参数更新　11:23 UTC 事前

[F3 八根配对](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/f3/paired.csv) · [64 个追加终点逐题复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/f3audit/manifest.json) · [六臂 192 个终点](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/r1/manifest.json)。结构分开出题时，st 对 flat0 的 C+N+ 未见差 +19.12 百分点 [11.72,26.12]，对 flat +20.75 [13.89,27.86]，对全量条件残差 +14.18 [9.47,19.07]，均 8/8。原先会答的旧题在混合后 1/65489 丢失（无均衡 23/65494）。但已教曲线对 flat0 −8.19，全部学完后复习旧题，已教降到 73.48%，从先前答对到失败 8010/41729。flat0 为 91.49%，丢 4054/48872。打开 N 时相对于 flat0 未见基础多获益 30.37 点，打开 C 时修改多获益 13.04 点。打开 N 也让修改相对优势少 10.80 点。这一负交互提示两种学习会彼此竞争。h50 对 flat0 未见 +6.06 [−.84,+12.36]，已教曲线 −1.47 [−4.85,+2.23]，未达到跨指标判据。
    
[F4 两根开发 16 个追加终点复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/f4audit/manifest.json) · [全部 64 次](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/f4/summary.csv)。st 直接搬到同一题组合，未见 10.72%，原样 30.57%，改写 4.10%，低于均匀猜测的 6.25%。已教 71.55%，复习后 47.09%。F1 的条件路由不能作为一般组合能力证据。

**F5 AI 预测。** 在 [同题的概率接力](synthetic_structure.md) 中，先按照方案名软选择旧映射，得到 16 个可能中间值的概率，再将它通过第二组专家的变换分布积分，保留学习到的直通概率。两开发根未见改写 47.72%，平行概率 2.44%，但已教学习曲线低 22.4 点。若瓶颈是后级或门控跟不上，分角色提升实际更新应比统一学习率更快降低已教误差，同时不牺牲改写泛化。若平坦模型也提高同样多，只承认常规调参收益。旧题前测低于 95% 的配置不得以较小遗忘胜出。
    
[更新程序](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/role_rates.py) · [六项与独立 AdamW 对照](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/f5test.log)。um1217_ss_p3、um1217_inputs_ss_d2、um1217_inputs_ss_reader，单卡本地 MIG。只用开发根 35001 和 35002 的 C+N+。复用已存无均衡、均衡、平行概率及串行概率的标准学习率 .003。每一结构均增加四种配置，统一 8 步热身，全程不看任务年代，其他训练量不变。分别加快名称及路由、后四个专家、两者同时、全部参数。平坦模型的后四个只是同位置对照。全局裁剪后保留标准 AdamW 一二阶矩，将对应更新量（含衰减）放大四倍，即 .012。连同历史每臂 5 个预算。主选排序按已教曲线、未见改写、复习后已教的等权均值，兼报各项及硬路由。若没有联合收益，保留串行预测的线索，改变后级变换或训练机制。不得由两个开发根外推。


### F6　用隐藏特征替换中间答案　11:25 UTC 事前

概率接力若直接放到大词表，构造每个变换的全词表转移矩阵代价很大。F6 在同一层内部定义 64 个可学习隐坐标。W₁ 和 W₂ 按 4+4 分组，各组由名字产生路由。前组得到常用变换后的非负表示。后组用各自的 MLP 变换归一化坐标基，成为 64×64 的行归一化转移。对直通选项和转移后的表示取概率期望，只在最后投影词表。此处没有给中间答案监督，和分析用的 SAE 也没有共用字典。

**AI 预测。** 如果后级只需要能复用的隐坐标，那么 latent_soft 相对同宽两组并行 latent_parallel 也应提高未见改写，若只输出概率版本有效，应优先研究中间监督和可识别性。latent_sparse 只在两次隐空间归一化保留得分最高 8 个，测试去掉其余通道是否有帮助。latent_cont 为连续接力。四版均 74752 个参数，原始训练执行的线性及混合 MAC 估计 73984，平坦是 73472。密集训练不能作为推理速度证据。[代码](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/feature_transfer.py) · [无标签接口及梯度](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/tflatent.log)。同 F5 数据、原训练器、原学习率、四格两开发根全部 32 个单元。只作开发检验，先看 C+N+ 的改写及已教曲线。


### F5、F6 回验及 F7 条件写入　2026-12-17 11:39 UTC

[分组步幅](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/f5audit) 与 [中间隐码](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/f6audit) 均已从最终文件复算。C+N+ 两开发根上，串行后四专家单独 4 倍实际步幅令未见改写从 47.72% 降至 1.04%，全局 4 倍为 7.81%，只加速名称或同时加速后四的旧题起点均只有 88.23%。后组固定身份不代表只学习例外，该加速法弃用。F6 连续接力的已教曲线均值 56.74%，末项 99.74%，未见改写 3.19%。64 维隐码软接力 2.47%，Top8 为 2.08%，平行 2.05%。这三个版本均未重现可解释中间答案的泛化。

**F7 事前预测，AI。** 在保留前后接力的前提下，若让一次错误主要更新方案和原始证据都相似的输入，已教曲线和复习后已教应比没有这条路径时更好。若改写未见同时被破坏，快速更新仍在干扰迁移。如果相同修正的平坦模型、并行模型也能等效推广，不能归功于接力。

[模型](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/factor.py) · [更新](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/correction_run.py) · [联合特征](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/product_features.py) · [测试](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/f7_landed.log)。Neon AN-10E44232A1。CPU 联合 48 通过且跳过一项 CUDA，开启 GPU 后 49 通过。复用 um1217_ss_p3、um1217_inputs_ss_reader、um1217_inputs_ss_d2、本地 MIG。只用 35001/02 C+N+。每个 74752 参数。8 个专家各缩到宽 48，腾出 16384 个参数 B。LN 后方案向量前 16 维与冻结证据前 32 维相乘展开到 512，保留绝对值最大的 192 项并归一化为 k。对照为相加后除以 √2 再 GELU。隐更新 kB 由原解码器的前 32 维归一化读出，给 5% 均匀平滑后的对数概率加修正量，最后统一归一化。无需分组或时代标签。基础 CE 和负载项 .01 按原 AdamW 训练，无均衡臂除外。修正后的 CE 仅反传到 B，B 从零出发，B ← (1−.005w)B−128γw∇CE，w 仍为八步热身。使用稠密训练，另报理论稀疏 MAC，不声称等训练时间。

unb / aux / par / ser / pause / cap / t4 各试乘积 γ=2、5 和加和 γ=5，共 42 单元。pause 在直通概率过半时停止更新变换矩阵，cap 限制路由及变换的分数标准差，t4 为变换温度 4。沿用 F5 等权选型，旧题前测逐根达 95%，混合后旧题遗忘相对常规平坦不恶化超过 0.5 个百分点；联合分只作开发排序。若一个指标提升、另一个大幅退化，仍按取舍报告。


### F7 开发结果和同模型关断　11:43 UTC

[核验 42/42](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/f7audit)。最低旧题起点 99.80%。两根等权最高是 cap_dot_5。已教五点均值 91.13%，改写 27.18%，复习后 99.53%。unb_dot_5 为 86.50/3.81/93.88，aux_dot_5 为 86.58/2.57/95.32，par_dot_5 为 88.94/2.12/97.18。cap_sum_5 为 34.30/3.03/86.18。既有乘积更新的通用收益，也有接力的额外收益。两开发根不能确认可复验性。完整宽度 cap 的改写 65.43%，额外分支牺牲了相当一部分泛化。

**AI 预测。** 在完全相同已训参数下，关掉修正应让未见改写中由错变对的数量大于由对变错，同时已教题相反。如果不是这种模式，优先查专家宽度或优化路径。用归档的逐位置输出，不新增训练。比较旧题、五个曝光点和复习节点。使用 um1217_ss_tf7 的源哈希并复核基础输入摘要。


### F8　更新时分开约束两路特征　2026-12-17 11:45 UTC 事前

F7 同一 cap_dot_5 关断修正，[逐例口径](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/remove_ss_tf7/change.csv)显示，开启修正在 12288 条已教读数里改对 3828、改错 0。3072 条未见改写中改对 272、改错 519，正确率 35.22% 降到 27.18%。前述 65.43% 来自完整宽度，不能全部归因于修正的覆盖。下一个问题是能否减少同一组权重的干扰。

**机制及可反驳预测，AI。** 两个例子可能只在方案或只在证据上相似。把本次写入方向沿已频繁使用的特征压低，若干扰来自两侧相关，约束两侧应比原始方向更能保留接力对未见改写的答案，维持串行已教曲线和复习后准确率。若未见改善只来自把已教分支变弱，或者平坦分支相同幅度获益，不据此主张接力。将名称、证据各取前 32 维 L2 归一化。为可分解，乘积不截断，B 重排为 1024×16。对照 raw 保持同一前向结构。F7 与 F8 的跨版本差异不作单因素解释。

每一路训练特征 s 的二阶矩 C ← (7C+sᵀs/128)/8。以 R≈(C+λI)⁻¹ 计算 u=Rs/(sᵀRs)，同题响应 sᵀu=1。读仍用 z⊗x，B 的梯度中用 u(z)⊗u(x) 替换。推理时不读 C。按部署与训练分别计价，训练每侧多 1024 个二阶矩数和约 9216 MAC/样本，实际实现用 14 步矩阵迭代，另报时间。额外 2049 个缓冲标量用于两侧及游标一致性，不是可训练参数。该优化是分块二阶矩预条件，并非新的求逆算法。

[投影及更新](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/metric_write.py) · [二阶矩](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/stream_metric.py) · [训练和精确回放](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/metric_run.py) · [首轮单测](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/f8_app.log)。Neon AN-5DE1B7F1FB。um1217_ss_p3、um1217_inputs_ss_reader、um1217_inputs_ss_d2，沿 F7 旧题门槛、指标与训练。35001/02 C+N+，每种架构取相同 6 种更新，γ=5 时 raw、只改名称 u、只改证据 v、两侧 uv、两侧较高阻尼 d5（λ=.005，默认 .001），另试 uv 的 γ=2。unb、aux、par、cap、pause 各 6，共 60 单元。只在开发集选型，另做复验。


### F8 结论、SS2 识别限制与 F9 预算　11:50 UTC

[60/60](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/f8audit) · [关断修正](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/remove_ss_tf8/change.csv)。同一读取结构下，cap_raw_5 的五点均值、未见改写和复习后已教为 92.74%、28.71%、99.67%，两个方向都校正为 95.38%、32.06%、99.70%，只校正方案为 95.58%、32.81%、99.70%。只改方案时未见改写里改错由 482 降到 321，改对由 282 降到 247。只校正一侧已经够用。此时 2 个专家硬化推理的线性 MAC 是 30976，超出平坦 24320。真实训练仍做软选择。二阶矩写入与 [ROME](https://arxiv.org/abs/2202.05262)、[K-FAC](https://arxiv.org/abs/1503.05671) 有关联。此处按两路输入二阶矩分别预处理本样本写入，未估计完整 Fisher，也没有按事实作编辑。

**反例。** [SS2 计数解法](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/v2_shortcuts) 表明知道任务约束的离线算法，不读旧题或路由，即可在 C+N+ 取得 97.66%。因此撤回任何“只有复用旧知识才能做对 SS2”的强解释。实验测得的模型差与同模型路由干预仍成立。下一步固定目标、改变其他名字的转移和预训练的关联，允许输出重复。F9 仅用于在同一训练范式选择成本更低的候选版本。

**F9 事前预测，AI。** 缩小快速分支，把参数还给普通专家，相比 48 宽版本应能降低对未见改写的伤害并保留快速学习。比较一条 32×16 的乘积投影到 16 个隐通道 (c)，另一条 32×32 投影到 8 个 (d)，各 8192 参数。普通专家宽 56，模型头共 74752。cap c 每次稠密线性投影与混合 53376 MAC，按实现逐项报告，若部署为两名专家与已缓存的变换表则 23808，另有交互及训练预条件。模型使用的第一、第二阶段专家均自主分配，保留共享解码器。以 [F9 源码](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/compact.py) 为准。

六个开发世界 35003–08，C+N+。um1217_ss_p3、um1217_inputs_ss_d5、um1217_inputs_ss_reader。每个家族 unb、aux、par、cap、pause 都试 c 的原始、校正名称、校正两侧以及 d 的校正名称，γ=5。额外固定 cap_cu_5 分支与更新，只将专家宽度改成 64 或 48，非等参，仅作宽度诊断。共 132 个单元，沿用 F7 选型及门槛，等预算版本和保留者都在 SS3 重新评估。首次单测给旧版 F8 的模式套了新版的配置解析器，修复测试隔离后 [6/6](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/f9_app2.log) 通过，验证前版等价性、分账及推理独立性。


### F9 复验与 F10 固定目标的第三版　11:56 UTC

[原始复核 132 项](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/f9audit) · [相同状态去修正](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/remove_ss_tf9/change.csv)。同一 γ=5 及仅校正方案，48、56、64 宽接力在 SS2 六开发世界的未见改写依次为 23.33%、35.21%、31.73%，关断修正为 33.66%、49.28%、40.96%。没有“越宽越好”的单调关系。以等参数头的 56 宽为准，只校正方案的结论没有在压至 16 维的证据上保持。两侧分别校正的五点均值/改写/复习后已教为 95.37/42.23/99.96，原始写入为 90.65/33.12/99.92，同样两侧校正的平行链 92.63/5.54/99.35。仍是 SS2 内部选型。

**F10 AI 事前。** [SS3 数据与原基线](synthetic_structure.md) 把目标方案的题目和答案固定。大规则 P 在所有新题中相同，N 开关只改变旧方案所教的 P 或独立表 P′，包括复习。R 的 6 个输入保持原样，另 10 个独立抽非自身答案，允许重复。C 开关只改变另外 12 个方案是否同用目标的 R。在每个独立家庭内把四个兄弟世界的 R 轮换给非目标，每个名字每个输入的总标签数按四个世界合起来不变。兄弟世界从同一初始化独立训练，彼此不共享已学权重，所有变体仅用内容表示与无意义的名称。两个开发家庭（36001/02）共 128 个目标未见格，其中改写 76 个。每格 32 次不同文档提问。SS3 不靠行内答案不重复。已知生成约束的离线求解器不参与模型预测。

**判据。** 锁定 F9 的 cap_cuv_5，普通模型 unb_cuv_5、aux_cuv_5 和不接力 par_cuv_5 均给予同一条件分支。另检验 pause_cuv_5、cap_craw_5。与 P9 的无条件修正基线并列。共 6×8×4=192 次。方向是同时超过两种平坦和同分支的平行模型，尤其是目标未见改写，同时不丢旧题。若只有已教提速，优先检查公共函数识别。若正确条件与错误条件同样有利，不归因于结构。旧题前测、已教 1/2/4/8/16 曝光均值、末项、未见原样和改写、复习后保持分别给出。所有终点不剔除失败，旧题和复习遗忘都从相应原本正确集合计算。相同位置配对，先在 4 世界内合计改写的分子和分母，再按家庭等权。开发两家庭不作显著性裁定。

[复用接口](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/s3_route.py) · [前向检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/f10_adapter.log)。um1217_ss_tf9、um1217_inputs_ss_d3、um1217_inputs_ss_reader。单一 H100 MIG，P9 开发完成再接。原预测分支为单标签 CE，合并后 CE 只校正独立参数，没有 P、R 或阶段监督。统一 74752 可训练参数加 354432 冻结参数，比较全部稠密执行量、部署硬路径及计时。


### P9 快读复核，F11 传入哪条预测　12:03 UTC

新题两开发家庭的[八臂和学习率复核](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/dev_p9lr/family.csv)。合并四兄弟的改写分母后，serial_cap 在四格 C−N−、C−N+、C+N−、C+N+ 的未见改写为 6.89/4.08/4.08/56.19%。C+N+ 目标已教五点均值 50.40，复习后已教 80.89。flat 初始 .003 为 57.69/90.40，flat0 为 57.33/95.07，flat .0015 为 53.35/96.63，保留三者。不是按三者中较弱的一项设门槛。直接分层 nested 的目标改写仅 4.98%。[复算](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/s3_eval.py) · [配对](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/s3_compare.py)。统计首次运行遗漏硬分配的分点列，补齐后发现 json 缺 import，保留两个日志，修正后全量通过；未改原始记录或预注册样本。

**F11 AI 预判。** C+N+，保持 F10 的 cap_cuv_5 主方案、同样的学习率和宽度，开发家庭 36001/02，UM 输入同 F10。mean_cuv_5 保持名称选择的直通分支，后半只接收对同一输入的四名专家预测的平均值。若当前方案选出的中间预测是关键，未见改写应下降。stop_cuv_5 前向不变，只禁止变换通过第一阶段向后传梯度。如果不降低改写，可把前向复用和反向协同分开。row_cuv_5 让每个中间预测分别决定是否改写，直通的 logit 等于名称偏置加归一化变换矩阵对角项相对其他项的 log-mean-exp 差，改写只在非对角项归一。若只改善原样，不采用。三项共 24 单元，不根据新试验结果更换预先选出的 F10 主模型。仅 mean 项进入确认对照以隔离传入内容，不新增自由参数。[代码](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/link.py) · [配对验算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/link_cpu2.log)。第一次 CPU 试验误复制已推进一次的二阶矩，改为从原点复制后，原始版所有梯度和前向与 F10 对齐。


### SS3 新样本确认方案　2026-12-17 12:03 UTC

先选定 cap_cuv_5，在不查确认集训练结果的前提下固定对照。24 个独立家庭 36101–36124，各有四兄弟，每位 U53 读表器对应 8 个家庭。um1217_inputs_ss_v3、um1217_inputs_ss_reader、um1217_ss_tf9。[数据](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/inputs/ss_v3/manifest.json) · [可辨认性证书](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/certificates/ss_v3/manifest.json)。96 世界、4 格、每格 1536 个固定目标留出组合，其中 963 个必须改写。32 份独立于训练的输入文档，词义/函数和相同源文档会复用。改写读数 30816，统计单位是家庭。开发集与此处都不以事后效果裁掉任何起点。原题预热、混合和复习对应 32768、16384 和 8192 个有效答案。每个新组合真实看过 16 次或 0 次，混合期包含 3072 个新答案。检查点中保存各节点预测及末状态，不按留出集早停。

**预判与对照。** 普通 flat0、flat 均用原步长 .003，额外保留 flat@.0015；shared、residual、all_residual、nested、parallel_prob、serial_cap 采用相同默认步长。带 8192 参数分支的 unb_cuv_5、aux_cuv_5、par_cuv_5、cap_cuv_5、cap_craw_5 同步比较，补充 mean_cuv_5 打断特定答案向后传递。15 个模型每个 74752 个可训练参数及 354432 冻结参数，共 5760 个训练单元。平坦、共享、残差和分层模型从完全相同初始参数出发。快速分支五臂的初始值同源，和 64 宽模型宽度不同。记录每个实际训练流、状态与日程摘要。每臂每次 57344 个有效答案。两个方法家族的历史探索量不同，不能宣称研究总调参量相等。快速更新强对照使用完全相同的分支与 γ，平坦另给过 3 档学习率。按前述时间顺序在本地 MIG 一次一个进程。

**主要检验 H1。** 固定新题，在 C+N+ 中，cap_cuv_5 的第 16 次曝光后目标未见改写应同时超过两种默认 flat、低学习率 flat、同更新 par_cuv_5、aux_cuv_5 和去掉条件输入的 mean_cuv_5。任何一个不超过，都不宣称已排除全部竞争解释。其余模型同表展示。**H2。** cap_cuv_5 相对 par_cuv_5 及 flat 的改写收益，C×N 双差在世界间应为正。双差为 11−10−01+00。若只在 C+N+ 有效且旧题无灾难退化，支持该方法能利用所操纵的联合条件。C− 目标改写不可辨，不据此声称四种数据难度相等。不能凭训练自发形成这种路由就推出自然语言存在同样结构。

**联合判据。** 目标已教 1/2/4/8/16 次的等权正确率，以及只复习旧题后目标已教正确率，对默认及低步长普通平坦组都应提高。对同快速分支的平坦、平行模型单列独立贡献，若这些项基本相同而未见改善，只认泛化增量。旧题前测最低检查 95% 与旧题原对后错差上限 0.5 个百分点同时核对，未过保留失败、限制保持结论。另报目标未见整体、保留项、复习后未见改写、两种原对后错率、NLL、硬化推理与真实时耗。按四兄弟内合计的有效分子和分母先求比率，再对家庭等权，按家庭联合重抽 20000 次计算百分位 95% 区间，并给去平局双侧符号检验。六项主要比较一并要求区间下限为正，再给六项 Holm 校正，次要比较均为描述性。区间仅反映这三套冻结读数条件下的新任务差异，不覆盖新的预训练。


### P9、F10 与 F11 开发结果　12:11 UTC

[384 条基线及校验](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/p9_checks) · [三批训练同目标汇总](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/ss3_development/family.csv) · [条件差及区间](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/ss3_development/contrasts.csv)。只看两开发家庭，不能用其区间作确认。原接力 50.40/56.19/80.89，完整分支 95.29/52.41/99.87，依次为已教五个曝光点正确率均值、未见改写、只复习旧题后已教正确率。保留两阶段带来的绝大部分泛化，未完全追平。校正方向去掉后为 90.59/43.33/99.88。同样快速分支给辅助均衡平坦是 90.44/3.88/98.61，给平行变换是 91.35/10.16/99.35。cap_cuv_5 改为两级各硬选一名，改写 52.99%。旧题前测 99.88%。按混合阶段最后一步与复习后分别计伤害，不能直接相减替代遗忘。

F11 把传给后级的预测换成四个专家的平均，已教曲线 95.90%，未见改写只有 9.97%。阻断后级沿中间预测回传，已教 95.31%，改写 52.31%。据此优先测试结构优势是否来自前向提供正确中间结果。逐中间值决定是否修改的 row_cuv_5 将关断快速分支时的改写提高到 66.61%，结合后只有 55.47%，已教曲线 93.71%。保留原预注册主模型。末状态回验第一次因 Python 元组与 JSON 列表类型不一致而停止，已核实系两路校正配置的序列类型差异。[首轮错误](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/recount_ss_tf10_original/first.log) · [序列检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/f10_json.log)。将检查点配置也做与训练 json 相同的序列化后 192/192、24/24 通过，无需重训。


### N14　末层专家是否应分开接收语境与刚读回的内容　2026-12-17 12:12 UTC 事前

SS3 中仅在目标名称对应的原预测上继续变换，未见改写才改善。真实 DCLM 没有可直接观察的“旧方案答案”，N11 的固定模型换路由仍不如原生。先让专家自己学习是否根据上一层语境调整注意力内容。不把合成的 16 个答案当作真实表征。也不引入额外词表缓存。

**假设 AI。** 在末层 FFN 中，让一部分专家单元只看上一层全局语境，另一部分只看新读回内容，且由前者调制后者，应比混合后做同样的门控更能降低低频预测损失。相反，如果只让同一组输入经过 sigmoid 门同样有效，优先解释为常规门控。如果分开有用但乘积没有增益，只保留分开表征的线索。[Gated Attention](https://arxiv.org/abs/2505.06708) 已比较过多种注意力门，这里只检验进入末层专家的来源与乘法调制的交互，不宣称一般门控为新方法。

**四格。** 基线为 N10p 归档的 ph_heads。F 与 G 构造查询，K 用 G，V 用原输入嵌入，注意力输出投影后得到 A，末层路由始终看 X=RMSNorm(G+A)。每个专家前 128 个单元始终用 X。后两组各 64 个单元 u、v 用 X/X 或分别用 RMSNorm(G)、RMSNorm(A)，共享原末层 norm2 尺度。无门是 GELU(u)、GELU(v)，有门把后一项乘以 2σ(u)。其他层、Top-2、.01 辅助均衡、训练量和初始化不变。self 为 X/X 有门，split 为 G/A 无门，condition 为 G/A 有门。记录双差 condition−split−self+原版。这里没有额外答案监督、快速更新或强制分组。模型根据下一词损失选择参数及路由。

[试验配置](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n14p.json)。先复用 N10p 的 DEV 根 2831–2833 和 4096×256 的开发位置。逐种子验证旧入口与新入口的默认计算和梯度一致。um1217_inputs_dclm、ce1216_text、um1217_remote_n10p_results。2 卡 5090 Spot 单节点每卡独立训练，新增 9 次。DCLM 相同 65536 行 × 256 目标 = 16777216，batch 32，2048 更新，每种子复用采样顺序，BF16 FP32 主参数，原 .002 日程和 AdamW。6558464 参数，理论选择后前向线性与注意力 3812624 MAC/词，训练仍执行密集专家，另有额外逐项门、切片和归一化耗时。先只读 DEV，验收曲线、事件、保存与恢复、吞吐和逐文档损失。若简单拆开或乘积版本在总体与至少一个低频指标均改善，另一个低频项不比基线差 .005 以上，则在原五根不同 EVAL 确认。判定门控时要求同时赢自调制和分开不调制，对比三项分别列出。在 EVAL 上不换版本。如果条件版失败，在核心方法上不新增这一项。


### 执行 N14 与 SS3 歧义敏感性补充　2026-12-17 12:17 UTC

N14p 已由 [AN-3FBBDF9985](../../../../../.research/runtime/astra-neon/AN-3FBBDF9985/handoff.md) 交付条件专家组件。[首次失败复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n14_err.log) 发现分块 GEMM 的 FP32 梯度误差 1.49e-6。保留原生逐位测试，修改分块容差，另以 FP64 核定。[整模与预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n14p_pre.log) 49 项通过，原始 N10p 三个起点的参数、前向与梯度逐位相同。[pt-wth47bt3 资源回执](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n14p/acp_receipts/submit-um17-n14p-20261217T121619Z.json)。A13p 独立四卡，已到 262144000 训练目标，单次 65536 个验证位置的损失 4.30368261，1000 步恢复点存好。

[只用新题的可辨认性检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/r3_no_old/report.json) 采用完整生成族先验。C+N− 中 955/963 个目标未见改写可唯一恢复，8 个有冲突。这个求解器不能参与模型训练。主比较保留全部，附加比较在四格、所有模型中同步去掉这 8 题，原定估计方法不变。若去掉后方向变，撤回依赖旧知识的一致性解释。若同方向，排除“仅因 N− 更多无解才有差距”的解释，仍不能排除辨认计算更难。此时主候选尚未在正式世界开始训练。


### SS3 的硬路由能否单独执行　12:34 UTC 事前

原先模拟硬化仍算出所有专家。若对应的预测可以部署为选择性计算，固定第 448 步检查点，仅算选中的 MLP 或查选中的变换矩阵，应复现原硬化结果。若发生超出 1e-4 分数差的分类变化，暂停硬化推理判断。任何平局歧义都要计数。若正确率核对而耗时不降，只认选择性执行，不认速度改进。开发 ss_p9、ss_tf10，正式 ss_r3、ss_tf12，分别配同一 U53 读数与 SS3 数据。C+N+ 每世界 16384 个测试读数，平坦无均衡、辅助均衡和 cap_cuv_5，精度核对 CPU fp32。实际部署成本用第一家庭的第一兄弟，单线程 CPU 与空闲的本地 H100 MIG 上分别测，固定样本重排，批量 128 和 2048，各预热 10 批、计 7 轮各 30 批、交替次序。含路由、分发、校正、输出及选择计数，不含读表器与主机到设备拷贝，报告准备成本，真实加速不能由理论乘加直接推出。

按研究者后续指令，编码改为同一 GPT-6.2 Sol 长期对话 01a283f8-d66f-7d40-8041-823dd9856729，Astra 01a27e01-aa37-7fb2-9715-8db9f5cfade0 独立验收。[AN-13C8850E1B](../../../../../.research/runtime/astra-neon/AN-13C8850E1B/handoff.md) 和 [AN-DB9B31C3EF](../../../../../.research/runtime/astra-neon/AN-DB9B31C3EF/handoff.md)。两轮 CPU 单测 2+6 通过。[非连续输入和未选权重污染](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/test_s1_hold.log) · [额外的计时器与误差核对](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/test_s2_hold.log)。[推理](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/hard_dispatch.py) · [核对](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/hard_eval.py)。


### SS3 分组推理开发验收　12:38 UTC

[复算](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/p9_real_hard/replay.json) · [时延](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/p9_hard_cpu/speed.json)。8 世界 × 3 臂 × 16,384 条，预测与对应已保存的硬化结果均无差异，密集对照的最大 logit 误差 9.537e−7，原保存 NLL 绝对误差最大 4.768e−6。复习后硬化未见改写按读数直接汇总为 1373/2432、82/2432、137/2432，分别对应传递加快更、平坦均衡、平坦无均衡。此处只核验硬化执行，不用合并读数替代主表的家庭等权和软门预测。

单核 7 轮中位数，B128 传递快更与平坦辅助均衡分别为 165690 和 220121 条/秒，B2048 为 509257 和 614041。按调用次序第一次准备分支约 3.30 毫秒，平坦 0.0045 毫秒，另有冷启动误差。选择性计算属实，CPU 实现吞吐更低。不能宣称更快部署。继续同口径验正式样本，实际 GPU 和训练时间分别报告。


### N15　愿意押重复，还是在多个旧词中选择正确的一个　12:42 UTC 事前

**问题来自两个反例。** [CPR 表 2](https://aclanthology.org/2023.findings-acl.805.pdf#page=6) 仅改变对前缀词的处理已能提高词预测。[Shifting Mechanisms 表 5](https://arxiv.org/pdf/2609.38530#page=8) 的较好总体检索和较差相似键辨认可以同时出现。当前实测同查询只改末层旋转，重复损失巨大改善而首见略损。故 N15 先重放 N10e，不用新训练换取同一问题的证据。按原 5 个种子、8192 行 EVAL 各 256 个预测、全部 2097152，低频首见 338456，重复 81685。um1217_inputs_dclm，ce1216_text，um1217_remote_n10e_results。优先复用本地 MIG，在当前合成训练串行队列之外空闲时运行。无需再申请卡。

**实测定义。** 对低频目标，L 是按既有训练计数分入组号不小于 2 的词元种类。重复时 U=L∩当前可见前缀的词种，首见时 U 为 L 去掉所有可见前缀词种。自然对数，逐位置分成 A=−log P(L)、B=−log[P(U)/P(L)]、C=−log[P(y)/P(U)]。严格相加等于原 NLL。首见与重复在各自样本上单列，重复中标出只有一个低频旧词、多个、多个且最近低频词为错误候选、上次目标距离超过 16 且最近低频词错误。集合按不同词元计，每次词元位置为一个有效目标。不用后文或标准答案影响模型。

**预判（AI）。** 先比较 ph_heads 相对 ph_all（位置），再比较 ph_heads 相对 ph_heads_gg（查询）。如果改进只来自更敢押重复，B 应减小且首见 B 上升，C 在多个候选且最近为错误项时没有稳定降低。若只是更乐于给低频概率，A 应主导。若细粒度查询帮助分辨具体证据，该困难子集 C 应下降。两项可共存，给全部绝对差和按模型种子、文档共同重抽的 95% 区间。两个困难子集的 C 为预先指定的主要判断，报告未调整与两项 Bonferroni 区间。严格复算 N10e 的测量口径，超出容差先查工程差异。C 改善只支持更好的候选辨别，不能由此宣称真实长尾复用已证。若方向不清，优先做 A0 同深 Q 对手或维持原方案，避免再叠加路由。


### F14　用简单对手识别专家到底共享什么　2026-12-17 12:52 UTC 事前

**两件事分开。** 开发集 C+N+ 中，快校正之前，cap_cuv_5 和 cap_craw_5 对相同未见改写都答对 55.36%。加上校正后分别 52.41% 和 43.33%。[计数](</data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/ss3_development/family.csv>) 中分母为各家庭全部未见改写。改错从 17.92% 降到 9.96%，救对从 5.90% 升到 7.02%。增量主要来自少改错。已见组合给一次示范后的正确率另从 64.57% 提高到 79.35%。因此一项问题是能不能更经济地学会推断，另一项是学得快的参数能否少破坏推断。两者都要对照同一快分支。保留既有主确认，不用本轮筛选改变它。

**文献改变的选择（AI）。** [原文、条件与迁移边界](../../../../../daily_research_reports/1217/meeting_report/moe/related.md)。按 16 种答案分别运行改写专家，在小题上可缓存，在大词表上不可照搬。相较继续改门控，最有价值的是先改变传递的表示与计算顺序。对照假设如下。

- 若中间预测的语义足够，Baton 式先把预测压成加权嵌入，再应用改写网络，应保住未见改写的收益。如果对照明显变差，需要保留多个候选分别处理。embed_cuv_5 和 cap_cuv_5 都从同一个权重集合起步。前者不需要答案数平方的矩阵，但 16 类时执行更多计算。
- 若直接拟合四张 16×16 变换表已经足够，二级 MLP 不宜当成必要条件。direct1/8/32 三组表的初始打分完全由相同 MLP 初始化得到，然后移除后四个 MLP。实际表分数为训练参数的 1/8/32 倍之一，初始参数作对应逆缩放。只调整这一个参数化，考察 AdamW 下不同的有效步幅。47,104 个可训练参数。大词表不采用此实现。反过来若表落后，参数量与学习过程仍是可能原因。
- 若逆矩写入有助于减少误改，mirror_cuv_5 反射掉垂直于读取键的写入分量，应比正向写入更常把原本正确的未见题改错。镜像对单个非零键保持其自响应及写入向量长度，零键写零。对每个模型分开报告实际训练、前向相同的部分、原有判断。镜像若跟正向相近，就放弃把方向视作关键。逐样本不等于整批，报告每步私有梯度范数。

**范围与判据。** 本地 H100 MIG 延用 SS3、um1217_inputs_ss_reader、um1217_ss_tf9。先用开发 um1217_inputs_ss_d3 两家庭只跑 C+N+，5 臂各 8 世界。没有评估中途选步。每次沿用相同 57344 答案、448 步、同样 128 批量和 .003 峰值日程。直接矩阵按开发集第 16 次曝光后未见改写正确率选一档，同分先已见曲线，再选较小尺度。embed、mirror 和选定的矩阵均在 um1217_inputs_ss_v3 24 家庭 C+N+ 各 96 条复核，不据开发显著性淘汰。此为共用正式样本的事先约定补充比较，独立于主六项假设的接纳。保留三臂全部结果。方向和尺度预判分别记录，不把高学习率重新参数化当成更强算法。

对照基准 cap_cuv_5。三臂都按四兄弟先合计、再按独立家庭等权配对重抽 20000 次。报告 95% 区间。两种简化只有在未见改写、已教五点均值及复习后已教的差值下界均高于 −2 个百分点且旧题额外损伤上界小于 0.5 点，才称在此任务保住效果。这是研究者尚未裁定的 AI 实用容差，区间不足就标未决。镜像主要看未见改错的增量区间及未见正确率的反向变化，分别列出旧题原对后错和第 1 次答对率。其余指标供诊断。


### N14p 验收与决定　12:55 UTC

[作业证书](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n14p/execution_certificate.json) · [绝对损失与吞吐](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/dev_n14/summary.csv) · [配对区间](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/dev_n14/contrasts.csv)。pt-wth47bt3 使用 2×5090 Spot，12:49:43 开始。9/9 条各 2048 步 16777216 训练答案。三臂 8 步断点复验逐一完全相同。训练前本地 49 项通过。DEV 1048576 位置，低频首见 168573、重复 40901。三种子和文档联合重抽 3000 次。

|每个专家的输入|整体|低频首见|低频重复|训练词元/秒|
|---|---:|---:|---:|---:|
|原生 ph_heads|4.19545|6.81942|4.65973|1276382|
|同输入后乘门|4.19774|6.82021|4.67406|1246653|
|分开输入|4.20169|6.82322|4.69968|1173415|
|分开输入再乘门|4.19737|6.81949|4.68252|1198978|

先拆再乘门相对于原生，整体 +.001919 [−.000264,+.004228]，重复 +.022791 [+.007369,+.037555]。整体的双差却为 −.006609 [−.010648,−.002754]。相对拆开的网络，乘门能补回一部分损失。四格里原生仍最好。AI 判断，两种新输入分配均未达到约定的复验门槛。否定将这种分配加入当前架构的理由。N14e 不启动。专家仍看融合态，保留原生路由。N15 下一步区分选旧词和具体辨别。这里没有检验由前一级实际预测分布指导第二级，不能从本次失利推出该构想也失败。

组会材料 [互动网页](../../../../../daily_research_reports/1217/meeting_report/moe/index.html) 由 [CC-86E04FACE2](../../../../../.research/runtime/collaborative-coding/CC-86E04FACE2/handoff.md) 负责页面和独立浏览器检查，AI 主线程保留内容与证据审核。[开发集两屏宽和无脚本回放](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/deliver_dev_s3.log)。


### F15　重选路线能否纠正生成模型的决策　13:02 UTC 事前

冻结 cap_cuv_5 的第 448 步权重，复用同 C+N+，无训练。参考 [RTE 以示范评估组合](https://arxiv.org/pdf/2605.30132#page=5)。每个新名字以首轮 12 条训练输入及已教终点为信息，枚举 4 个一级专家乘 4 个二级专家，用未加快校正的终点平均 NLL 选路线。旧规则和改写类型标签均不可见。禁止拿新题未教答案选路。原模型硬选和软选作为比较。另用全部 192 次训练曝光、只重选一级、只重选二级复核。直通率跟着每个候选二级变化。额外搜索只用于诊断，成本为每个新名考察 16 条路、每条先比较 12 个终点，不能当作同算力部署算法。评估文件按名字连同进度保留。

**AI 预判。** 原生两级若选错了已有功能，用训练例重选应提高未见改写，并改善或维持未教整体。若只改二级就足够，优先改善改写路由。若未见答对率不升，先看错误是否集中在所有路线都答不好的组合或快校正上。失败不能推出这是理论上限。多展示也无法改变的系统性错误不能靠增加相同训练曝光解释。ss_tf10 两个开发家庭先做验收，ss_tf12 同 24 个确认家庭做补充，复用 um1217_inputs_ss_reader、um1217_inputs_ss_d3、um1217_inputs_ss_v3。本地 CPU。固定家庭配对 20000 次重抽。主读数是复习后目标未见改写、12 条重选减原生硬选，同时给相对原生软选、NLL、未见整体、保持原样与已教题。所有比较为诊断。


### SS3 续接及验收代码核对　13:02 UTC

ss_tf13 的去条件均值对照 384/384，复算首次在登记完成前做严格检查，因 um1217_ss_tf13 尚不存在而停止。[保留错误](</data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/ss_tf13_strict_early/recount_ss_tf13.log>)。12:57:10 UTC 登记完成后重新验收，未重训。[复算表](</data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/recount_ss_tf13/worlds.csv>)。ss_r3 追溯 [独立日志](synthetic_structure.md)。13:02:20 UTC，重验的 2859 条加上 213 条补项已完成训练，全量封存中。恢复未加载半成品。

[CC-F283AEA2A6](../../../../../.research/runtime/collaborative-coding/CC-F283AEA2A6/handoff.md) 和 [CC-1CE9BF19CE](../../../../../.research/runtime/collaborative-coding/CC-1CE9BF19CE/handoff.md) 完成 N15 统计与 SS3 验收。原 real_results.boot 会减第一模型第一种子的逐文档值，配对差可直接用。绝对量需在同次抽样加入零对照后减去它的读数。首轮聚合测例有浮点求和误差及 1.004 在 float32 下过小的问题，修正测例并保留正式阈值。第四项测试夹具漏一个广播轴后修复。SS3 按实际快速参数量和指定模型双重检验初始化，不按名称子串判断，避免把 serial_cap 错归。已[通过 16 项和额外反例](</data/250010109/MoE_Router/experiments/1217_unet_moe/checks/sol6_final.log>)。F14 [CC-A5D70A8BBF](../../../../../.research/runtime/collaborative-coding/CC-A5D70A8BBF/handoff.md) 已过[12 项](</data/250010109/MoE_Router/experiments/1217_unet_moe/checks/sol5_final.log>)及[独立等价与预算验证](</data/250010109/MoE_Router/experiments/1217_unet_moe/checks/sol5_land_extra.log>)。合入前做来源核对，合入后逐字节比对。两次落地回归额外重复调用合入前的原件检查，正确提示原件已替换，最终回归去掉这次冗余检查。


### N15 复验　13:04 UTC

[重放核验](</data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n15/verification.json>) · [跨设备误差](</data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n15/replay_agreement.csv>) · [分量绝对数](</data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n15/summary.csv>) · [配对区间](</data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/n15/contrasts.csv>)。15/15 份权重。归档 RTX 5090 的密集 EVAL 与本地 H100 MIG 重放的各组平均绝对误差最高 .000275，单点最大 .66123，每组 top-1 不同率最高 .040%，每组均值误差均小于 .000017。分解与本地逐位置 CE 最大误差 .00000191。使用重放产生的分量，同设备比较。未混用历史位置和分母。

|ph_heads 减参照|位置数|低频总量 A|旧词或首见集合 B|正确词条件 C|合计|
|---|---:|---:|---:|---:|---:|
|全旋转，低频重复|81685|−.32505|−1.04441|−.34843|−1.71790|
|全旋转，最近低频词错误|77543|−.32543|−1.04284|−.35326|−1.72153|
|全旋转，低频首见|338456|+.01197|+.01288|+.00061|+.02546|
|深层查询，低频重复|81685|−.00294|−.01112|−.00086|−.01493|
|深层查询，最近低频词错误|77543|−.00262|−.01081|−.00118|−.01462|
|深层查询，低频首见|338456|−.00327|+.00048|−.00186|−.00466|

**AI 判断。** 主要困难集，目标低频、在前缀中出现过、有至少两个低频候选、最近那个错误。固定双来源 Q，改成整头分工，C 下降 .35326，97.5% 区间 [−.36734,−.33885]。在不同的低频旧词中，正确答案没有任何分数更高的对手时算成功，并列另报。这个比例从 51.10% 升为 62.31%。目标最末一次出现相隔大于 16 的 62588 个位置，C 仍下降 .35153。首见损失却增加 .02546，其中 .02485 来自预测低频总量 A 和押低频旧词程度 B。否定“全部只靠复制倾向”。保留“对重复更有信心也可能伤害首见”。

固定头位置分工，双来源 Q 相对深层 Q 在困难组 C 的差仅 −.00118，97.5% 区间 [−.00620,+.00388]，目标隔得远时 −.00087 [−.00577,+.00360]。B 改善较稳，首见 B 反而略高。不再说 Q 拆分本身已证明更会辨别证据。上述两个困难 C 的区间按每个对手的两组作调整，四项一起也给方向性核对。所有指标是同一批模型训练后的测量。位置分工是训练配置差异，尚未定位某一头的正负作用。

### N16p　同样的旋转频率，非得保留完整的无旋转头吗　13:07 UTC 事前

[Barbero 等表 2](https://arxiv.org/pdf/2410.06205#page=10) 提示旋转的频段也影响词预测。以前半通道组都只抽原表偶数列，不能用它判定完整头必需。N15 看到强的候选辨别差，先隔离这个混杂。相比增大网络或新增复杂路由，同频对照只改预先生成的最后一层位置表。

[两项配方](../../../../../Projects/small-model-moe/code/1217_unet_moe/recipes/n16p.json)。四个头，对每个原始旋转坐标对，始终只有两个头做旋转，频率和具体通道不换位。原 ph_heads 前两头都旋转，后两头都不转。checker 对头编号加坐标对编号为偶数者旋转，每头半数。edges 仅第一个头全转，末头全不转，中间两头沿用 checker。各自有 2、0、1 个完整的无旋转头，完整旋转头也同步变化。主对照 checker 减 ph_heads，次对照 edges。不能由此单独归因某一个无旋转头。

**AI 预判。** 若仅频率覆盖解释旧结果，checker 在低频重复损失能追到原版 .02 以内。若低频重复显著恶化而 edges 居中，继续检验按头分工。若 edges 胜出，优先检查能否留一个完整的内容头同时减少押错旧词。启动独立验证要求总体更低、低频首见或重复至少一项更低且另一项不高 .005 以上。两个都达标选总体更低的一版。均不达标则不推进为新方法。此为开发筛选，不按区间中点声称等效。

两张 5090 Spot。新增 6 次各 2048 步、16777216 目标、3 层逐层 Top2/4、辅助均衡 .01、AdamW 峰值 .002。沿用 N10p 三种子 2831–33、相同训练流与同一 DEV，um1217_inputs_dclm、ce1216_text、um1217_remote_n10p_results。训练前严格验证同参数、同初始化、同 MAC、因果前缀。实测速率另报。验收同 N14p。


### N17　何时把检索结果写回　2026-12-17 13:12 UTC 事前

[动机、简例、推导与文献](../../../../../daily_research_reports/1217/meeting_report/moe/related.md) · [Sol 6.2 交接](../../../../../.research/runtime/collaborative-coding/CC-5FF268E216/handoff.md)。N15 已知正确低频旧词排得更靠前，首见时也更易错押一个旧词。新假设是粗细两组 QK 对位置的偏好重合时，更应写入无旋转头的输出。如果错配强度同样好，就不支持用重合来决定这次写入。

在 N10p ph_heads 三种子 2831–33 上原位干预最后层。未旋转两个头单独求 a=r/(1+r)。r 为可见位置数乘两半位置概率内积。原有一次对 f+g 的检索不变，写回前只改输出幅度。native 参照、两无旋转头乘 0.5、两旋转头乘 0.5、无旋转乘 a、乘错配 a、乘 2a、乘错配 2a。错配在完全相同当前位置词及位置中按真实注意力熵就近配对。最后 3 个循环，单例不动。配对跨文档，只可诊断。报告重配率和强度变化。2a 让无偏好的一路对应原强度。

**AI 判据。** 两个整头减半先判断谁影响首见 B 和困难组 C。主检验为 a 减错配 a 的总体损失、首见 B 及困难组 C。总体和首见 B 同时下降，困难组 C 增量上界小于 .005，并且相对原版总体及首见都下降，才推进这个无参门。若优于错配但不能赢原版，可能只减少了一种有害消融的损伤。此时检查 2a 对照，只有重合量仍有区分度时才考虑有参数的校准。若没有优势，改测低代价的有监督写入预测，放下固定公式。三种子 DEV 仅用于筛选，按种子与文档配对重抽 4000 次，列95%及97.5%区间，重复检查与不确定性分开报告。DEV 4096 篇，1048576 位置，其中低频首见 168573、低频重复 40901。um1217_inputs_dclm、ce1216_text、um1217_remote_n10p_results；本地一张 MIG，等合成训练让出。沿用 N15 路径和 MAE < .001 验收。


### N15 补充核对及 N16p 执行　13:12 UTC

将两个对手各两项 C 一起做四重 Bonferroni 检查。[核验输出](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n15_sensitivity.log)。从逐文档分量复算 98.75% 配对区间。相对全旋转，困难与远距困难为 [−.36901,−.33684]、[−.36741,−.33573]。相对全深查询，对应 [−.00667,+.00442]、[−.00632,+.00398]。判断不变。

N16p [实测预算](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/n16p_cost.csv) 为每词激活 3812624 MAC，参数 6558464，两组一致。合并前旧模式输出复核，合并后 [70 项 CPU 测试通过，24 项设备相关跳过](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/sol8_land.log)。[执行回执](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n16p/acp_receipts/submit-um17-n16p-20261217T131041Z.json)。pt-00e4dpng，2×5090 Spot，与 pt-d6c35ukx 4×5090 Reserved 并行。


### 13:34 UTC　回到 V5 主线及已有实验收尾

研究者指定按预测功能组织 QK 与更新，先理想路由，再学路由。用现有 E15 的原表，新工作归[专项记录](qk_interference.md)。N17 仅有隔离副本，没有落地或实验。停止扩展旋转位置与末端写回。不追加尚未开始的 F14 等训练分支。原有训练照常收尾。

SS3 本地进程于 13:18 UTC 中断。按既有 24 家庭确认方案续接，假设、分母和选择条件均不变。732 条完整，下一条 w361100_c1n0_cap_cuv_5 只做了 128/448 更新，无可续训点。[现场与摘要](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/ss_tf12_1217_1318/)保留原文件及校验。从该条起按原配置补齐 1188 条，不重复已完成的运行。[恢复工具](../../../../../Projects/small-model-moe/code/1217_unet_moe/transfer/s3_finish.py) · [独立核验](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/sol10hold.log) · [重放记录](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/ss_tf12/resume/)。

A13p 四卡 RTX 5090 Reserved，第 1908 步精确 500000000 有效目标，检查点完整，同一批 1024 段、2097152 个位置。[绝对值](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/a13p_mid/summary.csv) · [公共起点和语料核验后的配对差](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/a13p_mid/paired.csv) · [时间](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/a13p_mid/windows.csv)。总体、首见、重复为 3.97377、8.27104、4.15721，相对历史 A0 为 −.13916 [−.14231,−.13607]、−.11699 [−.12352,−.11044]、−1.18984 [−1.22826,−1.15565]。训练步内 81620、有记录开销后 64079 有效目标/秒。属于现有整套结构，未隔离 QK 更新保护。该历史比较仍需已安排的一次同机型 A13b 复验。


### 13:52 UTC　SS3 再次恢复与原计划最后两种位置条件

本地 ss_tf12 进程随会话再次退出（143）。登记文件核实 1343 个完成，w361173_c0n1_cap_cuv_5 在第 128 步，未写入末状态。仅将这一条的三个原文件连[校验摘要](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/ss_tf12_1217_1349/partial.sha256)另存，用相同程序从首个缺项恢复。[第 2 次记录](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/checks/ss_tf12_resume2.log)。

N16p 作业 pt-00e4dpng 已成功，2×5090 Spot，三个相同起点各两个配置。每条 16777216 有效训练目标。验收总数 6/6。[原始](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/n16p/results/manifest.json) · [汇总](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/dev_n16/summary.csv) · [对照](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/dev_n16/contrasts.csv)。ph_checker 整体 4.38779，ph_edges 4.20355。后者减 ph_heads_gg 整体 +.00287［−.00460, .00914］，低频首见 −.00529［−.02194, .00793］，低频重复 +.10898［.07134, .15696］。分母分别为 1048576、168573、40901 个位置。少量随机种子下无充分替代理由。位置支线至此收口。


### 13:56 UTC　独立终端恢复旧复验

SS3 补完程序在第 1504 条再次收到退出码 143，已完成 1503 条，未检测出内存溢出。w361193_c0n1_unb_cuv_5 已到 448 步但缺少 final.pt 和 metrics.json，单独[保留缺件现场](/data/250010109/MoE_Router/experiments/1217_unet_moe/interruptions/ss_tf12_1217_1355/partial.sha256)。[第三次接续](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/checks/ss_tf12_resume3.log)换入独立终端，复核已验收的前缀，仅补剩余 417 项。


### SS3 确认结果　14:15 UTC

[最后 1920 条原始训练](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/ss_tf12/manifest.json) · [全部 5760 条训练与配对](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/ss3_confirm/family.csv) · [联合门槛](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/ss3_verdict/primary.csv) · [分母与保持](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/ss3_verdict/retention.csv) · [交互及敏感性](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/transfer/ss3_verdict/sensitivity.csv)。SS3 第三次完训接续的 1503+417 项已严格验收。对照 24 个独立家庭 × 4 同源兄弟 × 4 条件 × 15 模型。先在家内合并分子分母，再对 24 家等权。C+N+ 目标未见改写有 963 个任务搭配，每个 32 个位置，共 30816。个体汇总与家庭等权值分列。

**事前比较。** cap_cuv_5 该项 51.82%，合计 15931/30816。flat 5.60%、par_cuv_5 5.94%、mean_cuv_5 8.91%。相对 flat 提升 46.22 个百分点，95% 区间 38.90–53.32。相对 mean_cuv_5 提升 42.92 个百分点，95% 区间 35.61–49.92。六项主比较的双侧符号检验 Holm 校正值均约 7.15×10⁻⁷。相对 flat 和同速平行模型的 C×N 交互增量分别为 +45.89 和 +45.38 个百分点。8 个歧义配对从未在主结果中删除。已教搭配学习曲线五点准确率均值 95.64%，复习后已教 99.88%，flat 对应 58.05%、93.41%。候选最低预热 99.80%，原对后错 57/786048。mean_cuv_5 已教均值反略高（96.03%），serial_cap 零样本改写更高（62.04%）却有同一家庭四个起点仅 74.87%，且复习后已教只有 80.56%。不能说所有指标或所有模型均领先。候选训练步内 0.471 秒，flat 0.219 秒。

**冻结干预。** [父预测替换](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/r3_swap/summary.csv) · [重选](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/r3_routes/summary.csv) · [实际硬派发](/data/250010109/MoE_Router/experiments/1217_unet_moe/synthetic_structure/analysis/r3_real_hard/manifest.json)。仅在复习后可重放。候选本身 56.13%，改用匹配的父预测 56.42%，错误父预测 9.95%。说明上一级具体预测有用。与公共信息更新是否在 QK 内抵消长尾更新分属不同问题。[组会确认版](../../../../../daily_research_reports/1217/meeting_report/moe/index.html) · [桌面、手机与禁用脚本检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/deliver_confirm.log)。不据此添加输出端方案。


### 12 月 17 日　表征和训练统一接管

[当前共同问题与历次证据](representation_transfer.md) · [V5 分组、共享与路由](qk_interference.md)。当前主会话负责同步。A13p 原作业继续，额外滚动点临时保留，目标是增加同一留出集上的阶段比较。

### A13p 终点与 A13b 同设备对照　15:38 UTC

[A13p 回执](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/a13p/execution_certificate.json) · [原始配对](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/a13p_hist/paired.csv) · [全程训练轨迹](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/a13p_hist/curves.csv)。pt-d6c35ukx 四张 RTX 5090 已 SUCCEEDED，3816 个更新，10 亿有效下一词监督。3816 步最后 91392 个目标，NLL 3.666300。完整检查点、学习率、样本和掩码、事件、Adam、四份 RNG 及两份独立评估均通过。有效训练时间 15804.67 秒含保存及评估，更新吞吐 81652.6 词元/秒，峰值 17.631 GiB。每版总参数 507988992、名义激活约 281496576。估算前向 310916880 对 315047936 MAC/词元。两者实际用相同的前七层重算，局部注意力掩码可能没有跳过被挡位置。该结果属于全长双来源末层，不含 V5 新的增益和门。

|有效目标|模型|整体|高频|低频首见|低频重复|
|---|---|---:|---:|---:|---:|
|5 亿|历史 A0|4.11293|2.76500|8.38803|5.34705|
|5 亿|A13p|3.97377|2.71428|8.27104|4.15721|
|10 亿|历史 A0|3.77943|2.58975|7.75991|4.20526|
|10 亿|A13p|3.70574|2.56584|7.66076|3.60862|

10 亿时 A13p 减历史 A0 的配对差，整体 −.07369 [−.07579,−.07160]，首见 −.09915 [−.10476,−.09320]，重复 −.59664 [−.62291,−.57227]。1024 个 2048 词元段，分母 2097152、167779、68972。绝对差由 5 亿到 10 亿均收窄，重复和整体更明显。不能据两点推断更大规模的趋势。[滚动重测 1908、2500、3000](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/arp1/)与[3500](/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis/arp2/)。在 1908 步跨设备重测，6 个桶平均值最大偏差 <.000064。7.86261248 亿时三项均低于历史 10 亿，低频重复在 5 亿已经达到。没有假定训练曲线单调。9.17333248 亿到 10 亿的整体损失略升，保留。绝对值、插值同质量与实耗待同硬件 A0 同口径后区分。

A13p 成功并回传 DONE 后检查用户所有在途作业，[空资源检查](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/a13b/release/active.json)，提交 [A13b](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/a13b/acp_receipts/submit-um17-a13b-20261217T153403Z.json) pt-hm7q9o6v，四卡 RTX 5090 Reserved。相同作业脚本和训练配方，只切换到普通架构。已提交未记为训练。


## 1218　把独立 QK 路径带进已有逐层 MoE

[问题 12.15](../../problem_anchors/12_attention_update_allocation/subanchors/12_15_qk_interference_anchor.md)将[合成世界 Q12c](qk_interference.md)、[真实语言的更新迁移和单读](representation_transfer.md)以及[四路读取、分责和部署的同起点比较](v06_transfer.md)连在一起。切勿把 T4 的融合读取当作 Q12c 的独立预测，也不能把正确答案事后选路的上界当作推理结果。A13p 与同数据 A0 是旁证。


### 关闭 A13b 旁支　2026-12-18 北京时间 01:16

研究者明确授权立即停止 pt-hm7q9o6v。工作区 share 返回[成功停机](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/stop_a13b_20261217T1715.log)，经过 SUSPENDING 后为 [SUSPENDED](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/a13b/acp_receipts/states/stop_20261217T171616.json)，研究者该工作区无在途作业。4×5090 Reserved 释放。保留全量[训练日志](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/a13b/results/train/metrics.jsonl)到第 1333 步、349437952 tokens。第 1000 步、262144000 tokens 的[完整恢复检查点](/data/250010109/MoE_Router/experiments/1217_unet_moe/remote/a13b/results/train/checkpoints/step_00001000/)里，state.pt 及 4 份 RNG [大小和 SHA-256 一致](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/a13b_stop_hash.log)。日志末与可续训末不同。不得自动恢复。A13p 只作为额外成果保存，不再扩展同机型训练。后续 4 卡仅当 MoE 拆分有稳定候选时用于端到端验证。

