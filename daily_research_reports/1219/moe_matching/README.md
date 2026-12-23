# 历史匹配、首见学习和专家分发

[离线研究报告](index.html) · [预设与逐项实测](../../../research/small-model-moe/main/explore/1217_unet_moe/router_matching.md) · [架构起点 E48](../moe_router/index.html#e48) · [先前的 FFN 路由](../ffn_router/index.html) · [曲线复算代码](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e59_curves.py)

## 有额外首见监督的四起点验证 E53v

[实测学习曲线](e53/learning.svg) · [高清图](e53/learning.png) · [首见和复习](e53/first.svg) · [高清图](e53/first.png) · [同绝对损失时的确认步数](e53/quality.svg) · [高清图](e53/quality.png) · [完整曲线 CSV](e53/curve.csv) · [严格确认 CSV](e53/exact.csv)

每种方法均从 2842–45 四个独立起点继续学习同一 DCLM 数据流。所有模型都用同一批 1024 个留出文段。首见指低频目标没有在当前 256 词元窗口的可见前缀中出现。Native 是共享 QK 与逐层 Top-2。E48 读取相同词元的历史后继。E53 用表征计算后继权重。Detached 保留前向，将匹配表对词嵌入的反传切断。损失越低越好。

读确认图时，先选左边的原生或右边的 E48。列为该对照的更新步数。每格数字是 E53 同时达到这次对照的整体、常用、低频首见和低频重复质量后，保持到混训末的连续区间中第二次记录。深蓝表示比对照早。横线表示未确认。包含达到一次却没能保持或没有第二次机会的情况。三档重复使用模型与文段，12 格不能当作 12 次独立重复。与 E48 的单点优势未转成提前达标。

## 条件读取是怎么做的

[结构图](structure.svg) · [高清图](structure.png) · [计算实现](../../../Projects/small-model-moe/code/1217_unet_moe/v5/e53_match.py)

先看图上同一句话两次出现的 a serious。当前预测位置 t=149，可见历史截至 serious。旧的 serious 在 j=141，它的后继是 move。模型先做原来的因果 Attention，得到 A。同时用输入词向量和左邻的相似度算共享权重 P，允许把部分质量交给不读取选项。实位质量之和为 m。沿着这张表取出各历史下一位的 V，加权得 C。每层每头的门看当前层输入和左邻匹配度。读出为 A+α(C−mA)。α 在训练取 0.5 tanh，在部署取 0.25 tanh，正负均可学。FFN 仍用原生 Top-2。真实后继 budget 只用于算损失，不参与生成建议。图中偏移从 0 开始。

图中复习损失的单位写成 0.001 nat，以兼容不支持上标负号的浏览器。两套图的原始数值均按 nat 计。

## 常规训练的四起点验证 E59v

[实测学习曲线](e59/learning.svg) · [高清图](e59/learning.png) · [首见和复习](e59/first.svg) · [高清图](e59/first.png) · [同绝对损失时的确认步数](e59/quality.svg) · [高清图](e59/quality.png) · [完整曲线 CSV](e59/curve.csv) · [严格确认 CSV](e59/exact.csv)

同一批四个起点，换用未参与 E53v 调参的 DCLM 混训和复习段。每个起点测试同一批 2,048 个留出文段。全程保留逐层原生 Top-2。新增读取用共享的表征匹配代替 E48 的精确位置索引。相对原生，表征匹配有 10/12 格更早达到并维持原生四项绝对质量。相对 E48，0/12 格更早。四个起点公用文本，12 格由 4 个起点和 3 档门槛组成。每个方法均关闭额外首见监督，V 统一半速。表征匹配的复习首见增损比原生多 0.00567 nat。


## 5.08 亿参数逐层 MoE 与较长上下文

[实际续训曲线](e62/learning.svg) · [高清图](e62/learning.png) · [相同序列配对](e62/paired.svg) · [高清图](e62/paired.png) · [不同强度的独立语段复验](e62/strength.svg) · [高清图](e62/strength.png)

[训练曲线](e62/curve.csv) · [配对区间](e62/paired.csv) · [同质量判据](e62/quality.csv) · [验证新段](e62/holdout.csv) · [四个区段](e62/segments.csv) · [训练来源](e62/origins.json)

从共同 5 亿目标里程碑起，每臂新增 6,291,456 个有效训练目标。零步片段与独立语段的指标范围、分桶和直接证据见 [规模验证](index.html#scale)。独立片段的半强度与训练强度复用各自同一个检查点，只改变推理系数。已核验相对原生的短程末点收益，尚未验证相对 E48 的数据效率。

## QK 分数和 FFN 更新的控制

[同内核曲线](tables/e64joint/learning.csv) · [对原生](tables/e64joint/paired.csv) · [对同内核独立读取](tables/e64versus/paired.csv) · [对调整 Query](tables/e64inside/paired.csv) · [分数路径计算量](tables/e64price/phases.csv) · [对照计算量](tables/e64bprice/phases.csv)

[更新教师训练曲线](tables/e66joint/learning.csv) · [相对原生](tables/e66joint/paired.csv) · [与错配等条件对照](tables/e66contrast/paired.csv) · [真实分发变动](tables/e66x/routing.csv) · [只换门的预测](tables/e66x/summary.csv) · [训练开销](tables/e66price/phases.csv)

图中首见均为当前可见窗口内的低频未见目标。单起点开发和独立验证分开呈现。表格沿用原实验标识，模型名称、未过线结果、统计范围和复算入口在研究记录里。

## 分层学习动力学

[离线交互报告　同一类低频预测，哪些计算应一起学？](dynamics/index.html)　含十张可切换的实测面板、跨来源检验、查询干预、学习曲线与同质量成本。

[T3 目标未见子集更新矩阵](dynamics/triples.png) · [独立矢量图](dynamics/triples.svg) · [每模型和删块复算表](tables/transfer/e70_prior_subset.csv) · [T7 固定策略](tables/transfer/e70_prior_policies.csv) · [研究记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#overlap)。横列是受测类型，纵行是更新来源。图使用 own，即每个模型各自预训练未见的完整目标三联。旧来源含预训练已见文章。每格为目标损失降低乘以 1,000。

[六层真实写入的阶段变化](dynamics/phases.png) · [矢量图](dynamics/phases.svg) · [各层真实更新](tables/e71s/transfer.csv) · [配对差](tables/e71s/contrasts.csv) · [局部加总和整网](tables/e71s/locality.csv) · [一阶近似](tables/e71s/summary.csv) · [口径](tables/e71s/README.md)。仅第一词块划分，两种初始化。每点为写入实际 AdamW 相对同状态零梯度的平均净好处，正为受测章节降损。左图显示同一层从互助变为平均干扰，区间按固定来源的 6 个目标词汇块计算。右图每条横线以竖划为零，向左代表写入有害。切勿把端点的负均值推广为每个位置互斥。

[交换查询端和源端的两路分配](dynamics/qk_route.png) · [矢量图](dynamics/qk_route.svg) · [配对区间](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e76_pairs.csv) · [机制约定](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e76x)。图中 E76p 为恢复后运行 e76pr，相对事实模型，正值表示交换破坏性能。每个面板的横轴范围不同。

[一次 Q 更新与门分发的独立作用](dynamics/query_writes.png) · [矢量图](dynamics/query_writes.svg) · [分组与原始干预](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e78-out) · [区间全表](/data/250010109/MoE_Router/experiments/1217_unet_moe/checks/e78_stats.csv)。三列量尺独立，比较一批写入对另一批的损失降低。第 2 行固定总负载，末行提供答案标签同时改变了负载。

[前向门与权重更新的分配分开](dynamics/write_rule.png) · [矢量图](dynamics/write_rule.svg) · [E81 设计与判据](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e81)。第 5 层第 4 头，系数为示意，前向两支都在执行，底部只改变 Q 修正权重的训练梯度。

[全输入表加速](dynamics/e80all.png) · [SVG](dynamics/e80all.svg) · [仅低频行](dynamics/e80rare.png) · [SVG](dynamics/e80rare.svg) · [同质量与保持](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e80-out)。所有模型都采用半速 V，横轴为续训有效目标数。

[FFN、V 和 QK 跨文档互助分解](dynamics/transfer.png) · [SVG](dynamics/transfer.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e83a-out)。每格的条取三张面板均值。三张共用两组初始参数，不能按三次独立重复解释。

[同一低频监督下的四种架构](dynamics/credit.png) · [SVG](dynamics/credit.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e84)。同六层起点，DCLM 固定开发集。低频首见曲线接近，重复差异大。

[普通交叉熵下的四种架构](dynamics/baseline.png) · [SVG](dynamics/baseline.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e82)。和配套低频组内监督的四个图使用完全相同的坐标范围。

[更换学习来源后，第五层 QK 的偏好仍能跨初始化复现](dynamics/cross_sources.png) · [SVG](dynamics/cross_sources.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e88)。线段是十种互补划分的范围，点是中位数。来源不重叠，目标位置固定。

[已见答案在新语境中为何失分](dynamics/no_match.png) · [SVG](dynamics/no_match.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e91-out)。把损失分成四项，再核对没有历史搭配时关闭查询修正的代价。

[拆分更新方向还是加大步长](dynamics/step_direction.png) · [SVG](dynamics/step_direction.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e94-out)。第 5 和第 6 层的 FFN 写入。上图看与原模型的逐步差，下图区分频率与选词。

[更新对齐后，查询门改善了什么](dynamics/update_control.png) · [SVG](dynamics/update_control.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e97-out)。原生、E48、E59 均获得同一更新，首见收益重估。

[文章内首见和训练文档曝光](dynamics/document_exposure.png) · [SVG](dynamics/document_exposure.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e96-out)。把同一预测放在二词元和三词元窗口中比较。

[先共享和从头拆的训练曲线](dynamics/stage_fork.png) · [SVG](dynamics/stage_fork.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e99-out)。相同 512 篇上的四项绝对损失，晚拆从第 1,536 步开始。

[分组是否改变冲突发生的时机](dynamics/matched_windows.png) · [SVG](dynamics/matched_windows.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e100m-out)。两个起点，每窗取不同的已训练文章。横轴是已更新步数。

[两条真实训练轨迹的差值与分头决策](dynamics/stage_delta.png) · [SVG](dynamics/stage_delta.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e101a-out)。每一个点取相同开发集，负值有利于动态分化。

[同一条绑定换问法的学习与保持](dynamics/binding.png) · [SVG](dynamics/binding.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e102-out)。E102 每个项目 8 次跨文档曝光。右图放大改写，纵轴为正确词的相对优势。

[互换模型参数后，哪部分仍支持低曝光事实预测](dynamics/where_signal.png) · [SVG](dynamics/where_signal.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e106-out)。横轴单位为 0.001 nat，两图刻度不同。

[短时补偿掩盖了旧写入的损失](dynamics/retention.png) · [SVG](dynamics/retention.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e109-out)。对照同问句的四种参数移植，右侧按替换顺序取平均。

[相似的遗忘曲线与不同的恢复手段](dynamics/retention_training.png) · [SVG](dynamics/retention_training.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e108z-out)。左右对照普通、高频、等量随机与关闭语言损失。

[一次写入先放大再减弱](dynamics/one_write.png) · [SVG](dynamics/one_write.svg) · [对应记录](../../../research/small-model-moe/main/explore/1217_unet_moe/functional_dynamics.md#e110mixed)。从首次写入到 2,048 步，分开比较原句绑定和答对带来的实际收益。
