# 长尾知识该分开什么？中层与末层的组会汇报

## 一分钟口播

为了帮模型学好长尾知识，我们先问，分开哪些成分才有用？去掉通用和学科特征，量子力学与抽象代数的重叠在中层降了约一半，末层降了约九成。两层里，去掉一起波动的八个特征，都比随机删除更能压低细节方向上的干扰。到了答题，区别就出来了。去掉偏好其他领域的特征，35B 在同样的 64 道量子题上，中层仍答对 36 道，末层从 36 道升到 43 道。下一步，我建议用真实长尾题来决定哪些成分值得分开。

## 导师问的“还混不混”，怎样回答

11 月 23 日组会以量子力学和抽象代数为例，问的是分开上层之后，两者是否仍完全混在一起，以至于需要同一种变换。我们测出两者仍共享一些变化方向，同时保留可重复的领域差异。比较同一领域的两批论文摘要，剩余的跨域重叠相当于同域重叠的约四分之三（中层），在末层约为一半。某个任务该用哪种变换，还要看分开以后是否更容易答对。[组会原话，11 分 38 秒](</root/.codex/attachments/6b08aba3-415b-4760-94eb-1458d5d6da4e/智能纪要：1123-小模型训练 1 2026年11月23日.md:92>)

| 我们回答了什么 | 用什么量 | 中层与末层各看到什么 |
|---|---|---|
| 两个领域是否沿相同方向变化？ | 在完整隐藏向量上算两领域的归一化平方重叠。扣除标签定义的通用、学科特征，另与同样删除数量和能量的随机对照比较。 | 量子力学与抽象代数相对各自原始值，中层降 43%–58%，末层降 89%–96%。在这对领域上，降幅明确超过随机的有中层 2/6 组、末层 6/6 组。每组对应一个模型和一种语料。 |
| 保护一个细节特征时，哪些其他特征会干扰它？ | 保留它自己的分量，测其他成分沿它方向的总波动。用按共同波动选出的八个特征与等能量随机删除比较信干比。 | 三模型、两套语料的六组中，相对随机的信干比中层为 1.14–1.25 倍，末层为 1.30–1.46 倍。共同波动的伙伴在两层都值得关注。 |
| 压低目标方向上的干扰，模型就能答对吗？ | 让模型在“乘法／求导”之间直接选择，对同一批 32 对题比较答对数与正确答案的对数损失。 | 按量子特征合并选出的八个伙伴，没有带来稳定的答题改善。按问答语料圈出偏好其他领域的特征并删除，中层 9B 从 33/64 到 32/64，35B 保持 36/64。末层 9B 从 33/64 到 38/64，35B 从 36/64 到 43/64。2B 两层均为 32/64。 |

![Middle and final block comparisons](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/meeting_1125/middle_last_comparison/middle_final_for_meeting.png)

图 A 用同一来源的论文摘要，将跨域重叠与同域两批文档的重叠比较，1 表示两者一样大。图 B 用同一来源测目标方向，1 表示与等能量随机去除一样有效。图 C 用两层都有的问答语料划分特征，在同一批量子题上读模型自己的答案。图 C 在最后一个输入词元做干预，再让模型完成剩余计算并直接选答案。图中线段为按独立文档或题对重抽的 95% 区间。

*A–B use arXiv abstracts. C uses Stack Exchange feature assignments on 32 held-out quantum operator pairs (64 answers). Bars show 95% document- or prompt-pair-bootstrap intervals.* [矢量 PDF](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/meeting_1125/middle_last_comparison/middle_final_for_meeting.pdf) · [绘图数值](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/meeting_1125/middle_last_comparison/figure_values.csv)

## 和 V5 对上了哪一步

**去上层看重叠，对应 A1、A2 背后关于共享与分工的设想。** “通用”指四个领域都常出现，“学科”指同一学科两个领域都常出现、相对另一学科更集中。名单由独立建图文档的外部领域标签确定。用同一份名单减去 SAE 解码贡献，保留未重建部分。我们看到上层承担了部分跨域共享，细节仍可以跨域出现。对此可把 A2 的唯一归属放宽为“各领域使用同一特征的程度可以不同”。A1 的树形路径、A2 的专家归属都没有直接观测。两层每个词约 50 个活跃特征中，有单域偏好的平均数在六组里均上升，由中层的 2.3–5.3 个到末层的 4.6–7.5 个；这是按文档标签数特征。A3 的等活跃另看路径内计数，例如 9B 末层问答的通用、本学科、本领域每词约为 11.7、2.1、3.6 个。[V5 §3–4](</root/.codex/attachments/f4dc484b-13bb-4d7e-839f-0001d060ca22/树形混合专家与稠密层_v5_中文全译.md:59>) · [跨层组成](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/last_layer/middle_last_descriptive.csv) · [路径内计数](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/last_layer/on_path_activity.csv)

两领域的量是 V5 §4 平均重叠的跨域版本。令 \(\Sigma_Q\)、\(\Sigma_A\) 为同一位置上、各自领域内去均值后的隐藏向量协方差，两领域使用相同变化方向且在这些方向上的波动越集中，下式越大。取两边为同一分布时，它是 V5 有效容量的倒数。本次的跨域比较回答共享几何，定理 1 讨论保持特征强度、作正交放置时的容量相等。

\[
\mathcal I_{QA}=\frac{\operatorname{tr}(\Sigma_Q\Sigma_A)}
{\operatorname{tr}(\Sigma_Q)\operatorname{tr}(\Sigma_A)}.
\]

**去共变伙伴看干扰，对应 §5 和定理 2 的机制。** V5 先将其他特征沿目标方向投影，再把各自的投影方差相加。A5 在定理 2 中用独立随机方向近似平均平方夹角余弦为 \(1/D\)。实际数据还需要一项，两个特征一起把目标读数推向同一侧时，它们合起来造成的波动会更大。记 \(a_g\) 为包含解码列长度的激活幅度，\(c_g=u_f^\top u_g\) 为与目标方向的余弦。对目标以外的特征求和有

\[
\operatorname{Var}\!\left(\sum_{g\ne f}c_g a_g\right)
=\sum_{g\ne f}c_g^2\operatorname{Var}(a_g)
+2\sum_{\substack{g<h\\g,h\ne f}}c_gc_h\operatorname{Cov}(a_g,a_h).
\]

本轮同时计入 SAE 未重建部分沿目标方向的波动和交叉项。保护目标自己的分量，其信号方差按构造保持不变，信干比的差异来自干扰。结果支持“选择谁与目标共用空间会改变它受到的干扰”。A5 讲方向怎样排列，协方差项讲激活怎样一起变化；分别测两项，才能推断真实干扰。实验没有比较相同特征在两个理想架构中的学习速度，V5 的示例倍数仍取决于其理论条件。[V5 §5](</root/.codex/attachments/f4dc484b-13bb-4d7e-839f-0001d060ca22/树形混合专家与稠密层_v5_中文全译.md:139>) · [中层信干比](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/three_models/sir_intervals.csv) · [末层信干比](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/last_layer/last_layer_sir_intervals.csv)

## 下次做哪一个比较

**AI 建议**　保留通用成分，让细节分支优先隔离会把正确答案推向错误答案的成分。选一组自然出现、带独立频率标注的长尾题，在建图集上分别按“目标特征受到的干扰”和“正确词相对干扰词少了多少分”选特征名单，在留出题上以同样的删除能量比较正确答案损失，并与本次按领域划分的名单对照。若答案导向的选择跨表述仍胜出，就把它作为分流依据；若优势只出现在这套量子题，就把它保留为一项任务的现象。当前目标是建图时较常见的单域偏好特征，训练收益留给真正的长尾学习实验判断。

## 备查

- 三个冻结模型分别比较 2B L11/L23、9B L15/L31、35B-A3B L19/L39，均为带残差的块输出。末层取最终 RMSNorm 之前。中、末层采用各自配套的 Top-50 SAE，比较的是同一规则下的效果。每域每面板 32 篇独立测试文档，固定位置 24、32、40、48。[中层配置](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/three_models/config.json) · [末层配置](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/last_layer/config.json)
- 本次直接从两层的冻结向量复算全维重叠，各层点估计对各自原始值算降幅。不把旧的秩 16 覆盖率混入。等能量随机删除逐位置匹配活跃数与隐藏空间移除量，使用种子 1125 的独立 CPU 随机抽样。四个跨学科配对合计，中层 5/6 组、末层 6/6 组的去上层结果优于随机；前表的 2/6 和 6/6 专指量子力学与抽象代数。[中层全维表](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/meeting_1125/middle_last_comparison/middle_full_overlap.csv) · [末层全维表](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/meeting_1125/middle_last_comparison/final_full_overlap.csv)
- 同域参照把每域的 32 篇随机分为不相交的两半，比较同域前后两半的重叠。两个领域的同域重叠取几何平均，作为跨域重叠的分母。四个位置及 32 种划分取均值，同一篇在所有划分与位置沿用同一重抽权重。两来源的六组点估计，去上层后中层为 0.74–0.77，末层为 0.42–0.62；分别有 5/6、4/6 组的 95% 区间整体低于 1。末层论文摘要三个模型均低于 1。这个比值衡量变化方向的相似程度。[同域与跨域原表](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/meeting_1125/middle_last_comparison/within_vs_across.csv)
- 单特征干扰测试给每个目标分别选八个伙伴；原生答题使用多个量子目标合并后选出的八个伙伴。论文名单在三个模型的答案位置均未命中；问答名单有实际命中，答题收益仍未稳定优于随机。对于去其他领域的干预，两层在同题、同问答名单规则下比较。相对各层等能量随机，末层比中层进一步降低 NLL，9B 为 0.602 nat，95% 区间 [0.344, 0.918]，35B 为 0.249 nat [0.140, 0.368]，2B 的区间跨零。[逐题配对重算](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/meeting_1125/middle_last_comparison/paired_answers.csv) · [答案位置命中](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/last_layer/answer_intervention_support.csv)

## 11 月 25 日补充 · 35B 多答对的题来自哪里

原始模型在同一批 64 道均衡二选一题上选了 60 次乘法。根据问答／论文摘要确定的外域特征名单，均在 64 个答案位置实际命中。去外域后乘法正确数始终是 32/32，求导由 4/32 升为 11/32 或 14/32。把同一背景下两道题按“乘法减求导”的分差排序，干预前后都排对 25/32 对。

为区分整体偏好和逐题辨别，另取 8 个独立校准背景、64 个前缀，按名单求去除前后“乘法减求导”分差的平均改变量。把这个固定值加在每道测试题的原始分差上，问答名单得 51/64，论文名单得 49/64，分别覆盖了实际去除救回的全部 7 道及 10 道题。实际干预为 43/64、46/64。测试答案未参与固定值的估计。末层头回放的逐题原始、编辑后分差与存档完全一致。这项收益可以用减弱乘法偏好解释。真正分辨算符的收益应看同一背景下翻转算符时，模型是否更能跟着改变选择。[逐题分差](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/meeting_1125/middle_last_comparison/answer_bias_check.csv) · [复算脚本](/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/meeting_1125/middle_last_comparison/check_answer_bias.py)
