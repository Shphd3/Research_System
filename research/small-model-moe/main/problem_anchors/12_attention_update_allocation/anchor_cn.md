# 12 同一条线索需要不同答案时，Attention 的哪一部分应独立更新

[12.15　按预测功能拆分 QK，能否保住长尾更新](subanchors/12_15_qk_interference_anchor.md) · [V5 的检验](../../explore/1217_unet_moe/qk_interference.md)

[12.14　U-Net 内部的条件化 Attention 与 MoE](subanchors/12_14_unet_moe_anchor.md) · [公共知识迁移与保持](../../explore/1217_unet_moe/log.md)

[12.13　可学习公共预测与长尾专家](subanchors/12_13_causal_experts_anchor.md) · [自然语言验证](../../explore/1216_causal_experts/log.md)

[12.12　Router 从随机起点发现预测分工](subanchors/12_12_learned_router_anchor.md) · [预测与运行](../../explore/1216_learned_router/log.md)

[12.11　子专家能否学会多处共用的预测改法](subanchors/12_11_function_moe_anchor.md) · [运行与反例](../../explore/1216_function_moe/log.md)

[12.10　读过电影介绍后能否闭卷记住导演](subanchors/12_10_fact_acquisition_anchor.md) · [E10 冻结方案](../../experiments/12_attention_update_allocation/E10_fact_acquisition/protocol.md) · [开发起点与停止原因](../../experiments/12_attention_update_allocation/E10_fact_acquisition/summary.md) · [实验日志](../../explore/1216_fact_acquisition/log.md)

[12.09　只改变旧句的反向写入](subanchors/12_09_regular_write_anchor.md) · [E09 协议](../../experiments/12_attention_update_allocation/E09_regular_write/protocol.md)

[12.08　只按前缀分配注意力写入](subanchors/12_08_prefix_only_anchor.md) · [E08 协议](../../experiments/12_attention_update_allocation/E08_prefix_only/protocol.md)

[12.07　延长观察期与同起点重排](subanchors/12_07_replay_horizon_anchor.md) · [E07 协议](../../experiments/12_attention_update_allocation/E07_replay_horizon/protocol.md)

[12.06　从历史文本识别例外后怎样分配 O 更新](subanchors/12_06_online_updates_anchor.md) · [E06 协议](../../experiments/12_attention_update_allocation/E06_online_updates/protocol.md)

[12.05　同时学会例外和常规](subanchors/12_05_condition_updates_anchor.md) · [E05 顺序与定向分离](../../experiments/12_attention_update_allocation/E05_condition_updates/protocol.md) · [12 月 16 日记录](../../explore/1216_condition_loop/log.md)

**当前要决定什么**　普通规则会不会让模型多见几次例外才能学会？若会，只隔开部分 Attention 更新能否把这些次数省回来？

| 研究环节 | 子问题 | 证据或拟议比较 |
|---|---|---|
| 已有线索 | [12.02 单头干扰](subanchors/12_02_single_head_anchor.md) | [E02 保持与单步变化](../../experiments/12_attention_update_allocation/E02_single_head/summary.md) |
| 阶段一 | [12.03 习得是否延迟](subanchors/12_03_acquisition_anchor.md) | [E03 只改变两次曝光之间的内容](../../experiments/12_attention_update_allocation/E03_acquisition/protocol.md) |
| 阶段二 | [12.04 哪部分值得隔离](subanchors/12_04_selective_updates_anchor.md) | [E04 单独拆 O 的 X 或 K 的 H](../../experiments/12_attention_update_allocation/E04_selective_updates/protocol.md) |

[E03 开发结果](../../experiments/12_attention_update_allocation/E03_acquisition/summary.md)显示三档步长都没有同时保住常规质量和习得分辨率。换职业组能答对例外，却会把同一职业其他镇的答案也改掉。见[执行日志](../../explore/1215_tail_acquisition/log.md)。E03 确认与 E04 均未开启。子问题原文保留冻结时状态。下一项判断是怎样同时考察新旧答案。

[执行日志](../../explore/1215_attention_update_allocation/log.md) · [E01 实验方案](../../experiments/12_attention_update_allocation/E01_attention_update/protocol.md) · [相邻问题 08](../08_common_tail_attention_overlap/anchor_cn.md) · [路由问题 11](../11_compositional_routing/anchor_cn.md)

## 1. Problem Definition

甲镇的木工通常领锤子。乙镇的木工要凭锤子换药。两处都得认出职业和工具。乙镇少量例外，能否借用这两步，再单独学习最后的变化？

研究者要提高长尾知识的数据效率，并保护全体预测。决策是让共享参数与条件专家如何分担 Q、K、V、O 的更新。先固定读写位置和路由，比较同一项更新的归属。再让模型从预训练文本学习这个决定。组会的嵌套直觉是待检验假设。研究者委托 AI 选择这轮实现与判据，科学取舍仍由研究者判断。

## 2. Physical Priors

1. 同一位置能同时利用常见线索和罕见规则。低频组合可以只包含常用词。训练中见过几次“木工”与见过几次“乙镇木工换药”是两个计数。
2. 共享同一更新，会把对一个例子的改变传播给其他例子。传播可能有益，也可能有害。专家只在路由有差别时才可能选择性地改变这种传播。
3. 读错证据和把证据用错，会产生同样的错误答案。要看证据分差、传回内容和最终答案在哪一步改变。K、V 在写缓存时只能看当时的前缀。

## 3. Falsifiable Hypotheses

**H1**　常用方向容易积累能量。若剔除少数特大响应、均值或边界后，频率与能量排序分离，高能量就不能替代高频。即使两者重合，仍须检验有益迁移。

**H2**　当不同情境依赖同一输入却需要不同写入，独立学习这部分映射能减少旧知识损伤。若等实际步长后优势消失，先保留步长解释。若跨情境本来就在相互帮助，拆开可能更慢。

**H3**　下一批文本能教模型控制这部分更新。若信号接近零、一直压到同一个端点，或不及开发集选出的固定比例，就没有采用动态分配的证据。

## 4. Mathematical Model

以一个预测位置为例。线性层输入为 $x$，输出为 $Wx$，$W$ 有 $m$ 行、$n$ 列。记进入输出的反传误差为 $\delta$。路由只看已见前缀。选中的权重 $p_e$ 非负且合计为 1。所有路径共享 $W$，专家另有增量 $D_e$。前向为

$$
y=Wx+\sum_e p_eD_ex .
$$

以有效预测词元数 $N$ 为分母。全词表下一词元负对数似然为 $L$。固定当前选择后，专家梯度 $G_e=\sum_t p_{te}\delta_t x_t^\top/N$。这里 $\delta_t$ 来自各目标损失的和。若损失已取均值，就不再除以 $N$。共享层梯度为 $\sum_e G_e$。上游位置可能收到后面多个词的反传。

从起点 $W$ 的同一组成对奇异方向 $(u_i,v_i)$ 选 $r$ 对。输入投影 $P_i=VV^\top$，输出投影 $P_o=UU^\top$。对每个 $a_i=x^\top v_i$，以下四个问题有不同答案。

| 代号 | 问的是什么 | 选法 | 不能推出 |
|---|---|---|---|
| F | 很多位置用得到吗 | 发现集中 $\Pr(\lvert a_i\rvert>\tau)$，同层同块共用阈值 | 高频词必然依赖它 |
| E | 整体活动有多大 | $\mathbb E a_i^2$，另算去均值方差 | 很多文档都用到它 |
| S | 权重最能放大哪些输入 | $W$ 的奇异值从大到小 | 真实输入或任务会使用它 |
| T | 此处学一步，别处也受益吗 | 不重叠组的方向导数 $d_{gi}=u_i^\top G_g v_i$，按异组对的平均 $d_{gi}d_{hi}$ 排序，另查同号率和小步实测 | 整网长期都应共享 |

E 等于命中率乘以命中时平均平方，加上未命中率乘以未命中时平均平方。T 的依据是沿 $-d_{gi}u_iv_i^\top$ 走一步，组 $h$ 的损失下降一阶项为 $\eta d_{gi}d_{hi}$。若曲率大或任务变化，需重测。四种参照都只是候选，补空间也不能直接命名为长尾知识。

把每个梯度分成正交的三份。

$$
H_e=P_oG_e,\qquad X_e=(I-P_o)G_eP_i,\qquad Z_e=(I-P_o)G_e(I-P_i).
$$

$H_e$ 写到候选公共输出。$X_e$ 借公共输入写到其他输出。$Z_e$ 两侧都在补空间。展开括号得到 $H_e+X_e+Z_e=G_e$。三份之间至少一侧正交，故平方范数相加。把 $H$ 给共享层，$Z$ 给专家。只改 $X$ 的归属。

$$
\Delta W=-\eta\sum_e[H_e+(1-\alpha)X_e],\qquad
\Delta D_e=-\eta[Z_e+\alpha X_e].
$$

$\alpha=0$ 对应 [SD-MoE 第 3 节](https://proceedings.mlr.press/v306/huang26i.html) 式 9–10 的分派形式。论文对象是前馈专家。本轮把分派迁至 Attention，起点相同，固定基底。$\alpha=1$ 让不同专家学不同的线索到输出的映射。两端都保留公共输入。

取一个来源位置和一个接收位置。若固定路由、输入与基底，用无动量 SGD，来源的 $X$ 对接收位置的写入系数相对完全共享变成

$$
1-\alpha+\alpha\sum_e p_e^{\rm source}p_e^{\rm receiver}.
$$

这是把两个参数增量代回接收位置前向得到的。两处各以一半权重访问同一对专家，系数也会降到一半。两处访问不同专家时，系数可以降至零。仅从损伤变小，分不清选择性保护和整体缩步。

## 5. Computational Realization

| 部位 | 输入、输出与分割 | 验证目标与理由 |
|---|---|---|
| Q | 当前位置归一化残差进入 q_proj，输出在头归一化与旋转前分解 | 改查询后重算正确和干扰证据分差。检验主动找错了什么 |
| K | 证据当时的残差进入 k_proj，分解原生键投影，保留查询组 | 改缓存键后重算后续查询。检验线索是否容易被找到 |
| V | 同步输入进入 v_proj，分解原生值投影 | 固定同层注意力概率看传回内容和答案。检验找对后带回什么 |
| O | 聚合并拼头后的 $c$ 进入 o_proj，拆到残差写回之前 | 固定同一层 $c$，重算下游与答案。检验同一线索该怎样写回 |

每个单元都做 F、E、S、T 和同秩随机。Q、K、V 输入相同，权重基底不同。O 的输入与历史 O 输出主成分分开记录。跨层不枚举专家组合。

可学习版先给每个受测块一个 $\alpha$。只用后续训练文本的损失。两份增量给定后，单步导数为 $\langle\nabla L_{\rm next},\Delta_1-\Delta_0\rangle$。不沿全部训练历史反传。与 Router 的当前样本选择分开学。部署候选须保留因果缓存和常数次选路。若只实现低秩 $X$，需另报与完整三项的差距。

## 6. Minimal Falsification Tests

先用固定模型做同一句下一词预测。核对排名、实际移除或微扰的影响和异组收益。再用相同数据做写入、公共更新和保持。若只缩小共享学习率就能复现，停止为结构增益辩护。最后在受控自然语言上比较 Dense、随机、普通学习路由、固定和自学分配。用独立文本短训复核能否迁移。

## 7. Current Evidence

[旧频率表](../../explore/1208_token_frequency_pca/readout_cn.md) 支持不同方向的激活频率存在差异。[问答 E06](../../experiments/08_common_tail_attention_overlap/E06_public_replay/summary.md) 观察到其他关系平均有益。[E07](../../experiments/08_common_tail_attention_overlap/E07_natural_bridge/summary.md) 的早期步长追回了部分差距。[E09](../../experiments/08_common_tail_attention_overlap/E09_native_cards/summary.md) 提示后续更新会冲淡写入。它们都没有直接随机化 $X$ 的归属。新证据由 [E01](../../explore/1215_attention_update_allocation/log.md) 维护。

## 8. Claim Boundary And Next Decision

保留某种分工至少需要等更新量下的收益，强基线与独立样本不反转，且没有不可接受的旧知识损伤。一次更新只能回答局部问题。小模型受控收益不能推出真实 1B 模型数据效率。优先保留能在因果单步解码中实际运行的最简单选择。
