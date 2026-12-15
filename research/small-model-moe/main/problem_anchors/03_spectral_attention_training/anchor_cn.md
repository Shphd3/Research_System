# 相关推理组合共享注意力参数，能否提高长尾学习效率？
研究者于 12 月 1 日将训练比较列为主线。11 月 30 日讨论的目标是让相关组合更新同一组参数，让无关组合分开。先在预训练模型的一个中间层检验，再考察激活能否辨认共享计算。此前冻结前向的读出和补丁工作提供诊断材料。
 
两跳查表任务每题重新抽取事实。高频组合和低频组合可共享终点到答案的置换，词面相近的组合也可使用不同置换。若共享真实置换的低频组在相同容量、相同样本顺序下比随机分组更早学会，并对改动关键表项有选择性反应，支持按计算分配更新。竞争解释包括答案提示、仅改变读出、增加容量、改造后恢复基线与随机拆分本身。
 
推理步骤的几何和注意力图仅用于解释训练结果。团队已有秩一底座的预训练另行比较，依赖其真实实现。[讨论原文](../../../../../Projects/small-model-moe/research/sources/meetings/1130-小模型讨论4-attention拆分-完整转写稿.md) · [执行方案](../../experiments/03_spectral_attention_training/E01_two_hop_training/protocol.md) · [实验日志](../../explore/1201_spectral_training/log.md)

[12 月 1 日训练结果](../../experiments/03_spectral_attention_training/E01_two_hop_training/summary_cn.md) · [执行与复核](../../experiments/03_spectral_attention_training/E01_two_hop_training/detailed_cn.md)

[第二轮查表课程、长程特征与路由协议](../../experiments/03_spectral_attention_training/E02_twohop_sae_routing/protocol.md) · [第二轮执行日志](../../explore/1201_spectral_training/log.md#e02)。新增比较检验查表达标后 Q/V 相对读出的收益，以及答案前特征能否比同负载随机取得更好的长尾学习效果。

12 月 2 日，研究者将分族操作改为不同的实体两跳检索路径，要求比较共享 KV 中的根/叶 Q/O 与末层读出、共享适配以及同负载随机，并追踪早期谱变化与长尾进展。[E03 协议](../../experiments/03_spectral_attention_training/E03_entity_routing/protocol.md) · [E03 问题日志](../../explore/1202_entity_routing/log.md)

实体任务的两种规模已完成。共同课程后的 0.6B 在三个距离上均显示中间层真族 Q/O 的关键编辑双对率高于真族末层读出，真实分组相对同负载随机的额外收益仍待判定。微型模型达到稀有准确率 70% 的次数为 0/30。[E03 结论](../../experiments/03_spectral_attention_training/E03_entity_routing/summary_cn.md) · [各轨证据](../../experiments/03_spectral_attention_training/E03_entity_routing/detailed_cn.md)

12 月 2 日，基于已会查表的 0.6B 中间层共享 Q/O 建立 E04，验证加入通用文本训练后的检索和语言保持。[E04 协议](../../experiments/03_spectral_attention_training/E04_qo_training/protocol.md) · [E04 日志](../../explore/1202_qo_training/log.md)

12 月 2 日，研究者授权在冲突代码问法和原实体两条轨道上检验达到 75% 稀有关键编辑双对所需的样本量，要求 Qwen 起点 20%–45%、Wiki 损失预算 +0.05 nat，并用自产第一跳的微型模型追踪共享缓存。竞争解释是共享 Q/O 足以学习真实检索，动态负载本身未必产生有用的分工。[E04 数据效率协议](../../experiments/03_spectral_attention_training/E04_efficiency/protocol.md) · [运行日志](../../explore/1203_e04_efficiency/log.md)

12 月 2 日，研究者授权将动态共同分量和残差 Q/O 专家置于八层 A0 的 L2–L5，以四项串行门禁验证并启动一次预训练。[E05 协议](../../experiments/03_spectral_attention_training/E05_a0_mid_split/protocol.md) · [执行日志](../../explore/1202_a0_mid_split/log.md)


### E04 合成冲突检索的留出结果

完成固定权重在四人反事实面板的迁移确认。[正式判决](../../experiments/03_spectral_attention_training/E04_efficiency/summary_cn.md) · [完整过程](../../explore/1203_e04_efficiency/log.md)

2026-12-03，研究者将有组织地增加专家、从 attention 编码阶段拆分、YOCO 共享缓存和共有通路学习速度列为真实语料对照目标。已授权四卡 H100 Reserved，研究状态由结果与研究者判定。[E06 协议](../../experiments/03_spectral_attention_training/E06_encoder_split/protocol.md) · [E06 日志](../../explore/1203_attention_encoder_split/log.md)。

E06 已得到总体与尾部同质量门槛、独立长程复验和配对头尾梯度干预。跨层共享 K/V 和提前拆查询的作用各自有对照。[结果](../../experiments/03_spectral_attention_training/E06_encoder_split/summary_cn.md) · [执行及开放问题](../../explore/1203_attention_encoder_split/log.md)

2026-12-04，按研究者补充的 attention 升维与分簇 softmax 直觉，在两代千问实际 Q/K 投影之前重测独立、条件秩及 Zipf 并直接核验 common 分量对打分的作用。[扩样协议和执行](../../explore/1204_attention_cluster_hypothesis/log.md)

该轮在 16,384 篇独立留出中复现了低维 SAE 簇，同时测得明显的跨组命中依赖。Zipf 在自然组命中率下输给指数与逐组实测，严格能量阈值可改变二者排序。分簇 softmax 的冻结打分代理在两代方向不同。结果约束下一轮 attention 训练对照对 common 的处理、组调用预算与尾部覆盖。研究者裁定开放。[主假设结果](../../explore/1204_attention_cluster_hypothesis/summary_cn.md) · [执行复核](../../explore/1204_attention_cluster_hypothesis/detailed_cn.md)

[能量口径、组间依赖及冻结注意力补测](../../explore/1204_attention_cluster_hypothesis/log.md#dominant-energy-supplement)

[官方 Qwen-Scope L14 残差 32K SAE 的独立复测](../../explore/1204_qwen35_l14_qwenscope_clusters/log.md#preregistered)。

官方 L14 SAE 复测发现条件低秩在残差和 Q/K 投影中均成立。能量口径的激活独立与 Zipf 拟合未通过。冻结打分的跨簇项和同簇项量级接近，Common 对稀有重复上下文检索有可测作用，提供了保留交互项与 Common 通路的证据。[项目摘要](../../explore/1204_qwen35_l14_qwenscope_clusters/summary_cn.md)

<a id="decoder-direction-rank-evidence"></a>

字典方向的低维性与真实文本重构的低维性分别测量。新增的 decoder 实验以 feature 为样本，逐簇匹配容量、频率及能量，检验额外压缩。详见[补测记录](../../explore/1204_qwen35_l14_qwenscope_clusters/log.md#decoder-direction-rank)。

官方 L14 字典的每个 8 簇都有超过 2,048 个 feature。达到 90% decoder 能量所需维数为 657–970，较同容量、同频率和同激活能量构成的乱组逐簇减少 10.9%（中位）。设计很窄的分簇通路仍需依据真实 token 的条件压缩及任务保真度来定宽，而字典方向谱给出等权保留特征时的参照。[逐簇数据](../../explore/1204_qwen35_l14_qwenscope_clusters/decoder_rank/decoder_rank_by_group.csv)

<a id="token-domain-affinity"></a>

为判断簇能否对应可复用的长尾读取场景，在冻结留出上比较高低频簇按领域和词元类型的命中偏好，再匹配同词元、位置和来源以检查上下文作用。[补测记录](../../explore/1204_qwen35_l14_qwenscope_clusters/log.md#token-domain-affinity)。

冻结留出上既见常见词元与格式驱动的尾簇，也见词元匹配后仍保留的语域偏好。部分语域偏好可追到网页模板。对低频读取路径的设计判断应比较超出 token-ID 基线的上下文收益。[领域与词元分析](../../explore/1204_qwen35_l14_qwenscope_clusters/token_domain/readout_cn.md)

<a id="ntp-context-pairs"></a>

固定同一词元并改变自然语言里的关系绑定，比较 L14 簇向量、预测答案和交换分量的作用。[问题与执行记录](../../explore/1204_qwen35_l14_qwenscope_clusters/log.md#ntp-context-pairs)。

首轮自然语言手工配对中，两个前文证据位置的 L14 干预作用明显高于查询位置，Common 承担可测的候选预测信息。当前配对仍允许词元身份解释，需在相同证据词位上继续区分关系绑定。[真实激活实例与全部对照](../../explore/1204_qwen35_l14_qwenscope_clusters/ntp_context/readout_cn.md)

<a id="ntp-fixed-names"></a>

关系控制继续固定候选名称与证据位置，只交换职责线索。通过同名证据位置的残差分量干预区别词元身份与上下文角色。[实验日志](../../explore/1204_qwen35_l14_qwenscope_clusters/log.md#ntp-fixed-names)

固定候选名字后，成功求解的手工句对中，交换查询残差更能传递选择。32 簇 R7 的效应集中于与提及顺序关联的词位激活，改变分簇粒度后相关 feature 分进不同频率档。频率档可提供先验，语义角色需要同词元反事实和输出干预核验。[逐句与结果](../../explore/1204_qwen35_l14_qwenscope_clusters/ntp_fixed_names/readout_cn.md)

<a id="common-pair-margin-fit"></a>

对冻结 L15 的稀有重复上下文，用同一查询下证据与竞争位置的三个 Common 分差拟合带符号扰动，并按文档留出检验正负翻转预测。[配对拟合日志](../../explore/1204_qwen35_l14_qwenscope_clusters/log.md#common-pair-margin-fit)

## 2026-12-12 · 相关证据

[A17 的跨任务复核](../../../../from-attention-to-search/main/explore/1209_a17_operation_routing/log.md#跨任务复核)指出，比较规则共享前还要区分选中输入与应用规则。该联系为 AI 解释，两项实验的收益不合并。
