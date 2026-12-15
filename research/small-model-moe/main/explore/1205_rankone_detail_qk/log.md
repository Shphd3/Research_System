# RankOne 细节 Q/K 执行日志

[研究问题](../../problem_anchors/04_independent_qk/anchor_cn.md) · [协议](protocol_cn.md)

2026-12-04 UTC。研究者授权正式一条四 H100 Reserved 作业，目标精确 50B 有效预测词元，监督至首轮完整冻结 EVAL。预测共享路保留 A0 的原生注意力计算，细节路的打分对纯 K Common 替换恒定，硬 Top-1 仍有纯 NTP 编码器梯度，RankOne 迁移后 residual 使用 2× LR。科学预测为同 token 最低 SAE 非零频率十分位 NLL 降低。.01 重建、.01 均衡、L2–L5、2 倍 SAE 宽度与提取后 2 倍残差 LR 为首轮实现选择。

复用 E06 的 A0 注意力接口、RankOne、真实数据与跨节点 RDMA 骨架。50B A0 使用当前 1031 精确数据边界，普通前馈与权重初态保持 A0。复核旧 E06 pt-6u2k4dsx 为 FAILED：原配置遗漏首个 0.5B 部分批次，四 rank 在第 1908 步的历史指纹校验同时退出。保留原校验，本次读取 50B A0 的真实部分批边界。输入资产 dclm_pair_v1、checkpoint_moe_baseline_dense_aligned_initial_20261030、tokenizer_qwen3_0p6b_base、dataset_teacher_routing_dev_eval_20261109、representation_teacher_routing_sparse_codes_20261109、analysis_teacher_routing_frozen_clusters_20261109 已通过严格访问检查。

UTC 16:56:35，平台接受正式作业 pt-nw4akyol。使用 release_02，模型 608,652,292 参数，24 个 RankOne 投影。真实数据 H100 MIG 串行复现全部四条逻辑 lane，5 步后恢复到 6，累计 1,572,864 有效词元；峰值预留 25.0703 GiB，六步前后验证 NLL 12.1290/12.0735；四层纯 NTP Encoder 梯度均非零。小模型实测通过 Common 替换不影响细节图、因果掩码、叶/根提取权重连续、未选叶梯度为零、以及提取后 residual 实际更新精确 2 倍。首次本地工具导入遇到 protobuf ABI 配置，采用生产已有的纯 Python protobuf 和已注册 TensorBoard 运行时后通过，未改数学。A0 精确 50B 为 190,749 次更新；对第 1908 步 91,392 有效目标及相邻步复演哈希一致。提交链接见[平台回执](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/receipts/submit-rankone-detail-qk-s17-50b-02-20261204T165635Z.json)，[资格核验](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/receipts/qualification_02.json)，[训练目录](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/formal)。

2026-12-05 北京时间 09:19 核实 pt-nw4akyol 已失败。06:58 分配两节点四卡，真实跨节点 4 MiB all-reduce 与 IB/GDRDMA PASS。完成第 200 步（52,428,800 训练目标），该步 NLL 6.82027、梯度范数 0.69606、106,318 有效 token/s、峰值 reserved 27.4375 GiB。07:08 完整 EVAL 首次调用失败，四 rank 同一 AttributeError：R03 评估器依赖 SparseMoE.last_selected，而正式 50B A0 类无该遥测字段。旧循环在 eval 后存盘，仅完整保存了共同初态。保留失败路径与全部日志，准备同一配方与初态的单一替代作业。修复使用同一冻结 EVAL 的逐序列 NLL/SAE 分组规约，脱离训练类遥测；后续先存盘，再评估。假设修复后的 EVAL 完成所有 2,097,152 个目标，十档分母逐档与 A0 对齐。[失败日志](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/receipts/coord_02/node-0.log) · [原训练数据](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/formal/history.jsonl)

北京时间 09:23，使用真实 smoke 步 6 检查点，在本地完成修复版完整 EVAL。1,024 条序列、2,097,152 个预测位置、十个 SAE 频段均通过。最低档 567,585 次正激活；独立重放 A0 步 200 的总体/最低档 NLL 6.879265/8.663095，与既有收据差值不足 1e-5。release_03 的架构、RankOne 优化器及正式配置与 release_02 哈希一致，检查点移到完整 EVAL 之前。平台接受单一替代作业 pt-6wjwx4fw，单独写入 formal_retry01。[完整 EVAL smoke](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/smoke_full_eval_03/qualification.json) · [重提回执](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/receipts/submit-rankone-detail-qk-s17-50b-03-20261205T012305Z.json)

北京时间 09:28:52 替代作业进入 RUNNING，两节点四张完整 H100，跨节点 4 MiB all-reduce 和 GDRDMA PASS。首步纯语言损失的四层 Q 编码器梯度均有限非零。第 200 步的 52,428,800 有效训练目标处先保存完整检查点，再完成完整冻结 EVAL。继续跑过第 200 步，启动门禁 PASS，作业继续训练至 50B 配方。总体 NLL 为 6.879066，对同口径 A0 重放的差值 −0.000199 nat，序列配对 95% CI [−0.000454, +0.000079]。最低非零 SAE 频率十分位有 567,585 次激活，NLL 8.661346，差值 −0.001749 nat [−0.002596, −0.001026]。这是共同冻结面板的单种子早期读数，提取数仍为 0，后续里程碑才能量化提取后 RankOne 与 LR 变化的影响。[正式核验](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/receipts/first_eval_verified.json) · [评估及检查点回执](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/formal_retry01/first_eval_receipt.json) · [活作业状态](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/formal_retry01/run_status.json)

北京时间 12 月 5 日 22:09，研究者授权 5B K Common 加回审计。[协议与预测](k_common_5b_protocol_cn.md)。使用本地 H100 MIG，条件为 K Residual、完整 K、三个逐头同能量随机删除。优先检查前提相对干扰的质量与同冻结面板长尾 NLL。检查点使用正式 step 19076 完成回执；已执行文件 SHA256 复核及冻结 EVAL、频率与角色面板资产检查。主训练继续运行。

北京时间 22:17，5B K Common 加回审计完成。第一次复用自然语言面板时发现 Qwen3.5 查询 token ID 与本模型分词器不同，保留失败日志，改为在本模型分词器下验证同末词、同词元多重集合、固定名字词位与两个预设角色交换词位。checkpoint SHA256 与回执匹配，Q/K 提取层中 K 秩为 8/8/8/9；residual 前向 hidden 逐位一致，归档 EVAL 各频段重放最大差 6.65e−5 nat。等能量随机对照在 RoPE 前的最大相对范数误差 3.70e−7。

完整冻结 EVAL 的 residual/full/三种随机平均总体 NLL 为 3.377724/3.383520/3.388130，最低频十分位为 2.688635/2.694044/2.698310。full 相对 residual 增量分别 +0.005796 [0.005594, 0.005998] 和 +0.005409 [0.004881, 0.005974]，随机均值差分别 +0.010406 [0.010169, 0.010644] 和 +0.009674 [0.009091, 0.010333]。总体分母 2,097,152 有效词元，最低档 567,585 次特征活跃，区间为 1,024 序列配对 2,000 次。三个随机种子方向一致。

自然角色题加回后正确源与干扰 attention mass 同时增加，分别 +1.829、+1.949 pp，正确减干扰差变化 −0.120 pp [−0.252, −0.002]。三条件的双向正确率均 0/16。补充查表 residual 与 full 均 1/32 双向答对，原面板的行为下限仍成立。96 条真实语料重复上下文，residual/full/随机均值正确源注意力 5.061%/5.322%/5.012%，干扰 4.221%/4.476%/4.266%；full 相对 residual 的正确减干扰差仅 +0.006 pp [−0.406, +0.369]。二选一 72/96→74/96，答案 NLL 差 +0.0060 [−0.0151,+0.0346]。固定读出条件下保留现有细节 K Residual 有直接留出依据。后续优先拆查第二路和 Q 叶的贡献及算量，联合恢复 Common 缺少证据。冻结干预无法裁定去 Common 对整段训练轨迹的因果效应。

[核验回执](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_k_common_5b/receipt.json) · [留出与角色主结果](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_k_common_5b/summary.json) · [语料重复上下文结果](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_k_common_5b/repeat/summary.json) · [查表补充结果](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_k_common_5b/lookup/summary.json)。

北京时间 22:40，研究者授权同一 5B 冻结检查点逐层关闭细节路及去掉 Q 专家修正。[研究 Anchor](../../problem_anchors/04_independent_qk/anchor_cn.md#5b-细节路与-q-叶逐层消融)。复用 5B checkpoint_rankone_detail_qk_5b_step19076 固定 SHA256、dataset_teacher_routing_dev_eval_20261109、representation_teacher_routing_sparse_codes_20261109、analysis_teacher_routing_frozen_clusters_20261109 和既有 1024×2048 EVAL 分桶。预测各层细节路收益异质，Q 叶修正的收益可能小于保留整路的收益。一个竞争解释是叶影响下游但跨层重叠，单点可省仍需联合消融。关路令目标层直接输出共享读出；去叶维持目标层细节路、Top-1 门值、Q 根与 K Residual，置零叶修正；后续层保持原生前向。配对序列 bootstrap，预先用总体 +0.001 / 最低频档 +0.002 nat 的可接受损失幅度筛选省算候选，另报告原始增量与区间。仅本地 H100 MIG 冻结测量。

北京时间 22:53，5B 冻结消融完成。单层关路 4 条、单层去 Q 修正 4 条、单独去 Q 叶 16 条和 1 条联合剪裁均通过。样本为 1,024 条 EVAL、2,097,152 个有效词元及 567,585 次最低频档激活。原生前缀重放逐位一致，原生基线用同卡 K 审计重放。L2/L3/L4/L5 关路的总体 NLL 增量为 .001807/.004758/.005382/.007855，最低档为 .001997/.004939/.005868/.008285；保留细节路时去掉整组 Q 修正，总体增量 .001314/.002491/.003614/.006953，最低档 .001394/.002503/.003802/.007021。所有整层关闭和四叶一起删除都超出总体 .001 预设余量。L5 叶 1/2/3 单独删除即损失 .00212/.00221/.00155 总体 NLL。建议保留四路层，先在 L2 去掉 0/1/3 叶投影，保留原门值且其命中直接使用共享 Q Residual；联合实测 +.000847 [.000750,.000937] 总体和 +.000629 [.000388,.000868] 最低档，满足双阈值，少约 6.33M 可训练参数。配对区间同一序列面板，方案也在该面板筛选，后续复训需要独立复核。其余逐叶低代价候选不能与已确认方案直接合并。

优化补测用 8,192 留出词元，冻结权重，不更新优化器；分别计算 NTP、.01 SAE 重建、.01 balance 对 SAE Encoder 的梯度。两项加权辅助梯度和相对 NTP 的层内中位数为 1.18%/.45%/.59%/3.07%，不支持 5B 此探针中辅助梯度支配语言梯度。5B 附近训练日志中四层单叶覆盖每批约 20.8%–28.3% 的有效词元，语言梯度仍只经选中门值调该叶的注意力锐度。更多参数的有限预算优化机制未做训练因果消融。

[层级原始结果](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_detail_ablation_5b/layer.json) · [16 叶原始结果](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_detail_ablation_5b/leaf.json) · [联合剪裁回执](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_detail_ablation_5b/joint.json) · [梯度探针](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_detail_ablation_5b/gradient_probe.json)

## 5B 固定负载的 Q 路由梯度审计

北京时间 2026-12-05 23:44。研究者授权同一个 5B 检查点的冻结梯度审计，判断先改路由还是精简 L2 的 0、1、3 号 Q 修正。使用[研究 Anchor](../../problem_anchors/04_independent_qk/anchor_cn.md#5b-q-路由是否把兼容的更新分到一组)，复用上一轮 5B 检查点、冻结 EVAL 词元和最低非零 SAE 频率十分位。对 256 条固定种子抽取的 2,048 词元序列按两条配对分块。各比较固定词元、前向和梯度，只在每条序列内按位置四分位及最低频特征计数分层置换原专家标签，严格守住总体和长尾负载。分别把总体 NTP 和最低频档计数加权 NTP 反传到各层每个词元的 Q 修正。线性 Q 修正按位置的等效权重梯度为外积，直接计算跨序列同组余弦，另看含梯度大小的归一化内积。原生前向和逐层将 Q 专家修正归零的共享 Query 参考都测。若最低频档两种参考都显著优于同负载随机，优先保留现有路由并精简 L2。若原生与共享参考都欠缺长尾优势，且其他层有实质收益，优先诊断和改路由。若仅原生有优势，先保护已有功能，用共享参考与 L2 精简作为下一版低改动起点。2,000 次按不重叠序列对配对 bootstrap，保留各专家拆解。用本地已挂 H100 MIG，无优化器更新。

预检先后遇到默认环境缺少 `tokenizers` 和 PyTorch 2.3 缺少已有重放工具的 `get_autocast_dtype`。切回 release_03 使用的 torch 2.8、分词器及 TensorBoard 挂载库后，8,192 词元预检通过。前向接入逐位等于原生，外积余弦在显式 PyTorch 反传小例上数值一致，另验 FP32 全词表梯度与带 SAE 激活计数的显式交叉熵反传匹配。同一词元的局部梯度指全序列语言目标经该词元 Q 修正的误差信号，因果注意力允许其影响后续预测。共享 Query 参考逐次只在一个目标层把所有叶修正置零，保留该层原门值和原路由，后续层重新执行。运行入口为 `Projects/small-model-moe/code/1205_rankone_detail_qk/audit_router_coherence.py`，读取 `formal_retry01/resolved_config.json`、`formal_retry01/milestone_00019076.pt`、`audit_k_common_5b/corpus_sums.npz`，正式测量参数 `--pairs 128`。 [资产、预检和正式运行目录](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_router_coherence_5b)。

北京时间 23:51，正式冻结梯度审计 PASS。128 个不重叠序列对、524,288 个有效预测词元、139,263 次最低频档正激活。32 份置换逐层逐对逐专家的总体和最低档配对权重均与实际分组相等。原生与注入探针前向逐位一致，最大 CUDA 分配 5.47 GiB，四层两种参考的总体与最低档梯度都有限。FP32 全词表读出在相同抽样位置对上一轮 BF16 的 NLL 差是 −0.000162/−0.000198 nat。当前对照使用同一读出精度。

原生固定梯度上，真实分组减同负载随机的平均余弦乘 10,000。L2/L3/L4/L5 总体差为 +0.070 [0.003,0.137] / +0.089 [0.023,0.151] / +0.048 [−0.001,0.094] / +0.137 [0.105,0.168]，最低档差为 −0.090 [−0.444,0.266] / −0.247 [−0.605,0.093] / −0.087 [−0.369,0.220] / +0.501 [0.237,0.766]。共享细节 Query 参考下，最低档四层差为 −0.027 [−0.561,0.482] / +0.200 [−0.061,0.457] / −0.055 [−0.221,0.106] / +0.159 [0.038,0.286]。L5 原生相对共享的最低档优势再增 +0.342 [0.051,0.630]。按梯度范数乘积加权后，L5 原生最低档优势 +1.140 [−0.295,2.723]，强更新优势仍待验证。四层内 Bonferroni 重核时，L5 最低档原生仍高于零，共享 Query 的区间下界 −0.003，弱正方向只按原计划逐层区间成立。

建议下一版先精简 L2 的 0、1、3 号 Q 修正、保留路由概率与共享细节 Q 回落，同时保住 L5 原路由与专家。这版 L5 有固定负载下的晚层分组优势，L2 没有可复核的最低档同组梯度优势，已有 +0.000847/+0.000629 nat 的联合裁剪损失上限证据。该次只测局部更新相容性，尚未进行微步更新、实际改路由或精简后重训。若下一版继续优化路由，原生 L3/L4 长尾是否能稳定胜同负载随机是最直接的改进目标。

[总体与逐专家 CSV](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_router_coherence_5b/coherence.csv) · [原始配对统计](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_router_coherence_5b/pair_statistics.npz) · [运行回执](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_router_coherence_5b/receipt.json)。

## 5B SAE 字典逐层解释与双路归纳偏置

北京时间 2026-12-06。研究者要求暂缓修改，解释为何 L5 原生路由具有最低频档梯度一致性，并逐层复核自学习 SAE 及每个 Q 专家的分工。[研究 Anchor](../../problem_anchors/04_independent_qk/anchor_cn.md#5b-路由字典与双路归纳偏置)。全部用同一 5B step 19076，只读权重、冻结前向。使用完整留出 EVAL 算每层四专家负载、最低频档份额、词元身份预测路由基线、重构误差、字典利用和跨序列自然文本激活例。仿真统一缩放编码激活，检验 Top-1 标签与门值的区别。

预设候选为 L5 逐步形成可用语义、字典提取后将语义映射到兼容专家。与之竞争的解释是逐层改变的词面/上下文格式、原始 Q 已读出的信息，及已训练专家造成的共适配。另构造四个信息请求、两折独立人名和问法的合成语义面板。以相同末词和定长输入做留出原型读取，比较 Q Residual、SAE、四组能量与离散路由。同时固定完整问句、实体词位、长度和词汇多重集合，交换关键角色或同距无关角色，分别测表征、切路和答案。保留所有例，不按模型答对筛选。

因果对照使用上一轮 256 条 EVAL 序列。逐层固定门值后替换为三种同负载随机专家分组，判断路由选择是否帮助实际 NLL。固定原生 Q/K/V 与融合系数，比较两路独立 Softmax、合并打分单 Softmax、用独立校准序列做平均熵匹配的单 Softmax。以配对序列 bootstrap 分开报告总体和教师字典最低频档。冻结替换的损失增量只用于说明当前检查点的功能依赖。架构训练没有更改。输入复用已审计 checkpoint_rankone_detail_qk_5b_step19076、dataset_teacher_routing_dev_eval_20261109、representation_teacher_routing_sparse_codes_20261109、analysis_teacher_routing_frozen_clusters_20261109 和本地 tokenizer_qwen3_0p6b_base。本地 H100 MIG。

完整 EVAL 的 2,097,152 个位置、567,585 次参考字典最低频正激活均复核。L2/L3/L4/L5 路由字典的正激活过特征数为 1106/1266/741/687（各有 4096 个特征，逐位置 Top-32），重构能量捕获为 78.19%/64.21%/56.59%/49.58%。只看当前 token ID 的留出路由预测准确率为 84.88%/78.09%/70.87%/67.32%（固定拟合集至少出现 32 次的词元类型，覆盖 78.96% 留出位置）。仅把同一位置所有激活加倍，Top-1 分组完全不变。256 个序列的冻结 BF16 前向，实际送入 Q 的门值恰为 1 的比例为 99.41%/99.40%/99.62%/99.78%，FP32 计算恰为 1 的比例也达 98.41%/98.41%/98.99%/99.42%。这里量的是 5B 的门值饱和，未追溯首次出现的训练步。另核实 16 专家各 4 个代表特征、每特征 6 条真正路由至该组的原文，共 384 个位置。

受控角色面板共 1,152 条 96-token 输入，留出原题 192 条。题对人名和位置、末尾词元、长度及词元多重集固定，关键和无关交换位置之差 ≤2 token，两者均在决策点 40+ token 之前。L2/L3/L4/L5 用 Q Residual 做跨人名跨问法四类角色原型读取是 46.35%/52.08%/36.46%/43.23%，SAE 是 25.00%/41.67%/25.00%/33.33%，Top-1 路由是 25.00%/25.00%/25.00%/26.56%（随机 25%）。浅层决策位置的硬路由固定在 E2/E0/E0。L5 SAE 的关键和无关编辑距离 0.01497/0.01326，差 0.00171 [−0.00034,0.00373]；换专家率 11.46%/13.02%，差 −1.56 pp [−6.77,+3.65]。模型原题二选一准确率 50.52%，关键编辑前后同时答对 3/192。例 27、问法 3、donor 中，原题 Vera 为 donor，翻转 donor/receiver 后变 Paul，改 teacher/student 后仍 Vera。L5 路由 E0/E0/E2，Vera 概率 6.23%/7.45%/4.41%。正确角色词减竞争角色词的注意力质量差，在 L5 有叶对无叶改善 +0.0611 pp [+0.0208,+0.1037]，但有叶本身的绝对优势只有 +0.0177 pp [−0.0072,+0.0445]。

双路预检在旧 EVAL 与重排微批的逐序列归档 NLL 对齐上失败，保留原日志。复核原配对序列 0/1 的原生重放与归档一致。反事实与其原生条件随后均在同一批中计算，原生透传逐位核验。与原归档改变同批搭档的最大逐序列 NLL 差为总体 0.001797 / 最低频档 0.006337 nat，不混入同批条件差。单 Softmax 的核与显式加权 logits 相对 L2 误差小于 0.002。12 个独立校准序列只配平均熵，无标签；留出平均熵偏差小于 0.015 nat。专家重新分配对三种 seed 精确保持每序列、位置四分位、最低档激活数的负载。额外逐词元 Q 修正等范数对照误差小于 0.2%。

对 256 条序列逐层真实打乱专家，L2–L5 总体和最低档 NLL 增量（千分之一 nat）为 +0.218/+0.219、+0.451/+0.310、+0.460/+0.387、+0.706/+0.272。总体四层区间均高于零，最低档只有 L4 逐层配对区间高于零。L5 等范数乱路由种子 17 最低档为 +0.407 [−0.003,0.817]。固定 Q/K/V、原门值和融合系数，把独立归一化改为熵匹配的单 Softmax，四层总体和最低档 NLL 增量为 +0.801/+0.745、+2.502/+2.686、+2.837/+2.462、+4.055/+3.916，全部配对区间高于零。L5 最低档增量区间 [2.880,4.941]；相对同负载乱路由，额外增量 +3.644 [2.559,4.765]。这给出当前模型对独立归一化的功能依赖，并验证路由选择有总体收益。训练期相同算量能否获得优势保持待验证。

[路由负载](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_sae_mechanism_5b/experts.csv) · [384 条原文激活位置](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_sae_mechanism_5b/routed_feature_examples.csv) · [词面和位置控制逐题](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_sae_mechanism_5b/role_routes.csv) · [双路反事实逐条件](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_sae_mechanism_5b/attention_bias.csv) · [汇总图](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_sae_mechanism_5b/router_mechanism.png)。

北京时间 00:19，梯度来源拆解完成。先验跨次反传的未归一化逐序列对余弦和未做到位级相等，保留首次失败日志。第二次在同一前向和同一反传内复核 (\cos(x_i,x_j)\cos(b_i,b_j)) 与上一轮完整梯度余弦例程一致，匹配全部旧配对权重。聚合真实减随机的差与前轮最大偏差为 0.0036×10⁻⁴，支持上一轮 L5 长尾方向结果。L2–L5 同组最低档输入余弦优势为 +0.00143/+0.00635/+0.00908/+0.01034。反传误差余弦优势（×10⁻⁴）为 −0.231/−0.656/−0.082/+1.729，只在 L5 有正配对区间 [+0.719,+2.766]。L5 最低档完整梯度优势为 +0.504 [+0.240,+0.770]，按每份随机对照拆解后，反传误差均值项 +0.391 [+0.162,+0.624]，输入均值项 +0.045 [+0.028,+0.063]，协方差项 +0.068 [−0.015,+0.152]，同单位。去叶、共享细节 Q 时，L5 输入优势不变，反传误差优势降至 +0.617 [+0.143,+1.115]。后层分组与已训练叶共同影响回传方向，可用性与语义命名须分开裁定。测试样本与旧梯度面板相同，未产生任何优化器更新。

覆盖核验四项均已交付。SAE 源码与四层统计及 feature 实例、受控远端模拟、16 专家负载及实际选路原文、独立 Softmax 与专家分组的冻结干预。建议保持架构和训练，未来研究优先区分路由饱和与四组究竟学到什么。独立归一化的冻结收益已明确，计算量对齐时的训练收益仍待另行决定和验证。

[梯度四项拆解](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_sae_mechanism_5b/gradient_factors.csv) · [每序列对原始矩](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_sae_mechanism_5b/gradient_factor_moments.npz)。

## 12 月 6 日停训与后四层架构设计

研究者明确要求停止当前训练，并查看前四层原生、后四层双路、关闭负载均衡损失的参数对齐设计。仅对共享工作区本项目作业 `pt-6wjwx4fw` 执行 stop。北京时间 10:11:22，平台终态 `SUSPENDED`。最后 worker 遥测为 39,227 步、10,282,329,088 个有效训练词元。最后完整检查点 39,000 步、10,222,822,400 个有效词元，侧车与全文件 SHA256 匹配。见[停训回执](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/receipts/stop_20261206_pt-6wjwx4fw/receipt.json)。

设计按研究者追加约束采用总参数与 A0 严格对齐。[研究 Anchor](../../problem_anchors/04_independent_qk/anchor_cn.md#44-层位与-a0-固定参数预算)。原生模型 meta 实例和新原型均为 507,988,992 个可训练参数。前四层使用同一组原生 Parameter 对象，全部八层的 A0 前馈原样复用。后四层每层各少 2 个 Q 头与 1 个 KV 头，缩减 Q/K/V/O 权重 786,432。回拨 530,432 给绑权重 SAE（1792→112→2944），180,224 给四个秩 16 Q 叶，75,776 给 Q 和 K 各 16 个预分配 RankOne 槽位。两路融合为固定 90/10。损失为 NTP + .01 SAE 重建，Q 路由均衡损失为零。按下一词预测口径，候选每词元激活 280,652,800–280,955,904，A0 为 281,496,576。因果注意力图按头每次文本前向共有 176 vs A0 的 128；此计数不作为端到端 FLOPs。

本地同尺寸单块验证 RankOne 不创建参数对象、连续搬移、因果掩码、显式 mask、纯语言损失的 SAE 编码器非零梯度和单位置 Top-1 之外三个叶梯度为零。H100 BF16 有限前向反向以及状态字典恢复 RankOne 槽位通过。正式优化器的方向稳定调度、残差 2× LR 与跨机 DDP 尚未集成。本轮无新训练作业。私有参考聊天的附件和完整推导未读出，以用户提供摘要中的正确/干扰 Key 分差和当前本地双路源码为依据。对比只按同总容量解释，角色与训练收益待验证。

[参数和梯度审核](back4_strict_parameter_audit.json) · [架构图](back4_a0_matched_architecture_cn.html) · [Google Drive 交接图](https://drive.google.com/file/d/1L0J0I6xtcLLzjZGZer5BTTm5eyZxA5-x/view?usp=drivesdk)。

## A0 1B 逐头审计与分叉演示

北京时间 2026-12-06。研究者要求评估 A0 1B 后逐步分叉和权重 warm-up，并保留最终版本裁定。[研究 Anchor](../../problem_anchors/04_independent_qk/anchor_cn.md#a0-1b-后的等参数分叉)。复用精确 1B 原生 A0、冻结 EVAL 与固定参考 SAE 频率。按 0 起算。在 L4–L7，各测试 16 个单 Q 头及 8 个完整 GQA 组，干预位置为 W_O 之前的头输出。单头用来解释当前读取贡献，整组同时关闭两 Q 头才对应物理切片和少一对 K/V。正值表明屏蔽后预测损失升高。样本为每折 64 条不同 2,048 词元 EVAL 序列，每序列固定均匀抽样 256 个目标，配对 bootstrap。第一折按总体和最低频十分位 NLL 增量等权平均选择每层一组，第二折给出各头读数及联合遮蔽。并行检验原型默认尾组 G7，扫选中旧头权重，从当前 A0 到物理切片。局部权重与耗时均不是训练结果。完全冻结，只使用现有本地 H100 MIG。

研究者补充新的对齐口径。SAE 路由编解码权重单列，Q 专家与 Q/K RankOne 仍计入 Attention。用同一 4,096 直接特征宽度、Top-32 对比。方案一保留 16 Q/8 KV，O 从 1024×2048 改为 1024×592 与 592×2048 两因子，释放 278,528 给秩 16 的四个 Q 叶 196,608 及 Q/K 各 16 个槽位 81,920。方案二每层退 1 GQA 组释放 786,432，分给秩 63 四 Q 叶 709,632、Q 15 槽及 K 18 槽 76,800。二者每层 Attention 均为 6,291,712；整模 SAE 单列均为 507,988,992，含独立直接 SAE 的总数分别 575,097,856 和 566,709,248。112 仅是此前严格全参对齐原型在线性映射中插的瓶颈。路由使用扩展后的稀疏坐标，修正选中后切成 128 维头切片。

精确 1B 检查点全文件与四 rank RNG 侧车 SHA256 PASS。权重、AdamW、LR 调度、四条逻辑数据游标均在归档，step 3816，AdamW LR 3e-4。头屏蔽审计完成 64 单头、32 整组及两折数据。第二折共 16,384 个评分目标、4,668 次参考 SAE 最低频正激活。发现折选 L4 G2、L5 G2、L6 G0、L7 G3。用第二折物理切换，保 16 头总体/长尾 ΔNLL +0.003824/+0.009296，筛选退组 +0.024362/+0.015702，固定退 G7 +0.087594/+0.098413。方案二减方案一总体差 +0.020538 [0.015813,0.025047]，最低档 +0.006406 [−0.006377,0.018929]。对已完全遮蔽的退组，物理切片不再改变该评估损失；O 秩 592 在 BF16 改成两个实际因子后，总体/最低档额外差 0.000166/0.000307 nat。全部前向处于冻结，候选的细节路权重置零，结果评估旧路径让出预算时的即时扰动。

建议研究者优先审定保 16 头：固定 A0 1B 的 O 左奇异子空间，前约 200 步逐渐滤除余项；待余项权重到零换成 O 两因子并加入路由与 Q 叶；后约 400 步以外部时间表从 γ=0 升至 0.1，新参数单独做 LR warm-up，原生主干延续 A0 调度和数据流。对照保留自然续训 A0 与同样缩 O 但不开细节路。符号驱动的 RankOne 动态调度和形状变化的续训匹配尚待版本确认后集成，本轮是只读评估与候选架构图。

[1B 全文件核验](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_a0_1b_branch/verified_checkpoint.json) · [逐头、整组及淡出曲线](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_a0_1b_branch/a0_1b_summary.json) · [参数预算](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_a0_1b_branch/candidate_budget.json) · [交互图](https://drive.google.com/file/d/1Cs-qFMr9R7INWl3fxjqVhRwQdcaDUvpN/view?usp=drivesdk)。

## 保留宽 Q 路由输入与缩减实际读取头

北京时间 2026-12-06。研究者提出减少计算注意力的 Q 头、扩充 Q 专家，并确认 SAE 应读 1024→2048 的 Query 表征。候选复用同一 2,048 维 Q 投影，SAE 读取完整 Q Residual、直接升到 4,096。后四层只将 12 或 8 个 Q 头送入注意力，保留八个 K/V 组。所释放的 O 列预算给八个 Top-1 Q 专家和 Q/K RankOne 预留。冻结 A0 1B 上，按此前独立发现折选择头，保持每个 KV 组至少一 Q 头，在此前留出折测所有四层联合屏蔽及物理切片。目标是判断 12→8 的即时迁移代价；该对照不训练专家。

新增 14 头轻量候选。16 个 Q 投影切片照常生成，SAE 读全部 Q Residual（2,048→4,096 Top-32），仅 14 个 Query 头进入两路注意力，8 个 K/V 组都保留。减少 W_O 的两段输入列释放 262,144：180,224 给 8 个秩 8 的 Q 叶，81,920 给 Q/K 各 16 个 RankOne 槽位。零负载均衡损失。保持此前 SAE 单列约定，计入 Attention 的参数每层仍为 6,291,712，全模型 507,988,992；含四层独立编码、解码 SAE 为 575,097,856。12 头及 8 头候选同口径严格匹配，分别给 8 个秩 21 或秩 59 的 Q 叶，少头方案需要显式头号到 K/V 的映射。对被保留的 Q 维度重算 Q Common 张成空间基再投影叶修正。

同 1B 留出面板（16,384 个预测词元、4,668 次最低频档激活），四层物理切片时总体/长尾 ΔNLL 分别为 14 头 +.01925/+.01243、12 头 +.06092/+.03270、8 头 +.28614/+.24380 nat。退头选择只使用发现折，均保留 8 个 K/V 组。每个候选的冻结物理切片与全宽置零的逐序列 NLL 一致。14 头是验证交换的较温和候选，旧 16 头 O592 冻结总体切换代价仍更低。相同 14 头和总预算下，4 个秩 16 的叶可作为 8 个秩 8 叶的路由粒度对照。实际训练未执行。[物理切片和预算结果](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_a0_1b_branch/retained_kv_heads.json) · [可切换架构图](query_heads_and_experts_cn.html)。

## 逐词元与逐 Q 头路由的设计审核

北京时间 2026-12-06。研究者要求比较每个词元共享一次 Top-1 与 14 个参与注意力的 Q 头各选一次。两版均使用既有 L4–L7 留出审核确定的 14 头索引与八组独立 K/V。图用 L5 的原头号示意，按原头号整除 2 映射 K/V。专家 ID 仅用于说明分流。专家池共有八叶，每叶共享 1024→r 的输入因子，输出因子按 Q 头切成 128 维写入。

逐词元版继续让一套 2048→4096 Top-32 SAE 读全部 Q Residual。逐头局部版让 14 套独立 128→256 Top-2 SAE 各读一个头的 Q Residual，按 8 组平方特征能量分别选叶。该版物理缩短 Q 和 O，释放每层 524,288 个参数，分给 8 个秩 20 的 Q 叶 450,560 和 Q 16 槽、K 14 槽 73,728。专家输出按头在局部 Q Common 张成空间的正交基上去投影。逐头共享版保留逐词元版 SAE、切片、公共投影与预算，在 8 个共享能量分数上加入 14 套由池化 SAE 能量驱动的零初始化 128→8 打分器，作为路由粒度对照。两版均无负载均衡损失，解码输出仅参与重建。各头在完整与细节 Softmax 后混合，拼接后由单一 W_O 聚合。

参数算式核验通过。各版每层注意力含 Q 叶与 RankOne 预留均为 6,291,712，SAE 和新增打分器另列时整模均为 507,988,992。含 SAE 和评分器的物理总数为逐词元 575,097,856、逐头局部 511,659,008、逐头共享 575,155,200，按无偏置独立编码和解码矩阵核算。数值小例核验逐头与逐词元同选时的专家切片等价，改变一头选择只改变该头在聚合前的输出。设计尚未写入训练主干，实际 NLL、吞吐与训练条件待独立验证。

[逐头与逐词元架构图](head_router_comparison_cn.html)

## 逐头 SAE 扩到 1024 与 A0 检查点分叉

北京时间 2026-12-06。研究者选定逐头独立 SAE。后四层各 14 套无偏置独立 128→1024 Encoder 与 1024→128 Decoder，Top-2 沿用前版，8 个专家各对应 128 个特征坐标。Encoder 和 Decoder 均单列于路线参数对齐，Q 叶与 Q/K RankOne 槽计入。各层常开路径的 Q/K/V/O 与 Q/K Norm 合计 5,767,424，比 A0 少 524,288，由 Q 叶 450,560 与 Q/K 槽 73,728 补齐。对齐主模型为 507,988,992。每层 Encoder 和 Decoder 分别各 1,835,008，四个改造层各类分别 7,340,032。含独立编码和解码的训练模型为 522,669,056，按仅留编码参数的预测口径为 515,329,024，有效前向无需 Decoder。

从已验证的 A0 1B、step 3816 起可以继承训练状态。紧凑版从 W_Q 切行、从 W_O 切对应列，保留旧 Q 头标识和 K/V 映射，AdamW 的一阶、二阶矩做同行列映射。数据游标、已有参数的训练步与调度继续，新增参数用新优化器状态。直接切换到紧凑版时即使细节路 γ=0，仍少两头的输出，不能严格恢复 A0。复查同一 1B 冻结留出结果，四层从 16 头直接缩至 14 头总体 ΔNLL +0.01925 [0.01587,0.02226]，最低频档 +0.01243 [0.00489,0.01963] nat/词元。两阶段承接设计为从原形状将待退头的 W_O 前增益由 1 淡出至 0，保持细节路关闭。依次切片并迁移状态后，再逐步升高细节支路权重。为保持切换期的主参数预算，可在头归零后才以腾出的预算创建 Q 专家和 RankOne 预留位。架构与预算已更新，尚未转换检查点或执行分叉训练。

[128→1024 参数与 A0 分叉图](head_sae_128_1024_a0_branch_cn.html) · [锁定的 1B 检查点与状态清单](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_a0_1b_branch/verified_checkpoint.json) · [冻结 14 头留出结果](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_a0_1b_branch/retained_kv_heads.json)。

## 12 月 6 日逐头 SAE 正式实施

用户审核同意 200 步退头、400 步细节路升至 0.1，从精确 1B A0 继承至累计 50B，并要求完成本地资格后提交单个 4 H100 Reserved 作业。见[问题 Anchor](../../problem_anchors/04_independent_qk/anchor_cn.md#a0-1b-后的等参数分叉)与[执行协议](phase_1b_head_sae_protocol.md)。运行前预测是分叉起点复现 A0、退头归零与物理切片的即时差在数值误差范围、纯 NTP 可反传至逐头 Encoder 与命中的 Q 叶。竞争解释是持续减少常开容量造成的损失超过细节路学习收益。源使用 A0 原训练模块、数据采样、目标掩码、MLP、优化器状态、 checkpoint 工具，适配新的注意力与迁移，冻结评估保留总体和最低频档。

启动资格前两次故障已留原日志。A0 1B 原目录的 tensor 和 RNG 文件是 AOSS 符号链接，原生 checkpoint 校验拒绝越出目录。将同一 manifest 和五份文件原样暂存到 AFS，全部校验原 SHA256 后才读取。切片后的首次训练实测发现新增 SAE / Q 叶仍在 CPU，修正为按旧投影所在设备初始化并验证全模型放置。两节点执行入口先完成本地 dry run，SCO 的旧客户端因新增 workspace 字段拒绝查询，复用已注册的 loopback 兼容桥，仅过滤新增的 `service_time_expression` 字段后只读查询恢复。此前没有提交正式任务。

本地压缩日程的两次淡出更新分别处理 262,144 个有效词元，样本指纹核对通过。1B 原始前向与 α=1 的加载路径 BF16 logits 逐位一致。淡出结束后，物理 14 头切片与 16 头遮蔽在同输入的 BF16 logits 逐位一致，FP32 logits 相对 L2 差为 2.83e-7。八个 Q/K 旧优化器状态的年龄均保持 3818。独立双进程 Gloo 检查通过两次梯度累积、不同专家命中的归约、未选叶零梯度和 RankOne 激活后固定参数对象。[执行证据根目录](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/receipts)。

北京时间 12:42，本地真实数据迁移、正式批分区、进程重启、纯语言梯度和完整 EVAL 资格全部通过。四层 56 个 Encoder 均有语言梯度，Decoder 的纯语言梯度为零；隔离 Q6 的输出时，只有选中的 E3 输入因子和 E3/Q6 输出切片得到该梯度。强制真实尺寸 RankOne 抽取的完整权重相对变化 1.24e-8，参数对象固定，已激活矩阵残差 LR 验证为 2×。本地压缩日程的 14 头步骤为 3819/3820，γ 为 .05/.1，两步 NLL 3.78905/3.82983。独立重启恢复 AdamW／几何优化器、下一批数据和 RNG。冻结 EVAL 1,024 条、2,097,152 个有效目标和最低频档 567,585 次激活，总体/最低频 NLL 3.79694/3.29608。该面板为起跑资格，日程已压缩，数值不作为正式架构对比。

北京时间 12:42:30，由冻结 `release_02` 提交唯一正式作业 `pt-mbwfpuhe`，目标 2 节点 × 2 张 H100 80GB Reserved，累计 50B。[本地资格回执](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/receipts/qualification_02.json) · [执行回执](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/receipts/execution_certificate_pt-mbwfpuhe.md) · [实际起跑监督](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/receipts/startup_watch_02.json)。

北京时间 13:00:54，正式启动资格 PASS，平台为 RUNNING。第 4021 步完成首次完整新架构 EVAL，覆盖 1,024 序列和 2,097,152 有效目标，最低频档计 567,585 次特征激活。总体和最低档 NLL 为 3.765210 和 3.250316。评估前发布完整 checkpoint，评估后持续更新。最终检查为第 4041 步和 1,058,982,400 累计词元，γ=0.00625，正式阶段已完成 25 次紧凑模型更新，峰值预留 35.26 GiB/卡。近 20 更新吞吐中位数淡出段 140,583，细节段 60,360 有效词元/秒。当前正式 RankOne rank 为 [0]，本地已验证抽取连续与残差 LR 2×。结果确认工程起跑，架构收益待同词元对照。

[正式评估](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/formal/detail/frozen_eval.jsonl) · [评估前完整检查点](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/formal/detail/checkpoints/step_00004021) · [正式细节路遥测](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/formal/detail/history.jsonl)。

## 12 月 6 日逐头 SAE 路由去 Common

研究者授权先冻结最近完整检查点，固定门值比较原始路由、频率降权、同负载随机，再等首次 RankOne 抽取完成后复测。复测和新方案资格检查通过后方切换唯一四 H100 Reserved 续训，注意力无负载均衡损失。计划和预测见[研究 Anchor](../../problem_anchors/04_independent_qk/anchor_cn.md#逐头-sae-路由的高频特征)与[执行协议](router_common_protocol_cn.md)。目前可用的 rank-0 检查点为第 4021 步，原作业持续训练。复用已冻结的第 02 版模块、DEV/EVAL 留出、历史频率档和同负载外积梯度审计的数学口径。

抽取前只读运行完成。[主对照第 4021 步](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/audit_router_common/pre_rankone_4021/result.json) 保留 512 条 EVAL、1,048,576 有效目标和 283,830 次最低档激活。全层 .65 降权改选 34.31%。总体和最低频 ΔNLL 为 +0.01096 [−0.00568,+0.02821] / +0.02755 [−0.02227,+0.07719] 千分之一 nat，64 组序列对的总体及最低频 Δ梯度余弦乘 10,000 为 −0.03538 [−0.04866,−0.02250] / −0.12387 [−0.31860,+0.02523]。同检查点设 γ=.1 时，[配对诊断](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/audit_router_common/pre_rankone_4021_matched_gamma/result.json) 的最低频 ΔNLL 为 −0.04052 [−0.16619,+0.06603] 千分之一 nat，总体梯度一致性仍下降。此阶段不支持全层降权。DEV 单层候选与独立 EVAL 互补确认在查看抽取后结果前确定。

旧作业第 4779 步正式抽取 8 个 rank-one 方向，L4–L7 的 Q/K 全部 rank=1。完整矩阵相对 Frobenius 改变为 2.26e−8 至 2.62e−8，第 4784 步的所有 Residual LR 均为 6e−4。抽取后继续原轨迹，已启动只读监测等待最近完整 RankOne checkpoint，不向旧作业发送控制信号。[抽取事件](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/formal/detail/rankone.jsonl)。

抽取前最后 20 次原生前向（4740 段之后，实际 4760–4779）中有 15/56 个头的最大专家负载超过 95%，抽取后 4780–4799 降到 0/56，4900–4919 仍是 0/56。门值 >0.999 的四层平均约由 64.6% 降到 7.5%，后一窗口约 14.9%。步骤 4779 行中的路由来自该步抽取之前，快照秩来自该步更新之后。在线跨步数据批有变，更严格的路由收益仍由同检查点冻结对照裁定。[在线窗口统计](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/audit_router_common/load_around_extraction.json)。

第 5000 步完整快照覆盖 1,310,378,496 词元，全部 Q/K rank=1，固定门值复测完成。在相同 512 条留出序列上，全层 .65 的改选率由未抽取阶段的 34.3% 降为 11.90%。最低频 ΔNLL −0.0116 [−0.0664,+0.0419] 千分之一 nat。原始路由最低档余弦已比同负载随机高 +0.245 [0.089,0.445]（乘 10,000）；降权路由比其同负载随机高 +0.292 [0.125,0.507]。各自相对随机的差再相减是 +0.046 [0.011,0.084]，原始到降权的原始余弦差仍跨零。轮间训练阶段及 γ 的不同由同快照 γ=.1 增设诊断部分辨别，抽取因素的冻结独立归因仍待同模型干预。[抽取后主结果](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/audit_router_common/post_rankone_5000/result.json)。

DEV 选中 L4–L7 全层 onset=.08、λ=.30。独立互补 512 条 EVAL（1,048,576 目标，283,755 次最低频激活）确认改选 7.249%，总体和最低频 ΔNLL 为 +0.00152 [−0.02031,+0.02272] / +0.03686 [−0.01285,+0.08742] 千分之一 nat，均守住非劣边界。最低频同组余弦原始 0.65986、降权 0.66475、降权同负载随机 0.49504（乘 10,000），降权减原始 +0.00489 [−0.01701,+0.02745]。确认了可控选路变化与低导入代价，尚无对原始路由的冻结收益。待实际置信度路径复核及恢复 Smoke 后执行研究者批准的正式切换。[独立确认](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/audit_router_common/post_rankone_5000_confirm/result.json)。

正式置信度前向在 128 条样本、262,144 有效目标与 70,958 次最低频激活上通过。总体 ΔNLL +0.01281 [−0.02632,+0.05242]，最低频 −0.06650 [−0.16902,+0.03886] 千分之一 nat。[实时置信度复核](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/audit_router_common/post_rankone_5000_livegate/live_gate.json)。权重文件形状为 4 层 × 14 头 × 1,024 特征，402 个特征坐标被降权。策略按各头自身激活率确定，排序外仍沿用原生置信度计算和反传。

真实训练数据 Smoke 在第 5001 步更新后存盘，独立进程从该文件恢复并完成第 5002 步。各步恰为 262,144 个有效训练目标，语言 NLL 为 3.695780 / 3.653152，梯度范数为 0.231559 / 0.222638，16 组导出梯度均非零（最小 3.27e−5），各 RankOne 残差学习率为 6e−4。逻辑数据流和随机状态核验通过。单卡峰值预留 33.37 GiB。[Smoke 轨迹](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/audit_router_common/smoke_common_5000/detail/history.jsonl)。北京时间 14:29:43 在旧任务 `pt-mbwfpuhe` 写入优雅退出请求，待下一个完整更新边界存盘。

旧任务 `pt-mbwfpuhe` 在第 5268 步、1,380,633,088 有效词元完成四进程检查点。保存后按约定返回 75，平台将其记录为 `FAILED`。权重与优化器载荷及四份 RNG SHA256 核验通过。资产 `checkpoint_1206_head_sae_common_step5268`、`dclm_pair_v1` 和 `tokenizer_qwen3_0p6b_base` 通过严格可读性检查。北京时间 14:31:10 提交 `pt-r48ihzef`，同一 50B 日程从 5268 续算，Attention 路由均衡损失为 0。首个正式冻结评估安排在 5273 步，等待四卡通信和评估后更新回执。[执行证书](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/receipts/execution_certificate_pt-r48ihzef.md)。

第 5000 步按 56 个头汇总，每头最常激活 32 个 SAE 编码方向在 Q Common 方向上的投影能量均值取中位数，为 9.41%。用全部已观察特征计算为 1.41%，同维随机期望为 0.781%。这是高频特征和已抽取方向部分重合的几何证据。它与路由饱和的时间断点一致，二者的严格因果联系仍需要同检查点反事实。[频率与谱方向重合](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/audit_router_common/post_extraction_spectral_overlap.json)。

新作业排队期间，将选定的第 5000 步频率权重原样应用到刚保存的第 5268 步父快照，重复 128 条同批实时门值配对前向。此补充检查只测策略随已发生的 268 步继续训练是否出现明显导入损失，沿用总体 +.001 与最低频 +.002 nat 的非劣边界，固定已提交策略与门值实现。仍以第 5000 步固定门值和同负载随机为科学主对照。

第 5268 步父快照实测 262,144 有效目标、70,958 次最低档激活。原样加载提交使用的权重文件，正式置信度路径总体 ΔNLL 为 −0.00373 [−0.05001,+0.04108]，最低频为 +0.04162 [−0.12434,+0.21349] 千分之一 nat，区间上界守住预先确定的非劣边界。[父快照实时门值复核](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/audit_router_common/rollover_5268_livegate/live_gate.json)。

北京时间 15:11:18，`pt-r48ihzef` 已等满 40 分钟。平台 `STARTING`，两节点均 `Pending`，没有启动时间。保留原任务排队。[40 分钟状态快照](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/receipts/platform_snapshot_03_queue_limit.json) · [节点快照](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/receipts/worker_snapshot_03_queue_limit.log)。

北京时间 15:33 状态复查。Common 续训 `pt-r48ihzef` 提交后约 62 分钟，平台仍为 `STARTING`，两节点 `Pending`。最新实际训练仍对应原路由第 5268 步的退出检查点，累计 1,380,633,088 个有效词元。以样本与目标掩码 SHA256 逐步验证分叉后的 1,452 个更新与 A0 一致。最近 100 步训练语言 NLL 为 3.600283 对 3.594585，差 +0.005698 nat。最近 50、200、300 步差为 +0.005566、+0.005620、+0.005849。约 1.294B 处滚动差值的短暂下探主要来自 A0 第 4937 步的单批 loss 4.024116，分叉同批为 3.593482。最近 100 步按各头汇总，56 个头中 0 个单专家占比超过 95%，3 个超过 75%（L4/H11→E5 81.9%、L5/H13→E5 77.6%、L6/H0→E6 75.5%）。[状态与统计](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/status_analysis/20261206T073003Z/metrics.json) · [训练曲线](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/status_analysis/20261206T073003Z/a0_training_loss.png) · [专家分发图](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/status_analysis/20261206T073003Z/head_expert_distribution.png)。

北京时间 15:37:21，Common 续训任务 `pt-r48ihzef` 进入 RUNNING。两节点四进程 GDRDMA 回执、从第 5268 步恢复的四路数据/RNG 一致性以及正式打分表 SHA256 已核验。第 5273 步保存完整检查点并完成 EVAL，有效目标 2,097,152，最低频组 567,585 次激活，总体和最低频 NLL 为 3.655835 / 3.057813。到第 5316 步已正式更新 48 步，记录的语言 NLL 与梯度范数有限。[平台状态](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/status_analysis/20261206_common_startup/platform.json) · [首轮 EVAL](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/formal_common/detail/frozen_eval.jsonl)。

路由负载同口径对比每段 32 步、每头 8,388,608 次分发。第 5237–5268 步原路由 vs. 第 5280–5311 步降权路由，每头最忙专家占比从 41.318% 降至 38.906%，等效专家数 5.174→5.483，超过 75% 的头 3→1，56 个头中 50 个更分散。新作业首 32 步单独验算为 38.855%。同一第 5000 步检查点、同一 512 条 EVAL 序列、固定门值时，最忙专家占比 40.074%→37.575%，差 −2.498 pp，2,000 次配对重抽样 95% CI [−2.518,−2.485] pp。运行日志和固定检查点对照在负载分散这个指标上同向。[逐层分发与配对区间](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/status_analysis/20261206_common_startup/router_loads_074357Z.json)。

北京时间 17:00 的训练 loss 复查覆盖至第 6246 步、累计 1,637,009,920 个有效词元，作业 `pt-r48ihzef` 为 RUNNING。逐头 SAE 与 A0 的 2,430 个训练更新通过有效词元和样本掩码 SHA256 对齐。原路由和 Common 降权两段的负载均衡损失权重均为 0，切换为第 5268 步、1,380,633,088 个累计词元。原路由最后 100 步、降权前 100 步、降权最近 100 步的同批训练语言 NLL 差（本模型减 A0）依次为 +0.005698、+0.004838、+0.005026 nat，降权最近 300 步为 +0.004156 nat。图按阶段分别计算滚动平均，保留当前两条连续训练阶段实际覆盖的范围。第 5543、5734、6116 步分别在 L6、L5、L4 的 K 另有一次 RankOne 抽取。训练轨迹与 A0 的差距有所收窄，原路由第 5268 步之后没有同时段训练记录。[训练 loss 对比](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/status_analysis/20261206T090042Z_loss/a0_training_loss.png) · [配对窗口和平台快照](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/status_analysis/20261206T090042Z_loss/metrics.json)。

## 12 月 7 日数据效率与单位更新降幅

同一 A0 1B 检查点分叉至 5B 的 15,260 个训练更新均与 A0 的样本掩码 SHA256、有效目标数和累计词元一致。固定留出评估用 1,024 段 DCLM、2,097,152 个目标。当前分支与 A0 历史前向的 EVAL token SHA256 相等，逐序列的 10 档激活计数相等。下列 95% 区间来自同一序列配对重抽 2,000 次。最低频为历史 E16 字典的第一档，567,585 次激活。

3B 时当前分支减 A0 的总体 NLL 为 +0.004497 [0.003388,0.006145]，最低频 NLL 为 +0.004829 [0.002675,0.007017]。5B 时为 +0.004115 [0.003382,0.004831] 和 +0.004816 [0.002191,0.007390]。以 A0 在 3B 的总体 NLL 3.394283 为固定目标，在当前分支的 3B 与 5B 实测点之间，按词元数和按对数词元数线性插值分别估计需 3.457B 与 3.372B。区间内的首次达标没有直接评估。

各区间均为 7,630 次更新。1B–3B 的总体 NLL 每千步下降 A0 0.050477、当前分支 0.049888。这一段包含退头、细节路升权和 Common 切换。3B–5B 的总体下降为 0.002527、0.002577，当前分支减 A0 的下降量为 +0.000050 [−0.000120,+0.000272]。最低频档分别每千步上升 0.005051 和 0.005050。这些结果是固定面板上的区间平均降幅。第 19076 步前 100 步，80.82% 的逐头门值高于 0.999。需要区分这种门值饱和与实际单次更新在留出集上的 loss 改善。

[分支固定 EVAL](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/formal_common/detail/frozen_eval.jsonl) · [A0 3B 前向回执](/data/250010109/MoE_Router/experiments/20261111_learn_forget_figures/evidence/forward_MoE_003000000000.json) · [A0 5B 前向回执](/data/250010109/MoE_Router/experiments/20261111_learn_forget_figures/evidence/forward_MoE_005000000000.json) · [最初退头冻结对照](/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk/audit_a0_1b_branch/retained_kv_heads.json)。

## 12 月 8 日暂停时的训练效果

`pt-r48ihzef` 的平台状态为 `SUSPENDED`，北京时间 12 月 8 日 00:04:39 挂起。最后一条训练记录为第 30316 步、7,946,498,560 累计有效词元。最新完整检查点为第 30000 步、7,863,661,056 词元，清单中模型及四份随机状态文件的大小核对相符。50B 目标仍未达到。持久日志末尾未见训练异常堆栈，平台回执未给挂起原因。

从共同的 1B 起点至末记录的 26,500 次更新均与 A0 的样本掩码 SHA256、目标数和累计词元一致。最后 1,000 步同批训练 NLL 当前分支为 3.269517、A0 为 3.266201，差 +0.003316。最新第 30000 步固定 32 段验证的 NLL 为 3.177172 对 3.178027，差 −0.000855。5B 之后 11 个同批 32 段验证点中，当前分支 1 个点更低，平均差 +0.004350。5B 到第 30000 步每千次更新的验证降幅为 0.007453 对 0.006961，若将终点取在第 29000 步，两者为 0.008287 对 0.008258。末点评估接近 A0，单位更新优势对终点选择敏感。

最近一次完整 1,024 段评估仍在 5B，总体与最低频档分别比 A0 高 0.004115、0.004816 nat。暂停前的记录支持末段接近 A0，稳定的数据效率及最低频档优势仍待证据。[末段训练](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/formal_common/detail/history.jsonl) · [最新验证](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/formal_common/detail/validation.jsonl) · [A0 同口径验证](/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline/runs/formal/validation.jsonl) · [检查点清单](/data/250010109/MoE_Router/experiments/1206_head_sae_branch/formal_common/detail/latest_checkpoint.json)。

## 无路由等权双路

研究者要求移除注意力 SAE 路由和专家，Common / Long-tail 各做注意力后 1/2 合并，A0 等参数，本地通过后用两节点 H100 Reserved 提训，起跑观察至多一小时。预测是保住 16 个原生头且仅训练 NLL 会降低旧逐头路由版的结构损失；独立给窄 Common 半数权重亦可能造成比旧版更大的即时扰动。按冻结同题零步及同词元 A0 留出评估判别。[研究 Anchor](../../problem_anchors/04_independent_qk/anchor_cn.md#无路由的-common-与-long-tail-等权双路) · [执行协议](no_router_dual_protocol_cn.md)。

冻结 A0 1B 的 Q/K 输出谱基分别取前 16/14 维，观测这次固定谱基、等权双路的整体效应。实现保留 507,988,992 个训练参数，改造 L4–L7，保留 16 Q / 8 KV 和相同 DCLM 有效目标。首个本地微批 16 触发 MIG allocator 错误，留存 traceback。改用本地微批 8，依次跑两步并重启再跑 1 步，三步目标指纹与 A0 一致，两支路 Q/K 梯度非零、最大保留显存 24.86 GiB。A0 1B 与改造后零步同样本 NLL 为 3.73772 与 3.99734（8,192 目标）。原生 65,536 目标小验证的零步 NLL 为 3.67802 与 3.93230，烟测三步后为 3.85017。仅用于记录切换代价及工程状态。[实现](/data/250010109/Research_System/Projects/small-model-moe/code/1208_no_router_dual_attention/split_model.py) · [本地验收](/data/250010109/MoE_Router/experiments/1208_no_router_dual_attention/receipts/local_qualification.json)。

原 `pt-r48ihzef` 已暂停，两节点已删除，账号在 share 池无正在运行或启动中的作业。空闲 H100 Reserved 快照由 2 到 0。按两节点共两张提交唯一正式任务 `pt-2jtdn5eq`，用梯度累积保持 A0 每更新 262,144 有效目标。开始一小时启动观察。[执行回执](/data/250010109/MoE_Router/experiments/1208_no_router_dual_attention/receipts/execution_certificate_pt-2jtdn5eq.md)。

`pt-2jtdn5eq` 受理后约 9 分 21 秒进入 RUNNING，启动监督在第 3830 步结束。两个 worker 各用一张独立 H100，平台两者 Host IP 相同，两个容器之间 GDRDMA 通过。从 A0 1B 恢复后，两进程数据游标和 RNG 核验通过。正式步前后的固定 65,536 目标验证 NLL 为 3.932245 → 3.801491（10 步、2,621,440 个训练目标），A0 1B 为 3.678018。首 10 步逐步样本指纹和有效词元与 A0 相等，平均训练 NLL 3.945155 vs 3.788080（+0.157075）。起跑累计 1,003,670,016 有效目标。记录初始损失与早期恢复，完整长尾评估在 3B 等里程碑。[起跑与配对回执](/data/250010109/MoE_Router/experiments/1208_no_router_dual_attention/receipts/execution_certificate_pt-2jtdn5eq.md)。

### 12 月 9 日 3B 留出评估与 4.329B 进度

北京时间 15:58，`pt-2jtdn5eq` 平台为 RUNNING，两个 H100 worker 仍在运行。只读审计截在第 16515 步、4,328,807,936 累计有效词元。完整恢复检查点第 16000 步、4,193,803,776 词元，清单的状态、两个 RNG 和状态文件大小均核对通过。1B 分叉以来 12,699 次更新的目标掩码、有效目标、累计词元和当步学习率均与 A0 一致。

累计 3B 的固定 1,024 段评估，等权双路减 A0 的总体 NLL 为 +0.006790 [0.006058, 0.007597]，最低频 SAE 档为 +0.008271 [0.005936, 0.010703]。总体分母为 2,097,152 个目标，最低频分母为 567,585 次参考 SAE 特征激活。两实验分支与 A0 的评估词元哈希及逐段分档计数一致，95% 区间按 1,024 段配对重抽 2,000 次。同 3B 下，等权双路相对上一版逐头 SAE 路由的总体和最低频差为 +0.002293 [0.000860, 0.003319] 和 +0.003442 [0.001091, 0.005792]。两版本改动多项架构选择，只作整套配置对照。

固定 32 段验证的双路减 A0 差值从 1B 切换时 +0.254227 缩为 1.048B 的 +0.027660、1.310B 的 +0.010671、3B 的 +0.005246 及 4.194B 的 +0.001478。1.310B 至 3B 的区间平均 NLL 每千更新降幅为双路 0.042319、A0 0.041478。最近 1,000 次同批训练双路 NLL 为 3.354543、A0 为 3.350269，差 +0.004274。结果支持模型迅速适配初始扰动，3B 完整总体及最低频尚未达到 A0 同词元质量。5B 完整留出尚待运行到位。

[同词元审计](/data/250010109/MoE_Router/experiments/1208_no_router_dual_attention/receipts/20261209_same_token_status.json) · [完整验证](/data/250010109/MoE_Router/experiments/1208_no_router_dual_attention/formal/frozen_eval.jsonl) · [A0 3B 前向回执](/data/250010109/MoE_Router/experiments/20261111_learn_forget_figures/evidence/forward_MoE_003000000000.json)。

北京时间 12 月 9 日 16:09，按研究者要求为 `pt-2jtdn5eq` 在运行目录写入停机标记。第 16686 步、累计 4,373,634,560 个有效目标保存后正常执行训练器的预定退出流程。平台于 16:09:54 将退出码 75 记为 `FAILED`，两个 worker 均处于终止状态。持久指标末行与检查点步数及词元相等，状态文件和两份 rank RNG 的 SHA256 已逐一复核。完整留出结果停在 3B。[已验证的停机检查点](/data/250010109/MoE_Router/experiments/1208_no_router_dual_attention/receipts/stop_checkpoint_verified_pt-2jtdn5eq.json) · [平台终态](/data/250010109/MoE_Router/experiments/1208_no_router_dual_attention/receipts/platform_user_stop_pt-2jtdn5eq.json)。
