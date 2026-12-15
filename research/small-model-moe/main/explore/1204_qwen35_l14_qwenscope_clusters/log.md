# Qwen3.5 L14 残差的官方 Qwen-Scope 特征簇检验

[研究 Anchor](../../problem_anchors/03_spectral_attention_training/anchor_cn.md) · [先前 L15 归一化输入测量](../1204_attention_cluster_hypothesis/summary_cn.md)

<a id="preregistered"></a>

## 2026-12-04 11:36　预注册与执行（北京时间）

研究者要求改用 Qwen3.5‑2B‑Base 和官方 Qwen‑Scope L14 resid_post 32K Top‑50。冻结两套权重。L14 残差直接进入 L15 full attention block，先经过该层原生输入 RMSNorm 才送入 Q/K 投影。使用官方 README 的原始编码和解码公式，校验中心化重建方差、decoder 列范数和 Top‑50 系数符号。复用旧实验的发现 16,384 篇、独立重建 4,096 篇、留出 16,384 篇与原生 64+1 词元。原实验只读。只用本机单张 H100 MIG 和 CPU，无远端作业。

- 仅发现集以文档覆盖 >20% 定 Common，再用同词位 PPMI 聚类。在足够支持的特征中选择高支持锚，加同词位条件频率补归属。独立重建后用最优标签对齐测一致率，对照同频同能量分层打乱；8/32 两尺度分别记录。竞争解释是匹配频率后仍只反映分组大小或分组算法偏置。
- 低秩用发现集簇条件 PCA 在留出测 90% 能量所需维数，比较共享全局基、三种同大小同频同能量的乱组。以 8/32 组残差空间的 r90 低于匹配乱组且 r=64 能量差的 480 次配对文档区间为正作为支持证据。固定原生 L15 输入 RMS 缩放再测 Q/K，逐项核对线性分解和投影。低秩指在当前条件下能量集中，训练收益不在本轮判据。
- 独立性以组内系数平方和占所有已归属非 Common 能量 ≥10% 为命中。覆盖 80% 计最少组数，零分母计零组。实测联合命中和边际概率乘积相比较，报告 Lift、φ、频率档中位与 IQR。明显偏离 Lift=1 的组对削弱独立假设；同一个总能量分母可能贡献负依赖。
- 频率每口径以发现集定排名并拟合 Zipf 与指数，两者各两个自由参数。留出 ΔNLL=Zipf−Exp，1,000 次按语料源文档重采样。区间全正判主口径未通过，全负支持相对指数更贴合，跨零为未定。OR、Top‑1、归一化能量份额作为表中备查。
- 注意力干预只做 8 组。原生概率复算需要 TV < 0.01。固定原生输入及头内 Q/K 归一化尺度，四类打分穷尽且不重叠：含 Common 优先入 Common，以对应固定归一化删除 Common 的全部打分变化。其余含 SAE 余量入 Residual，剩余按专用簇同组与跨组拆分。保留归一化内积与相对 RMS。检索比较原生、冻结分簇 Softmax、删 Common、等范数随机删除。若原生复算或重建守恒不通过则先校准，再继续干预。

[输入访问快照](/data/250010109/MoE_Router/experiments/1204_qwen35_l14_qwenscope_clusters/input_access.json) · [代码](../../../../../Projects/small-model-moe/code/1204_qwen35_l14_qwenscope_clusters/) · [运行目录](/data/250010109/MoE_Router/experiments/1204_qwen35_l14_qwenscope_clusters/)

- 本机 H100 MIG 启动抽取，使用运行目录记录的 Torch 2.8.0/CUDA 12.8、Transformers 5.3.0 与 BF16 模型。发现和独立重建 split 已原子保存。发布留出 split 之前首个进程收到 SIGTERM，按同权重、同词位、同代码单独重跑留出，前两 split 保持首次产物。没有将部分数组用于正式结果。[恢复回执](/data/250010109/MoE_Router/experiments/1204_qwen35_l14_qwenscope_clusters/extract_official_recovery.json)

## 完成与核验

完整留出 1,048,576 个词位已恢复。重建方差解释率 79.89%，原生 L15 概率复算平均 TV 0.00571。所有数组核验通过，打分与 PCA 使用同一版冻结特征、组归属和逐词位尺度。频率、独立与打分用全留出。PCA 沿用前轮抽样，每篇随机固定两个词位，共 32,768。FP64、三乱组及 480 次文档重采样已完成。

残差 8/32 簇 r90 为 398/159，匹配乱组 566/228，条件低秩通过。≥10% 能量口径下，32 簇高高、低低、高低频的中位 Lift 为 0.75、0.70、0.51，激活独立未通过。8/32 簇主口径 Zipf 的留出交叉熵差为 +0.000960/+0.000135，95% 区间均为正。注意力专用跨簇与同簇项的相对 RMS 为 20.1%/21.3%。删 Common 后，低频重复上下文的正确来源注意力由 33.75% 降至 14.84%，等范数随机删除后为 31.28%。

[组会四图读图稿](figures/readout_cn.md) · [完整摘要](summary_cn.md) · [图表核验](figures/verification.json) · [抽取完整性核验](/data/250010109/MoE_Router/experiments/1204_qwen35_l14_qwenscope_clusters/qwen35/extraction_payload_validation.json)

[输出资产访问核验](../../../../../assets/checks/access_snapshot_20261204_qwen35_l14_qwenscope_clusters.json)

<a id="decoder-direction-rank"></a>

## 2026-12-04 13:29　簇内 decoder 方向低维性补测（北京时间）

[研究 Anchor](../../problem_anchors/03_spectral_attention_training/anchor_cn.md#decoder-direction-rank-evidence)。研究者要求将测量单位改为每个 feature 的 2,048 维 decoder 向量，并检查低维是否只是簇中 feature 数不足的结果。本次沿用冻结的官方 32K Top-50 L14 字典和发现集 8/32 簇标签，仅 CPU 读取 decoder 和分组结果。登记输入 `analysis_qwen35_l14_qwenscope_clusters_20261204` 与 `sae_qwenscope_qwen35_2b_base_top50` 已通过严格路径检查。

预先指定 8 簇为主判据，逐簇核实 feature 数是否超过环境宽度 2,048。32 簇作为细粒度复核，显式给出样本数造成的秩上限。主指标为近单位 decoder 原向量的未中心化谱 r90，另报中心化 PCA r90。竞争解释是组容量和频率/能量构成已经足以产生相同压缩。沿用 10 个频率档 × 4 个档内能量档，进行 8 次分层标签置换，逐簇保持成员总数及各档计数。若实际组所需维数系统低于匹配组，则支持字典方向超出容量效应的能量集中；相近则仅保留此前的 token 条件低秩结论。

执行使用 [decoder_rank.py](../../../../../Projects/small-model-moe/code/1204_qwen35_l14_qwenscope_clusters/decoder_rank.py)，FP64，8 次匹配置换，随机种子 120423，两线程 CPU。源数据为[原运行目录](/data/250010109/MoE_Router/experiments/1204_qwen35_l14_qwenscope_clusters/)内的 `qwen35_decoder.npy`、8/32 簇发现集标签及频率/能量记录。输出到本记录的 `decoder_rank/`。单独用直接 SVD 检验了两种矩阵长宽比下的中心化和未中心化计算。

CPU 补测完成，复核逐簇与逐次置换 CSV 共 80 条和 720 条。未中心化 SVD 主结果：8 簇逐簇 2,434–3,791 个 feature，均超过环境宽度 2,048；r90 为 657–970（中位 867.5），匹配置换中位 r90 的跨簇中位为 980.25；逐簇相对匹配中位减少 6.4%–29.4%（中位 10.9%），8/8 低于各自全部 8 次置换。前 256 维保留字典方向平方能量的中位为 55.8%。中心化 PCA 的 r90 中位 871，逐簇降幅中位 10.7%，仍为 8/8。

32 簇逐簇 302–1,470 个 feature，秩上限受成员数约束。主口径 r90 为 210–651（中位 368.5），匹配置换中位 r90 的跨簇中位为 431.25，逐簇降幅中位 14.2%，32/32 优于各自全部 8 次置换。中心化 PCA 的逐簇降幅中位 13.6%，仍为 32/32。报告比较使用这 8 次置换的观测分布，不将胜出簇数转为显著性检验。

实际分簇的 decoder 方向存在超出容量效应的能量集中。8 簇仍需 2,048 维的 32%–47% 才能保留 90% 字典方向能量，不能将此前真实文本条件 r90=398 解释为字典本身的压缩宽度。[逐簇结果](decoder_rank/decoder_rank_by_group.csv) · [逐次置换原表](decoder_rank/decoder_rank_all_runs.csv)

展示按原论文图风格合并为一页柱状图，左为 8 簇逐组，右为 32 簇按 feature 数排序并标出成员数造成的秩上限。每簇按 2,048 维计全宽，加总为 6,790 / 16,384 和 12,030 / 65,536。已检查渲染、字体嵌入、PDF 单页矢量和 PNG 分辨率。[PDF](figures/05_decoder_direction_rank.pdf) · [PNG](figures/05_decoder_direction_rank.png) · [读图说明](figures/readout_cn.md)

按研究者确认的簇内口径修订图 05。8 与 32 簇均逐簇并排展示相同分母下的真实簇和匹配随机组，逐柱标注维数与占比。[新版 PDF](figures/05_decoder_direction_rank.pdf)

<a id="token-domain-affinity"></a>

## 2026-12-04 13:44　簇与真实词位的领域偏好（北京时间）

[研究 Anchor](../../problem_anchors/03_spectral_attention_training/anchor_cn.md#token-domain-affinity)。继续使用冻结 Qwen3.5-2B-Base L14 官方 32K SAE、8/32 簇及 16,384 篇独立留出。用发现集 ≥10% 非 Common 已归组能量的命中频率固定簇排名，最高四分位/最低四分位分别为高频/低频。留出检查每个组与当前 token 的匹配，单独记录全文规则领域、物理语料来源、词元表面类型和具体 token ID。基准比较为领域内命中率 / 全留出命中率，带文档聚类误差；同时报告该领域占该簇所有命中的比重。对有领域重叠的常见词元，按同 token ID、位置区间和来源做匹配，区分词元组成和同词元上下文差异。若某簇在匹配前高富集但匹配后收敛到 1，优先解释为词元组成；若配对仍偏离，考虑上下文调制，并用来源、位置和例子核对。只做 CPU 落盘数据分析，无模型前向、训练或改动输入。输入 `analysis_qwen35_l14_qwenscope_clusters_20261204`、`analysis_qwen_pair_l15_preqkv_sae_cluster_hypotheses_20261204`、`model_qwen35_2b_base` 严格路径检查通过。

执行入口 [token_domain.py](../../../../../Projects/small-model-moe/code/1204_qwen35_l14_qwenscope_clusters/token_domain.py)，原文领域和格式标注见 [token_domain_metadata.py](../../../../../Projects/small-model-moe/code/1204_qwen35_l14_qwenscope_clusters/token_domain_metadata.py)。读取旧面板 `input_fresh.npz`、原文索引、官方 L14 `energy_overlap_groups{8,32}.npz` 与频率表。三路原文资产 `data_dclm_global01_local0_shard1_jsonl_20261121`、`dclm_crosscoder_selected_raw_1b_candidates_20261013`、`dclm_raw_holdout_global02`。领域优先参考站点或 URL 路径，然后用多条一致的文本信号；独立报告前缀语域。不确定领域保留为未分类。词元榜单用随机种子 120424 的文档两半分别挑选与复核。输出存 `token_domain/`。

完成 16,384 篇原文重读并逐条核验原文校验值、64 词元校验值和 65 个原生词元 ID。能量命中总数逐簇回对前序频率表。领域和前缀语域、表面类型、来源四种切分的词位总数均复核为 1,048,576。领域表带文档聚类区间，同词元匹配在有共同支持的位置作描述性比较。另跑两折 token-ID 频率基线，保存 222 条验证半集的短上下文。8/32 簇尾部可见强词元触发和格式偏好，32 簇 R30 对参考资料的 3.37× 仍在同词元匹配后见 2.04×，其中所查 ` from` 的 81 次命中集中于 Wikipedia 重定向模板。R32 社区问答的 1.26× 在匹配后为 1.04×。结果对领域主题解释设限，并给上下文路由留下词元 ID 对照。[读图与结论](token_domain/readout_cn.md) · [源数据及图](token_domain/)

<a id="ntp-context-pairs"></a>

## 2026-12-04 14:22　同词元自然语言反事实

[研究 Anchor](../../problem_anchors/03_spectral_attention_training/anchor_cn.md#ntp-context-pairs) · [测前假设与判据](ntp_context/design_cn.md)。研究者授权启动配对测量。固定查询位置的原生 token，改变可读的前文绑定，分开测 8/32 簇几何、下一词候选和簇分量交换。将手工自然语言配对视为机制诊断，保留同义改写与模型未双向答对的样例。模型与官方 SAE 冻结，冻结分组直接从前轮读取。严格路径核验 `model_qwen35_2b_base`、`sae_qwenscope_qwen35_2b_base_top50`、`analysis_qwen35_l14_qwenscope_clusters_20261204`。

执行脚本 [ntp_context_pairs.py](../../../../../Projects/small-model-moe/code/1204_qwen35_l14_qwenscope_clusters/ntp_context_pairs.py)。本机 H100 MIG，使用已落盘的 Qwen3.5 兼容 Transformers 5.3.0 环境、Torch 2.8.0，沿用原生层计算与官方 SAE。先尝试补装兼容依赖，附加软件源的 SSL 重试耗时，发现旧实验有已核验环境后直接复用。输出保存在 `ntp_context/`。

第一次启动在导入时触发本机 Torch 与非必需图像依赖的不兼容。将同项目已有的可选扩展屏蔽移到 Transformers 导入之前，复用同一权重和句子清单后完成。16 对分词对齐通过，14 对双向符合预设答案，闭店规则的两对改写失败并保留。32 簇中，两处证据 L14 残差交换中位恢复天然答案差的 89.6%，查询处为 9.5%。证据处 Common 单独交换为 42.6%，高/中/低频簇分别为 5.4%/2.7%/−0.2%。零交换误差最大 0.000006。样本为手工构造，证据位置的词元身份改变，首轮干预未隔离 Q 与 K/V。用于支撑和推翻频段分工的实例见[逐句检查](ntp_context/readout_cn.md)。

<a id="ntp-fixed-names"></a>

## 2026-12-04 14:35　证据人名固定的关系交换

[研究 Anchor](../../problem_anchors/03_spectral_attention_training/anchor_cn.md#ntp-fixed-names)。研究者要求排除前轮证据人名更换的解释。预置东门/西门、电池/线缆、早班/晚班、紧急/常规订单四类自然语言配对，各两组人名、两种措辞。配对内名字及位置、当前查询 token 和后缀完全固定，只有前文两个角色词互换，词元多重集合也相同。两种模板让正确角色出现在句中不同顺序。比较原模型两候选、各命名位置及查询的逐簇激活，并交换第一个候选、第二个候选、两处合并及查询的 L14 残差。若固定身份后交换残差仍使预测移向 donor，支持该位置携带上下文条件。比较 Common、高、中、低及等范数随机对照，以预测符号翻转和双向 logit 移动为判据。查询与双证据位置包含全部单簇交换。结果按 8 与 32 簇报告，保存未成功样例。仍需措辞和绑定泛化才能给簇命名，L14 位置干预允许多条后续路径。

严格核验 `model_qwen35_2b_base`、`sae_qwenscope_qwen35_2b_base_top50`、`analysis_qwen35_l14_qwenscope_clusters_20261204`。复用已核验 Torch 2.8.0 / Transformers 5.3 本机 H100 MIG 环境，以 [ntp_context_pairs.py](../../../../../Projects/small-model-moe/code/1204_qwen35_l14_qwenscope_clusters/ntp_context_pairs.py) 的 `--fixed-names` 运行，结果存 `ntp_fixed_names/`。

16 对均通过词元校验。9 对双向符合题意，门岗 0/4，因此保留为模型行为边界。9 对共 18 个方向，32 簇查询处完整残差、高频段、单簇 R7 分别改选 17、11、10 次。中、低、Common 和高频等范数随机均为 0。两个同名证据词位全残差为 0/18，中位移动 4.7%。证据位置在首次改动以前的向量差为 0，验证无未来词元影响。高频 R7 内两个最显眼的 feature 对应实验中两种提及顺序，在 8 簇时分别归到高频 R2 与低频 R8。详见[结果读表](ntp_fixed_names/readout_cn.md)和[逐句两向交换](ntp_fixed_names/natural_language_cases_cn.md)。

## Q/K 九项分解补测

复用[研究 Anchor](../../problem_anchors/03_spectral_attention_training/anchor_cn.md)与原全留出冻结输入。用户要求分别定位 Q/K 的 Common、专用簇及余量贡献。预测 K 的 Common 列可能比 Q 的 Common 行与原生分数更同向。沿用八簇定义和原生尺度，将中心化打分分成九个双线性项，验证九项重构和与原报告的合并值。另以冻结单侧删除检验源位置注意力，按文档给区间。资产 `analysis_qwen35_l14_qwenscope_clusters_20261204`、`sae_qwenscope_qwen35_2b_base_top50` 严格路径检查通过。

16,384 篇、1,048,576 个真实留出词位完整重放。九项分数 FP32 重构最大绝对误差 2.48e−5，含 Common 的合并带符号份额 66.106%，复现原 0.661。K Common 三项合计 54.776%，Q Common 三项合计 26.300%，配对差 +28.476 pp [28.383, 28.576]。最大单项 Q 余量 × K Common 占 25.498%，相对 RMS 56.954%。在 6,086 个稀有重复上下文查询，固定原生尺度与 V，原生、仅删 Q Common、仅删 K Common、两侧均删的正确源注意力为 33.747%、20.977%、19.747%、14.840%。K 删减相对 Q 删减差 −1.229 pp [−1.629, −0.783]。600 次配对文档级 Poisson bootstrap。固定尺度的消融仍需单独验证下一词损失。 [热图](figures/qk_common_cluster_residue.pdf) · [逐项 CSV](figures/qk_common_cluster_residue.csv)

<a id="common-pair-margin-fit"></a>

## 2026-12-09　Common 候选位置分差的概率拟合

[研究 Anchor](../../problem_anchors/03_spectral_attention_training/anchor_cn.md#common-pair-margin-fit)。复用 Qwen3.5 L15 冻结尺度和 6,086 个稀有重复上下文查询，用最近真实来源作证据。每头的主比较选去 Common 后得分最高、且后续 token 不是正确词元的较早竞争位置；另记录最近距离及同 token ID 匹配的竞争位置作为敏感性对照。候选选择只使用控制分数、位置和词元标记。保存 (M_0) 及 CC、Q Common × K 非 Common、Q 非 Common × K Common 三个分差。按文档做 80/20 固定分割，拟合 Normal、Student t、以原始分差、相对距离和 head 为条件的 Student t，比较留出 NLL、Brier、分叉和恢复率。同时报告量纲与候选选择敏感性。固定尺度重放、两位置代理，和训练期间参数变化分开。输入 `analysis_qwen35_l14_qwenscope_clusters_20261204` 严格路径验证通过。

已完成。用 `common_pair_margins.py` 在冻结缓存在原生尺度回放，3,094 篇含查询文档，共 104,184 个配对记录，FP32 打分分解最大绝对误差 2.48e−5。`fit_common_pair_margins.py` 按文档固定划分拟合及验证。主留出 618 篇、9,304 个查询×头配对，条件 Student t 负对数密度 2.151，正态基线 2.386。原本领先的 3,122 个配对中 11.7% 被反超，原本落后的 6,182 中 61.1% 被救回。改成距离最近的竞争位置时两数分别为 24.1%、36.2%。报告包含模型系数、候选敏感性和阈值计数。[结果、图和原始配对入口](common_pair_margin_fit/readout_cn.md)
