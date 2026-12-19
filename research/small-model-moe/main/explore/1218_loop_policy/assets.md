# 权重、代码与可复查的证据

[探索日志](log.md) · [决策表](decisions.md) · [协作源](../../../../../Projects/small_model/users/HengjieCao/code/loop/) · [分析入口](../../../../../Projects/small-model-moe/code/1218_loop_policy/) · [本次只读检查与输出](/data/250010109/MoE_Router/experiments/1218_loop_policy/)

## 目标配方

协作仓 main 快进检查后仍为 65131decb31d7978c53905b3a068a222ce805722。已有未跟踪 tree 字节码和 tree_moe_report/report.pdf 保持原样。核对了[恒杰 V6 报告](../../../../../Projects/small_model/users/HengjieCao/docs/12-17-Looped_Transformer_V4_V5_V6架构跃升与Qwen3极限加速比实证报告.pdf)第 1、7 页及 [V7 进度](../../../../../Projects/small_model/users/HengjieCao/docs/12-18-Loop_V7_学习率窄扫与架构并行探索进度报告.md)第 2、5 节。V6 的训练平台为两台各 8 卡 NVIDIA RTX PRO 5000，V7 B 记载第二节点。没有证据把它们映射到创智 PPU 小机。

| 目标 | 已确认 | 可做与缺口 |
|---|---|---|
| V6 d640 | [训练器](../../../../../Projects/small_model/users/HengjieCao/code/loop/train_d3_v6_ceiling.py)第 43、566 行将最终 state_dict 写到训练环境 /root/tree_moe/loop/results_d3_qwen3/D3_v6_d640_iso440m.pt。6000 步 × 128 × 1024。 | 未取得这份权重。还需匹配 cfg、版本、分词器和验证数据。不能据代码断定磁盘仍有文件。 |
| V7 B | [v7_lr.py](../../../../../Projects/small_model/users/HengjieCao/code/loop/v7_lr.py) 71–125 行调用 V6LeanLoopLM。每臂 1500 步，196,608,000 输入位，196,416,000 个移位目标。GPT-2 BPE，词表维度 50,304。训练环境 /root/tree_moe/lm/data_2b/ 下 train.bin、val.npy、tok_bucket.npy。 | [四个 JSON](../../../../../Projects/small_model/users/HengjieCao/code/loop/results_v7/)均有结果。脚本只保存 JSON。中间 1024 行，终点 4096 行，整体与尾 1% 依次为 base 3.748745 / 7.779908、experts 3.714814 / 7.714484、embedding 3.674669 / 7.315883、lr10 3.642624 / 7.309407。优化设置不同，不能归因于 KV。 |
| V7 A | [候选实现](../../../../../Projects/small_model/users/HengjieCao/code/loop/v7_arch.py)含 U-Net 分支。 | 进度稿称当时未启动，不能作为实测过的 V7 B。 |

实际代码索引。V6 78–164 行定义模块，195–222 行掩码和投影，224–296 行执行图，374–392 行配置。[Token Mixer](../../../../../Projects/small_model/users/HengjieCao/code/loop/loop_l1_v4_explore.py) 122–143 行，[MoE](../../../../../Projects/small_model/users/HengjieCao/code/loop/train_qwen3_vs_loop.py) 105–207 行。L0 另有 score softcap 12，body 没有这项裁剪。每轮独立归一化、焦距与路由参数，不能把共享 Q/O 说成所有参数共享。共享专家按阶段出一个向量，另有逐轮标量门。224 个专家共享于所有轮次。偏置只参与选出集合，选中后用原 sigmoid 分数归一。

每次写入一个 K 与一个 V 的体积为 2 × 4 × 128 × 2 bytes，五次共 10 KiB/词。十次同规格写入为 20 KiB/词。报告的约 91% 相对 112 KiB/词的 28 层参考。该算法只盘点五组等长 BF16 张量。前向保留 V 列表、当前 K、融合 V 和 TokMix 历史。实际增量解码驻留、峰值和速度需单测。

## 现有替代物

| 资产 | 核验范围与边界 |
|---|---|
| [K1 本地重建](../../../../../Projects/small-model-moe/code/1211_history_readout_routing/model.py) | [目录](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/)中 seed0、1 × A0、1、2 × 500、1000、2000、3000 均有文件。本轮对 seed0/A0 的 1000、3000 及 seed1/A0 的 3000 做严格校验与加载。两阶段分别 32.704M、98.112M 有效训练目标。原始实现 b4afee2，重建内核与数据。[元数据](/data/250010109/MoE_Router/experiments/1211_history_readout_routing/data/meta.json)含 Gemma tokenizer、重映射 16,384 词、DCLM，长度 512。首桶 57 个 ID 含 0 号未知词，尾桶 2292 个 ID，分界按训练概率质量。 |
| K1 计算差别 | 宽 512，8 头 × 64，L1–6 每轮写入，L6–9 共同读取 6 个带槽嵌入及偏置的地址库。每槽同位 V 融合和 V0 旁路，末轮后另有原生 ahead=0 读出。A0 额外路由语境输入为零，仍能经残差影响专家。跨轮共享 32 个 routed 专家，每轮 softmax 取 4，无 Shared Expert。主测无跨文档 attention 屏蔽，沿用原打包行因果前向。文档约束只用于选行、合并配对与重复分组。 |
| [已存诊断](/data/250010109/MoE_Router/experiments/1211_loop_mechanisms/) | K1 与 R4 有冻结面板、同词证据、历史错配和梯度对照。[R4 复用](/data/250010109/MoE_Router/experiments/1216_loop_refresh/)为 51k 单头、4096 输入位。不能把这几套指标当成 640 宽版本的激活。未找到可替代 V6/V7 逐层重放的缓存。 |
| 创智团队盘 | 使用本机 inspire-ppu skill，inspire-desktop 工作区，经已运行的 small-0 只读核对。共享根 /inspire/wulan-hdda1/project/ultra-low-precision/public/。在已查的 Hrj、looped-layer、odt/qwen3_rankone 等目录、当前节点相应路径和本地协作源未定位目标权重。没有遍历其他实例的本地盘。临时连接结束已恢复原连接重试。 |
| 睿钧既有实验 | Hrj/SAE_Analysis/Result 的 loop13_loop、loop13_stack 各有 1213–1215 三个 .pt，46,156,466 / 109,126,418 字节。DCLM 98.304M、8192 BPE、宽 512、长 512，六次 Dense 共享或分层。looped-layer/runs 的 std6-next 和 std6-unetmixtok-next 各有 step 40000 权重，宽 1024，GPT-2。核过文件与读取脚本，本轮未加载它们。 |
| 其他材料 | [振东目录](../../../../../Projects/small_model/users/zdhuang/)是接入材料。[睿钧旧报告](../../../../../Projects/small_model/users/ruijunHuang/tree_moe_report/report.md)是树形路由。共享盘 Hrj/moe_dual_1217 报告的首词与完整答案口径不同。odt/qwen3_rankone 的矩阵比较没有核实作者，不能当作振东的激活干扰证据。 |

## 睿钧反例复核

[来源与提取](/data/250010109/MoE_Router/experiments/1218_loop_policy/hrj/provenance.md) · [变换实现](/data/250010109/MoE_Router/experiments/1218_loop_policy/hrj/code/kv18/tune.py) · [原比较](/data/250010109/MoE_Router/experiments/1218_loop_policy/hrj/result/kv18/comparison.csv) · [本次配对表](/data/250010109/MoE_Router/experiments/1218_loop_policy/hrj/paired_summary.csv) · [第二次留出](/data/250010109/MoE_Router/experiments/1218_loop_policy/hrj/result/kv18/grid_eval.csv) · [先前比较](/data/250010109/MoE_Router/experiments/1218_loop_policy/hrj/Loop%20Analysis/result/field17/kv/summary.json)

kv18 的 XSum 256 篇不与首批重复。每篇取已有 256 词前缀。预填最后 16 个 Q 对全部已知前缀打分。每头保留 n−1 个高分地址，剩余位置用同一配比汇成一个 K 和 V 并加熵偏置。分别评估正文续写 16 词与摘要 16 词。每层位置额度总和固定 504 / 1536。

| 分配 | 各轮保留数 | 相对均分的 ΔNLL |
|---|---|---:|
| 后段压得重 | 256、128、64、32、16、8 | +0.05404 |
| 前段压得重 | 8、16、32、64、128、256 | +0.02931 |
| 均分 | 各 84 | 0 |
| 中段多留 | 24、68、160、160、68、24 | −0.01651 |

三颗 Loop 种子先按任务、种子平均，再按文档重采样。后段重压减前段重压为 +0.02473 [0.01545, 0.03380] nat，正文 +0.03535，摘要 +0.01411。种子单列为 −0.01657、+0.02682、+0.06394。区间没有计入种子不确定性。中段多留的 KL 比均分高 0.00411。第三批 ΔNLL 相对完整缓存，后段重压 0.11592、前段重压 0.08714、均分 0.05877、中段多留 0.04157，另有搜索方案更低。中段多留并非最优定理。

field17 用 512 行、128 前缀、64 后续、192 / 768 预算。按 32 条校准查询的删除代价保留，其余平均池化并加数量偏置。后段重压与前段重压分别 4.27809 和 4.27973，完整模型 4.25071，差 −0.00165 [−0.00336, +0.00013]。这是原表复核。数据、压法和预算同时改变。不能定位反转原因，也不能把组会口述与 kv18 视为同一设置。[同义比较](/data/250010109/MoE_Router/experiments/1218_loop_policy/hrj/SAE_Analysis/Result/loop13_brief.md)中间轮 V 改写判别优势相对首末差 −0.0080，区间跨零。位置有价值不能推出该轮专做摘要。
