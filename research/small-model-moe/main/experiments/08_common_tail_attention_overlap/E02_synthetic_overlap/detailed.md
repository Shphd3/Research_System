# E02｜显式更新重叠的执行证据

[论文式报告](summary.md) · [冻结 Protocol](protocol.md) · [日期日志](../../../explore/1211_common_tail_synthetic_overlap/log.md) · [Anchor](../../../problem_anchors/08_common_tail_attention_overlap/anchor_cn.md)

## 输入与代码来源

| 来源 | 证据 |
|---|---|
| 确认的理论 v1 | 附件原件 SHA-256 为 6fc18e5c194f27af53f00e3d864078313968b9c7f137cf38ad984ecb9bd14557。数据、分组、风险和优化器来自第 2–9 节。 |
| E01 交接 | “复算入口”提供独立标量递推。本轮扩展为逐步输出和八条件。原件 SHA-256 为 2c2fa37c17fc24633c53d01efdd41b271d9f0b0d18086dbc11904bee2e865c4a。 |
| 同题旧稿 | 《共享与分离注意力的长尾学习效率》数值复现附录提供两种批量和四个种子。具体抽样流按本轮代码生成。 |
| 恒杰 12-09 Softmax 竞争报告 | 第 2 节以 32 个候选位置、12 种稀有身份定义合成数据，随后比较 SGD、AdamW、QK 归一化等。目标是正确位置的随机 Value。兼容的完整输入、Softmax 加权 Value 与实际专家样本均值已经在 v1 中定义。 |
| 恒杰代码 | 子仓库 Projects/small_model 的 b4afee2 及 12-09 前后提交。users/HengjieCao/code/loop 下可见的是 Loop、KV Softmax 诊断和状态机合成脚本。Drive 的报告同目录也未发现代码文件。纳入本实验的实现保留在独立目录。 |

[理论 v1](/root/.codex/attachments/52854b6b-6ffc-4eb2-b368-1f0b8344b6d2/共享与分离长尾学习效率_v1.md) · [E01 交接](../E01_uncentered_v1_measurement/2026-12-11_v1推导复核与E01实测交接.md) · [恒杰 12-09 原报告](https://drive.google.com/file/d/150ehrHfiGWdB9SI6Yjm7aDai-vT0Sy8u/view) · [代码](/data/250010109/Research_System/Projects/small-model-moe/code/1211_common_tail_synthetic_overlap/README.md)

## 运行结果与合规核查

| 阶段 | 实际记录 | 核查 |
|---|---|---|
| 标量总体梯度 | 八组均达标。最长 52,202 步。精确 \(A=-0.016\) 与 E01 未舍入输入的主条件首达相同。 | 四个参考步数完全复现。 |
| 显式构造预检 | 展开 4,096 条完整样本核查聚合。核查三种梯度与位移情形、450 个公共敏感坐标、空批和 D1 输出容量。 | 最大实测有效位移误差 \(2.90\times10^{-16}\)。 |
| 总体梯度自动微分 | 八组全部完成。正式轨迹共用冻结配置。 | 首达步完全对齐，逐步逐簇风险最大差 \(2.30\times10^{-14}\)，终点公共输出增益全为 1。 |
| 有限批量自动微分 | 8 条件 × 2 批量 × 4 种子。64 条轨迹全部首达，无右删失。 | 逐条核实首达前所有记录的风险超阈值，首达时 90 簇均达标。八个计数流逐批总数核对，M1 专家样本数和空批逐项重算。 |
| 记录完整性 | 8 个总体梯度 TensorBoard 事件文件和 64 个随机训练事件文件，八份批次计数。 | 逐次核实事件首达步及有限批量的最后样本刻度。主运行源码与配置哈希匹配。 |

实验使用本地 CPU，单 PyTorch 线程。训练采用 FP64。PyTorch 版本为 2.3.0a0+6ddf5cf85e.nv24.4，NumPy 为 1.24.4。使用两阶段正式启动。总体梯度通过后启动有限批量。历时仅用于运行回执。

首次预检发现旧 TensorBoard 与宿主 Protobuf 的兼容问题，使用 Python Protobuf 实现恢复。逐条样本预检发现整数计数相除的精度退回单精度，修为双精度。随后修复训练数值写出时的计算图引用。以上修正均在第一次正式总体梯度及随机训练前完成。所有正式条件与冻结 Protocol 一致。

## 原始证据

- 标量复算的 90 簇逐步风险与终点状态。压缩包含参考终点表。[标量数据目录](/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap) · [参考终点](/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap/reference_endpoints.csv)
- 自动微分核查、QK 裁剪、实测位移、解析梯度、D1 风险下界。[核查记录](/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap/audit.json)
- 总体梯度和有限批量的终点参数、逐步风险、实际参数位移和 QK 缩放。有限批量子目录含每个种子已经使用的样本直方图。[总体梯度原始结果](/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap/population) · [有限批量原始结果](/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap/finite) · [逐种子终点](/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap/finite/endpoints.csv)
- 四个种子的成对倍率及图 1 的输入曲线。图 1 使用批量 4,096，在一张坐标图上呈现 6 个固定分差的 D10 条件和 M1。逐一核对了图中 28 个种子终点。[配对统计](/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap/statistics.json) · [绘图数据](/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap/figure_curves.csv) · [首达点](/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap/figure_first_hits.csv)
- 对原始轨迹、种子、批次频率、源码哈希和 TensorBoard 的独立核对。[验证回执](/data/250010109/MoE_Router/experiments/1211_common_tail_synthetic_overlap/verification.json)

研究者可据此决定将哪些合成实验数值纳入理论稿。证据和报告对应 v1 的双位置构造。
