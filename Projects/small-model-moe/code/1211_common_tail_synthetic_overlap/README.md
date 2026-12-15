# 双位置 Attention 的显式重叠实验复现

本目录实现理论 v1 的活动坐标、两位置 Softmax 和显式冻结更新。配置列出八个 D10/M1 条件。D1 的输出秩下界在预检中单独核查。运行只需 CPU，无模型权重、语料或网络输入。

## 运行

在此目录用 Python 3.10 或更新版本。已执行环境是 NumPy 1.24.4、PyTorch 2.3.0 系列、Matplotlib 3.8.4、TensorBoard 2.9.0 与 Protobuf 4.24.4。安装依赖时可用标准 CPU 版 PyTorch。TensorBoard 2.9 与较新 Protobuf 共用时，下列环境变量使其采用兼容的 Python 实现。

```bash
python -m pip install -r requirements.txt
python reference.py --out ./run_artifacts
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python run.py --out ./run_artifacts
python analyze.py --run ./run_artifacts --figures ./run_artifacts/figures
```

`run.py` 可用 `--stage smoke`、`--stage population`、`--stage finite` 分别执行三个阶段。省略 `--stage` 则依次运行。总体自动微分阶段会比较每步所有簇的风险，并断言八个条件的首次达标步与独立 NumPy 递推一致。随机阶段只有尾部样本生成使用随机数。固定种子和批量通过 NumPy 的 SeedSequence 派生各自的 PCG64 流。同一批量、同一种子下，所有模型条件共用批次。不同 NumPy 版本重跑时应优先核对实际样本直方图与逐种子结果。

## 读取结果

| 文件 | 含义 |
|---|---|
| `config.json` | 冻结的分布、批量、种子、模型条件和阈值 |
| `reference_summary.json`、`reference_*.npz` | 标量首达结果、逐步 90 簇风险及终点状态 |
| `audit.json` | 解析梯度、自动微分、参数位移、逐样本等价和 D1 容量核查 |
| `population/summary.json`、`finite/summary.json` | 每条轨迹的达标步、样本数、终点风险、Common 误差、QK 缩放和空批统计 |
| `population/trace.npz`、`finite/trace.npz` | 逐步记录。按 `trace[step, run, field]` 取值，轨迹顺序与对应 `summary.json` 相同。各轨迹只读取至自己的 `steps_observed`。`QK_block_scale` 第 0 行对应第 1 次更新，M1 记录九个专家，D10 的单块缩放重复放在九列 |
| `finite/hist_B*_seed*.npz` | 每个批量与种子的真实计数，轴为更新前批次、簇、四种符号组合。符号顺序为 `++,+-,-+,--`，一行全簇计数之和等于该批量。一个条件只使用截至自身首达的计数前缀 |
| `*/end_states.npz` | 各轨迹的终点参数、簇风险和 Common 预测增益 |
| `*/tensorboard/` | 总体风险、训练目标及样本暴露，逐步原值以 NPZ 为准 |
| `statistics.json`、`figure_curves.csv`、`figure_first_hits.csv` | 配对统计、图中曲线和 28 个首达点。论文单图使用批量 4096 的轨迹 |

总体梯度的等效样本数按 v1 的 4096 样本/步换算。随机训练的样本数是实际全局批量乘完成更新数。每条样本有两个位置和一个向量目标。`pre_step_global_sample_loss` 每步按该批全局样本等权计算。`pre_step_sgd_objective` 在 M1 中是非空专家条件均值之和。D10 使用同一个全局均值。空专家的参数位移为零。报表的种子间标准差按样本标准差计算。

符号计数压缩保持批内真实频率与事实符号波动。簇内方向复用同一组活动坐标，公共预测已固定，因此生成其余独立字段后逐条计算与计数聚合具有相同梯度。代码在预检中展开了 4096 个带这些字段的样本核查该等价。

## 来源

总体梯度的独立实现改自《2026-12-11_v1推导复核与E01实测交接.md》“复算入口”。双位置输入、风险、参数块和步长依《共享与分离 Attention 的长尾学习效率》v1。四个种子沿用同题旧稿《共享与分离注意力的长尾学习效率》数值复现附录。本轮的显式重叠、自动微分与批次计数代码位于本目录。
