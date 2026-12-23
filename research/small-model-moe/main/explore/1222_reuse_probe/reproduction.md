# 复核 V7 初始值读出实验

[问题与测前约定](protocol.md) · [执行记录](log.md) · [本地原始数据](/data/250010109/MoE_Router/experiments/1222_reuse_probe/) · [代码](../../../../../Projects/small-model-moe/code/1222_reuse_probe/)

## 证据位置

每个检查点都用相同步数的两个模型。Base 的训练目录为 `/data/250010109/MoE_Router/experiments/1220_pair/d384`，Reuse 为 `/data/250010109/MoE_Router/experiments/1222_v7reuse/d384`。以各自的 `run_base`、`run_reuse` 下的 `weights_*.pt` 为准。只读取模型权重、输入与源代码快照，不读取优化器。时间轴每步 128 行，每行 1023 个有效目标。线上评估读取两份任务日志，截止各自第 15000 步。

- `{arm}{step}_p012.npz` 中 targets 为每行五组目标数。native 最后一维是 NLL、组概率项、组内项、全词表排名、Top-1、Top-5、组内排名、组内 Top-1、组内 Top-5。每个单元存该组的行内总和。switch、at3、at6、at9、oldF 只存前三项。read3、read6、read9 记录门值、两路门前范数、两路实际写回范数、合并写回范数、两路新旧读出余弦及差向量范数。
- `{arm}{step}_groups.npz` 的 logp 逐行逐词保存五组预测的对数概率，switch 是扩展到所有复核行的临时切换。P0b 的单组偏置按 H 为参考重新表达。
- `spectrum_{arm}{step}.csv` 含最早 256 行的测量和参数谱。后续同样大小的独立行段保存为 `{arm}{step}_repeat.csv`。各段在自己的前半拟合、后半评估。脚本中的 center_top8 为拟合值，held_top8 为在后半的复核值。in_b* 按当前输入分组，out_b* 按下一词分组。层末残差为 MoE 更新后，注意力写回为加到残差之前。
- `{arm}{step}_{direction,finite,split,by_module}.csv` 是同批梯度、跨批更新、按目标拆分、按参数模块拆分的逐批原始值。每个表都有供体与接收行号，固定随机顺序。所有 GD 更新只存在于内存。恢复检查见对应日志。
- 已汇总 CSV 中 0 到 4 依次为训练词元累计质量 0–50%、50–80%、80–95%、95–99%、99–100% 组，5 为总体。P0 与 P2 按组内目标数聚合，P3 按批对等权重。早期两点的 12 对也是主对照 24 对中的前 12 对。组内项使用相同组候选词的精确归一化，不训练分类头。
- 复用处读取的是 `Attention(Q_old, K, V0)` 的结果。本层门控不变，融合读出照常计算。探针也计算未使用的新读出，便于分析。不得用本次运行的速度推断实际节省。K、F 在每对来源与目的之间不变。

## 复核顺序

在项目根目录设置下列变量。CPU 复核直接使用现有数组。已存在的表会校验一致性，不更换数据。原始权重仍由项目的训练目录管理。

```bash
export P=Projects/small-model-moe/code/1222_reuse_probe
export LPR=research/small-model-moe/main/explore/1222_reuse_probe
export OUTP=/data/250010109/MoE_Router/experiments/1222_reuse_probe
export PYTHONPATH="$PWD/Projects/small-model-moe/code/1219_loop:$PWD/$P"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B tools/check_assets.py --catalog "$LPR/assets.json" --strict
sha256sum -c "$LPR"/*.sha256
python "$P/online.py"
python "$P/recheck.py" 3000 6000 15259
python "$P/ratios.py" 3000 6000 15259
```

如需从权重重新计算，用同一数据与源代码快照、新的同级 OUTP 和另一个空 LPR 保存复现结果。每个脚本接收以空格分隔的步数。先运行 panels.py、summary.py，再运行 gradients.py、gradstats.py、mass.py、split.py、by_module.py，最后运行上述 CPU 核验。这次为缩短等待，base_precompute.py 先调用同一组函数写出 15259 的 Base 数据，之后各脚本自动跳过这一侧已完成的原始文件。仅在本机有空闲 GPU 分区且获得对应任务授权时重复前向和梯度计算。

## 解释限制

五组的范围来自训练语料中的词元频率。它们没有被标记为特定事实或稀有语义。高频梯度定义为对正确答案属于 H 的所有查询取平均梯度，组概率梯度仍允许对所有候选词反向传播。H 与 T 共用词表归一化，负内积可以由组间概率竞争产生。不同批之间的预测变化需要实际测量。单次干预不纳入长期适应、动量或训练优化器。训练只有一个配对种子，验证文本重复使用，不把多个评估点当作独立训练。

### 组内命中与汇总

主对照的 148 个净增命中出现后，在 mass.py 之后执行 rank_switch.py，复核组内排名。原生排名来自 P0 的数组。临时切换仅对复核行 T 位置计算全词表和组内首选，按行核对 P2 损失。读取报告细节可用 key_numbers.py。reading.py 使用已验证的本次 CSV 生成固定文字与动态图表，仅用于这次交付。check_links.py 核对汇总与底层记录、导航和图表一致性。
