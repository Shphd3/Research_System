# 按预测改法分配专家

[问题 12.11](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_11_function_moe_anchor.md) · [预测、判据、失败与结论](../../../../research/small-model-moe/main/explore/1216_function_moe/log.md) · [交互图](../../../../daily_research_reports/1216/function_moe/index.html) · [逐世界数据](../../../../daily_research_reports/1216/function_moe/worlds.csv)

## 运行对象

每行是一处地址的历史，列是训练记录。训练输入只含物品编号 j、已知答案 y 和行号。先按编号估计公共回答，再从同一处的多条公共判断和实际答案估计变化。神经模型只允许专家看公共回答。门控在新题上只看地址，或用该地址之前的示例选择专家。不同任务各自从头生成数据和估计参数。

| 轮次 | 目的 | 数据 | 算法与入口 |
|---|---|---|---|
| R01 | 迁移同一组的工具映射 | [task.py](task.py) | [function_bank.py](function_bank.py)、[study.py](study.py) |
| R02 | 预测全部低频地点共同留出的物品 | [stress_data.py](stress_data.py) | [residual_bank.py](residual_bank.py)、[stress.py](stress.py) |
| R03 | 决定是否保留专家 | [admit_data.py](admit_data.py) | [admission.py](admission.py) |
| R04 | 轮流留出训练例，检查少数规则 | [rotate_data.py](rotate_data.py) | [rotate.py](rotate.py) |

R01 训练 2,304 个标量，R02 训练 4,352 个标量，均指每地址四例且产生四个专家的主比较，不含按众数估计的公共映射。R01 每步 1,024 个回答，R02 每步 4,096 个回答。64 次全批更新对应 65,536 和 262,144 次目标访问。R03 与 R04 用统计拟合和训练内选择，无梯度步。测试集与训练集文件分开，逐次计分看真实生成标签。全部输出在 [执行目录](/data/250010109/MoE_Router/experiments/1216_function_moe)，默认路径已有证据，入口拒绝重建同名目录。

## 从头复现

在本目录的项目 Python 环境运行。需要 NumPy、SciPy、PyTorch、TensorBoard、pytest。使用 [telemetry.py](../1215_attention_update_allocation/telemetry.py) 的事件记录接口。初始阶段目录下的 source/ 保存该次使用的代码及开跑前日志，具体版本见 run.json。以下命令使用一个新目录，不改原结果或资产表。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONDONTWRITEBYTECODE=1
export FNMOE_ROOT="$(mktemp -d /data/250010109/MoE_Router/experiments/fnmoe-replay.XXXXXXXX)"
python -m pytest -q
python task.py
python stress_data.py
python admit_data.py
python rotate_data.py
python study.py smoke smoke01
python study.py dev dev01
python study.py confirm confirm01
python stress.py smoke smoke02
python stress.py dev dev02
python stress.py confirm confirm02
python admission.py smoke smoke03
python admission.py dev dev03
python admission.py confirm confirm03
python rotate.py smoke smoke04
python rotate.py dev dev04
python rotate.py confirm confirm04
python audit.py
```

原始 dev03 和 dev04 各比确认版少辅助对照。对应改动之后补做 smoke03b 与 smoke04b。确认数据未提前查分。训练和确认目录记录 manifest.json，包含保存物、源文件和日志的 SHA-256。已有登记 ID 的输入和状态通过仓库根目录的 `python tools/check_assets.py --strict --asset ID` 核验。复跑时 `run.json` 和模型即可用于检查，`register.py` 是本次持久化登记工具，勿将同名 ID 登记两次。

| 登记类别 | 标识 |
|---|---|
| 输入 | data_fnmoe1216_v1、data_fnmoe1216_stress_inputs、data_fnmoe1216_admit_inputs、data_fnmoe1216_rotate_inputs |
| 状态 | checkpoint_fnmoe1216_ 接阶段名。smoke01、dev01、confirm01、smoke02、dev02、confirm02、smoke03、dev03、smoke03b、confirm03、smoke04、dev04、smoke04b、confirm04 |

## 只读取已登记的本次结果

清除上述复跑用的 FNMOE_ROOT 后，`python audit.py` 重做神经复核，`python evidence.py` 校验各确认目录并写出逐世界 CSV 和 ui.json。接着 `node build.cjs` 生成单文件报告和 SVG。最后以 `node verify.cjs /data/250010109/MoE_Router/experiments/1216_function_moe/browser` 用本机 Chromium 断网验收并生成 PNG。报告在 daily_research_reports/1216/function_moe。图和表数据直接取自对应阶段，重新生成会替换同名报告。

R01/R02 的 group 是数据分组初始化，shuffle 仅打乱初始分组，switch 在训练后打乱路由。后缀 mix 是训练方式混合。R03 的 accepted 是单次验收，raw 跳过验收。R04 的 single 沿用原方案，gate 仅改选路及最终公共映射，accept 用轮流验收配旧选路，both 同时改变两项，relaxed 将每折命中门槛从四条降为两条，full 与 repeat 直接用全部训练例，其中 repeat 排除只错过一次的地址。真分组和按梯度分组的额外先验详见实验日志。

Neon High 负责两组核心模型和测试，AN-2D3BC16308 与 AN-8B3BFAB72C。Astra 负责数据、训练、统计专家验收、全部独立复核及交付。
