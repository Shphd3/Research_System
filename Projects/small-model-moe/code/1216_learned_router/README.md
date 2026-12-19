# 从预测损失学习路由

[问题 12.12](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_12_learned_router_anchor.md) · [事先预测和全部结果](../../../../research/small-model-moe/main/explore/1216_learned_router/log.md) · [离线交互页](../../../../daily_research_reports/1216/learned_router/index.html) · [执行目录](/data/250010109/MoE_Router/experiments/1216_learned_router)

## 运行已有模型

当前目录在 Research_System 中。已有权重可在本机 CPU 上直接推理。Python 3.10，PyTorch 2.3，NumPy 1.24，SciPy 1.12。训练与事件回放使用 TensorBoard。可直接从 [predict.py](predict.py) 调用 predict。默认用四次训练的最终训练 NLL 选权重，也可用 --init 0 固定起点。推理入口只读训练集与权重，不需要测试文件、规则或仓库索引。前缀从左到右是第 1 至第 16 个属性。商品是 0–255 的编号。

```bash
cd /data/250010109/Research_System/Projects/small-model-moe/code/1216_learned_router
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python predict.py 0011110011010000 92
python predict.py 0011110011011000 92
python predict.py 0011110011010001 92
```

已核对世界 622001 的输出。三次都选训练起点 3，商品默认码都是 43。依次选专家 4、1、4，输出 42、35、42。只有选中的一个专家参与该题最终计算。选模型时需重算四个候选在训练集上的分数。

## 机制与实现

| 文件 | 实验用途 |
|---|---|
| [panels.py](panels.py) 和 [prefix_data.py](prefix_data.py) | 调用前一轮生成器，隔离输入和真值，公共码投票排除当前记录。 |
| [learn.py](learn.py) 和 [prefix_bank.py](prefix_bank.py) | Neon 实现的历史编码、单前缀路由、公共旁路、专家矩阵、整码混合似然。 |
| [history.py](history.py) 和 [transfer.py](transfer.py) | A1–A6 的历史选路，A6 主臂 resid 用两题联合似然，辅助项为子专家边际 KL。 |
| [prefix.py](prefix.py) | B4 主臂 strong。calibrate 只估一个全局先验。Offset 对公共门输出加偏置。objective 计算预测损失。B4 的辅助项系数为 0。C 的去中心化是另一次试验。 |
| [engine.py](engine.py) | 本地全批 Adam、原始与总损失、保存恢复、事件和训练输入指纹。 |
| [score.py](score.py) 和 [evidence.py](evidence.py) | 冻结后统计、干预、训练损失选模和所有起点输出。 |
| [race.py](race.py) 和 [budget.py](budget.py) | 前者用保存权重复算 16 步筛选。后者独立记录 32、96、192 步。 |
| [router_audit.py](router_audit.py) 和 [budget_scores.py](budget_scores.py) | 通过 NumPy 独立复算门控、预测与分数。 |

B4 只以 16 维前缀计算公共和四个子门分数。专家输入是由公共投票得到的八位码。默认概率按训练集整体正确率的双倍对数几率初始化，截距继续学习。训练混合完整八位码的概率。当前题的答案用于算损失。路由前向既没有当前题答案也没有历史答案。计分时的隐含组别只出现在测试文件。世界内 n=4096 条唯一训练目标，96 步各访问一次全体记录。普通例 3840，四种改法各 64。所有任务的权重在不同世界之间独立训练。

## 复核当前存档

```bash
python -m pytest -q
python aggregate.py confirm_hist
python compare_b.py confirm_prefix
python diagnose.py confirm_prefix confirm_keys confirm_stable
python router_audit.py inputs prefix_inputs robust_inputs budget_inputs confirm_hist confirm_other confirm_prefix confirm_keys confirm_stable
```

以下命令会重新生成日目录里的结果文件。交互页只用内嵌数据。浏览器验证临时截图写入本机临时目录。

```bash
python evidence.py
python budget_scores.py
node report.cjs
node verify.cjs "$(mktemp -d)"
```

## 隔离重放

每个阶段只能创建一次，重放须设置新的 LEARNED_ROUTE_ROOT。下面复现原版主确认的训练和评估。完整存档的 run.json 记录环境、键和配置，source 目录保留各次启动前的代码与预测快照，manifest.json 列出文件散列。register.py 供项目登记唯一新阶段使用，已登记的阶段无需重复注册。

```bash
export LEARNED_ROUTE_ROOT="$(mktemp -d /data/250010109/MoE_Router/experiments/lr_replay.XXXXXXXX)"
python prefix_data.py
python prefix.py smoke smoke_b4 --plan b4
python prefix.py confirm confirm_prefix --plan b4 --inits 4 --workers 6
python compare_b.py confirm_prefix
```

其他确认批次按下表重放。C3 的数据来源由计划确定，保留计划的 original 对照。E 比较的是应付更新数，实验实际保存每条 192 步轨迹，不能据此推断硬件加速。

| 输入 | 训练命令 |
|---|---|
| python panels.py | python history.py confirm confirm_hist --plan a6 --cases rewire --inits 4 |
| 同上 | python history.py confirm confirm_other --plan other --cases majority random --inits 4 |
| python prefix_data.py | python prefix.py confirm confirm_keys --plan keys --cases same random_key --inits 4 --workers 6 |
| python stability_data.py | python prefix.py confirm confirm_stable --plan c3 --cases rewire same mixed --inits 4 --workers 6 |
| python budget_data.py | python budget.py confirm |

