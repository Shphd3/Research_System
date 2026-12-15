# Narrow896-SharedFine 复算

正式训练执行根为 `/data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine`。`release/release.json` 固定本次上机文件和 A0 复用源码的 SHA-256。`runs/formal/` 保存有效 token 坐标、TensorBoard、留出损失与完整存档。`runs/coord/formal/` 保存两节点的设备、NCCL 与进度日志。

训练采用冻结 A0 数据流、全局优化批、稀疏派发、词表投影和原优化器。新增模型只实现宽度、专家预算和深层两池的筛选。初态继承 A0 的参数子块，并以确定性同分布初始化缺少的部分。辅助 CPU 检验分别对应已知真相、冻结表征路由、离线可撤销更新、原生共享根更新和任务代理。与真实 50B 检验的判据见[正式协议](../../../../research/small-model-moe/main/experiments/01_conditional_capacity/E01_narrow896_shared_fine/protocol_cn.md)。

`vendor/` 保留正式 release 中实际导入的 13 个 A0 与 SD-MoE Python 源文件，逐字节对应 [原始来源和 SHA-256 清单](vendor/sources.json)。下文的 A0 读出和候选路由复核使用这份项目内源码。真实 ACP 作业继续沿用已提交的执行侧 release。数据、历史存档与各专项只读输入继续引用原资产。

下列命令在仓库根目录执行 CPU 前向和反传，只使用项目内源码与合成数据。

```bash
code=Projects/small-model-moe/code/narrow_residual_moe
PYTHONPATH="$code:$code/vendor" PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  python -c 'import json, torch, worker, train_candidate; from local_check import HERE, route_and_loss; torch.manual_seed(17); print(route_and_loss(json.loads((HERE / "config.json").read_text())["model"]))'
```

从系统根目录运行下面命令。脚本为相应任务设置本地 Python 依赖路径和线程；可用 `CONDITIONAL_CAPACITY_OUT` 指定复算产物根。CPU 分析只读模型和语料。

```bash
replay=Projects/small-model-moe/code/replay_conditional_capacity_cpu.sh
bash "$replay" synthetic
bash "$replay" width-budget
bash "$replay" historical-2b
bash "$replay" e16
bash "$replay" e16-routing
bash "$replay" hd4-root
bash "$replay" hd4-confirm
bash "$replay" a0-two-hop
bash "$replay" a0-teacher-tail
bash "$replay" a0-projection
bash "$replay" a0-projection-scale
bash "$replay" candidate-routes /data/250010109/MoE_Router/experiments/1129_narrow896_shared_fine/retained/step_00000003
bash "$replay" report
```

| 入口 | 输入与依赖 | 主要产物 |
|---|---|---|
| `synthetic` | NumPy、SciPy、Matplotlib，固定种子生成 | `synthetic/` 的配对曲线、阈值表、混合生成机制、秩算例 |
| `width-budget` | 固定 8 维输入、16 维输出、18 个条件与 24 配对种子，按组 OLS 和共享输出谱投影 | `synthetic/width_budget/` 的等储存比较、双向消融、总体和尾部风险下界 |
| `historical-2b` | NumPy、Qwen3.5-2B 既有 L23 Top-50 激活及冻结叶映射 | `representation/frozen_routing.json` 和逐文档覆盖 |
| `e16` | SciPy、Torch、E16 DEV/EVAL 缓存及原始 Qwen3-0.6B 字典的对应频率 | `representation/e16_finite_transfer.json` |
| `e16-routing` | 同 E16 字典的 DEV 频率、冻结 16 叶及 EVAL 稀疏激活 | `representation/e16_frozen_routing.json`、逐序列覆盖 |
| `hd4-root` | 上一步冻结特征、HD4-T 第 2,000 步、原生 EVAL 路由、E16 缓存、CPU BF16 | `representation/hd4_native_finite_transfer.json` |
| `hd4-confirm` | 同一四个特征和先导 DEV 更新，排除先导 EVAL 各组用过的序列 | `representation/hd4_native_confirm_finite_transfer.json` |
| `a0-two-hop` | 三个 R03 A0 存档、原词表、共享 A0 源码、CPU BF16 | `representation/a0_two_hop_time.json`、独立题族和逐题族读出 |
| `a0-teacher-tail` | 上一步固定题面、真实 Qwen3-0.6B + E16、DCLM DEV 频率及同一组三时点存档 | `representation/a0_two_hop_teacher_tail.json` |
| `a0-projection` | 历史 A0 0.5B 完整存档，冻结 DEV/EVAL 各前 64 条，每条前 128 个预测位置 | `representation/a0_500m_frozen_projection.json`、面板与逐词位损失 |
| `a0-projection-scale` | 同一个冻结投影面板与三个随机子空间，分析后追加完整秩缩放和期望尺度补偿 | `representation/a0_500m_projection_scale_controls.json` |
| `candidate-routes` | 已完整保存的本候选存档及冻结 EVAL 前缀 | `representation/candidate_routes_step_*.json`，含精确负载控制 |
| `report` | 只读执行盘的持久文件 | `daily_research_reports/1129/meeting_report/narrow896_shared_fine.html`，浏览器可离线打开 |
