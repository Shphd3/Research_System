# HD4-Oracle 训练轨迹回放

冻结检查点的前向和局部梯度分析。E16 只提供观测分组。Oracle 和 HD4-T 原生路径按各自训练历史回放。没有优化器更新。

运行目录为 `/data/250010109/MoE_Router/experiments/1130_hd4_oracle_decay`。在本目录运行，需有根项目所列共享只读资产、NumPy、Matplotlib 和带相同输入接口的 CUDA PyTorch。Oracle 测量需要其冻结运行时依赖和权重。

```bash
run=/data/250010109/MoE_Router/experiments/1130_hd4_oracle_decay
mkdir -p "$run"
python inventory.py --out "$run" --paths-only
cp "$run/checkpoints.json" "$run/checkpoint_paths.json"
python inventory.py --out "$run"
teacher=/data/250010109/MoE_Router/experiments/1127_qwen_hd4_oracle/runtime
teacher_env=$(mktemp -d)
tar -xf "$teacher/spectral.tar" -C "$teacher_env"
PYTHONPATH="$teacher_env/lib/python3.10/site-packages" \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python teacher_cache.py --out "$run"
python probe.py --out "$run" --tag HD4-Oracle_500000000
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python analyze.py --out "$run"
python render.py --out "$run"
python provenance.py --out "$run" --part inputs
python provenance.py --out "$run" --part outputs
```

对每个 `checkpoint_paths.json` 中 `available` 为真的节点执行 `probe.py --tag <tag>`。HD4-T 依赖存档中的逐层原生路径，其他模型回放其训练架构和负载偏置。 `teacher_cache.py` 的依赖由原运行目录的 `runtime/identity.sha256` 和 `runtime/import_replay.txt` 固定。本轮在单个 H100 40 GB MIG 上运行，沿用原始教师 Python 依赖和训练侧的模块导入路径。

NLL 使用 1,024 个匹配的冻结 EVAL 序列，分频档按 SAE 事件数加权。深入观测抽取同一批 96 个 EVAL 序列，梯度使用其中固定 32 个。有效秩每序列固定 12 个位置，采用中心化协方差精确参与比与序列重抽。固定教师路径读出拟合使用独立 DEV 的 32 个序列，每条 48 个位置，另有零负载偏置的固定教师目标对照。可靠特征至少见于 20 个全量 EVAL 文档，最低频四分位单独汇报。分工指标的同负载打乱在同一序列内移动整行路由，逐专家负载逐序列精确保持。仪表盘通过重跑 `render.py` 刷新，可直接打开生成的 HTML。

缓存元数据列出精确步数、真实 token 预算、路径和权重 SHA256。特殊历史点在 CSV 标为相邻预算或训练损失。架构间容量与路由基数不同，所有差距应结合其自身同负载基线解释。
