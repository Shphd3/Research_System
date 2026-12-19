# 单头 Attention 下的例外习得

[主问题](../../../../research/small-model-moe/main/problem_anchors/12_attention_update_allocation/subanchors/12_03_acquisition_anchor.md) · [冻结方案](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E03_acquisition/protocol.md) · [结果](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E03_acquisition/summary.md) · [证据](../../../../research/small-model-moe/main/experiments/12_attention_update_allocation/E03_acquisition/detailed.md)

E03 r1 通过工程检查，完成四个开发世界。无合格共同步长。没有确认样本或 E04 数据。复核不需要训练。

- `launch.sh` 经项目模板发起四卡作业。`job.sh` 固定软件环境、运行顺序和停止逻辑。实际版本由执行根 `registered/r1/code.sha256` 锁定。`acquisition/streams.py` 生成规则配对，`net.py` 保持每个模型独立，`run.py` 组织训练，`evidence.py` 保存证据，`score.py` 在读取开发结果前已固定。
- `verify.py` 从运行根读回逐轮轨迹、日志和状态，写出 `worlds.csv` 和 `checked-r1.json`。`certificate.py` 使用终态与作业日志核验执行。`register_acq.py` 只登记真实存在的文件。三者为归档步骤。
- 以下从已归档的只读模型生成派生表。第二个脚本只检查已经计过分的常规题。最后两张表属于事后分析。发布的图解模板和文字见[当日目录](../../../../daily_research_reports/1215/acquisition_results/)。命令从本目录执行。

```bash
set -eu
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
run=/data/250010109/MoE_Router/experiments/1215_tail_acquisition/E03/r1
tables=$(mktemp -d)
python tabulate.py "$run" "$tables"
python audit_guard.py "$run" "$tables"
python joint.py "$run" "$tables"
printf '%s\n' "$tables"
```

同一开发组有 168 条目标规则和 168 个模型副本。每个步长、每臂各一组。`worlds.csv` 中种子 0 是跨世界平均。`joint.csv` 的 `all` 行是四个世界合并计数。临时回放只写在 A 前八轮，不能将其他空格当作零。
