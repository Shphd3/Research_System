# 只改答前读取的冻结成对干预

[共同问题和两次实验](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/README.md) · [执行前方案](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E02_qkv_interchange/protocol.md) · [运行记录](../../../../research/small-model-moe/main/explore/1213_qkv_interchange/log.md) · [原始目录](/data/250010109/MoE_Router/experiments/1213_qkv_interchange/)

使用 [1210 原生前向](../1210_frozen_context_kv/native.py) 读取本地预训练 Qwen3-0.6B-Base，读取后转为 FP32。模型与 E01 的 SHA-256 一致。PyTorch 2.3.0a0+6ddf5cf85e.nv24.04，Transformers 4.53.3，单进程。只推断。以下命令从仓库根执行，复算使用新目录，保留原始回执。

## 从保存的前向输出复算，无需加载模型

```bash
export PYTHONPATH=/data/250010109/dependency_packages/hf_transformers_qwen3
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MPLBACKEND=Agg
source_run=/data/250010109/MoE_Router/experiments/1213_qkv_interchange
code=Projects/small-model-moe/code/1213_qkv_interchange
review=$(mktemp -d)
python "$code/analyze.py" "$source_run" "$review/results"
python "$code/plot.py" "$review" "$review/svg"
(cd "$source_run" && sha256sum -c SHA256SUMS)
```

绘图使用本地 Noto Sans CJK SC。`node "$code/report.cjs" "$PWD" "$review"` 从仓库内 E01、E02 的 SVG 重新排版当时的合读报告。排版中的数字和文字是针对本次运行写定的，不会随其他实验自动替换。

## 重做本次设计时的完整命令

保留上述环境。输入依赖上次 [E01 清单](/data/250010109/MoE_Router/experiments/1212_representation_geometry/inputs/manifest.json) 和 [本地基座](/data/250010109/model_cache/Qwen3-0.6B-Base-official/)。以下为已经完成的复现实例。新的计算任务仍按研究者当次范围执行。

```bash
run=$(mktemp -d /data/250010109/MoE_Router/experiments/qkv_recheck.XXXXXXXX)
python tools/check_assets.py --strict --asset model_qwen3_0p6b_base_official_a5 \
  --asset tokenizer_qwen3_0p6b_base_official_a5 --output "$run/assets.json"
python "$code/stories.py" "$run/inputs"
for part in smoke example full
do
  python "$code/run.py" "$run" "$part" "$run/$part" || exit 1
done
python "$code/analyze.py" "$run" "$run/results"
python "$code/audit.py" "$run" "$run/audit"
python "$code/plot.py" "$run" "$run/svg"
```

## 数据字典与质量检查

- `stories.py` 核对原题与改写的词元差异。故事种子 1213202607，独立工程种子加一。`inputs/full.jsonl` 同时保留原文、词元、四个柜色及答案槽号。原词题的前四行是两个主人各问两种物品，后五行供历史移植使用。用途有两行，规则有两种口令各自正反两行。
- `run.py` 逐批保存全词表首选和四候选原始分数。`full/direct.json` 等给出分片的列顺序。`scores` 为问题、计算分支、四个物理槽位，`base` 为原生分数。`gold` 和 `competitor_*` 是槽号，`cids` 是相应词表编号。`obs_*` 的最后一维字段见各自 JSON，包含两处总量、比例和改变量范数。每次从未改动的状态新建一个分支，之后只复用末词以前的历史。
- `analyze.py` 先校验所有正式分片，再从原生分差减去替换后分差。`effects.csv` 报直接 D，`contrasts.csv` 报配对差，`summary.json` 内 `primary` 是经校正的三项同步区间。`evidence.csv` 为原始注意力分解，`baseline.csv` 为行为资格，`native_facts.csv` 为整个输入改写，`strata.csv` 分方向、物理先后。`example.csv` 与 `individual_L19.csv` 分别是固定例和正式例的指定条件。
- `P04` 为第 4 号头两处比例，`Pall` 为 16 头比例，`U04` 和 `Uall` 改无关位置。`twin` 把第 4 号头的同一输出差加给第 5 号头。`Q04` 和 `Q` 分别移植单头和全层查询。`name` 交换物品名，`color` 交换柜色，`person` 交换人名。`_other` 标明无关位置。
- `audit.py` 为看过扫描结果后的复核，从原文解析正确颜色和供体问题，使用独立的整段前向。原始代码、首次失败脚本和冻结方案见 [snapshots](/data/250010109/MoE_Router/experiments/1213_qkv_interchange/snapshots/)。
