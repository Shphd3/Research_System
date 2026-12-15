# E03 复算与复现

[结论](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E03_sentence_value_pooling/summary.md) · [Protocol](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E03_sentence_value_pooling/protocol.md) · [日志](../../../../research/small-model-moe/main/explore/1213_sentence_value_pooling/log.md) · [执行目录](/data/250010109/MoE_Router/experiments/1213_sentence_value_pooling/20261213_v1/)

## 只用原始分数

从 Research_System 根目录执行。分析读取原来的分片，不加载模型。用新目录保存复算，保留上次输出。独立复核从题目词元重新构造答案与题对。它不调用主分析的配对代码。

```bash
set -e
code=Projects/small-model-moe/code/1213_sentence_value_pooling
src=/data/250010109/MoE_Router/experiments/1213_sentence_value_pooling/20261213_v1
root=$(mktemp -d /data/250010109/MoE_Router/experiments/E03_check.XXXXXXXX)
for name in inputs smoke full; do ln -s "$src/$name" "$root/$name"; done
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
python "$code/analyze.py" "$root" "$root/results"
python "$code/verify.py" "$root"
cmp "$src/results/results.csv" "$root/results/results.csv"
mkdir -p "$root"/{svg,reading,render}
python "$code/figures.py" "$root" "$root/svg"
python "$code/report.py" "$root/svg" "$root/reading"
node "$code/render.cjs" "$root/svg" "$root/reading" "$root/render"
```

Python 3.10.12 和 NumPy 1.24.4。PDF 与 PNG 使用共享目录的 Chromium、Puppeteer 和 Noto Sans CJK SC。图表从原始结果取数。报告文字按本次结果编写。更换样本后需重新解释。

## 重做冻结前向

运行使用原来的 128 组故事及 1 组固定例。输入清单包含权重、分词器、配置和题表的哈希。代码复用相邻的 1210_frozen_context_kv/native.py、1213_qkv_interchange/run.py 与 stories.py。工作副本身份见执行目录的 SHA256SUMS。环境和验收口径见[完整记录](../../../../research/small-model-moe/main/experiments/07_frozen_context_kv/E03_sentence_value_pooling/detailed.md)。原始运行已结束。再次运行时使用新输出目录。

```bash
set -e -o pipefail
code=Projects/small-model-moe/code/1213_sentence_value_pooling
src=/data/250010109/MoE_Router/experiments/1213_sentence_value_pooling/20261213_v1
root=$(mktemp -d /data/250010109/MoE_Router/experiments/E03_repeat.XXXXXXXX)
cp -r "$src/inputs" "$root/"
export PYTHONPATH=/data/250010109/dependency_packages/hf_transformers_qwen3
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
python tools/check_assets.py --strict --asset model_qwen3_0p6b_base_official_a5 \
  --asset tokenizer_qwen3_0p6b_base_official_a5 --output "$root/assets.json"
for stage in smoke full; do
  python -u "$code/run.py" --stage "$stage" --out "$root" 2>&1 | tee "$root/$stage.log"
done
python "$code/analyze.py" "$root" "$root/results"
python "$code/verify.py" "$root"
```

## 数据口径

每个 NPZ 分片的 keys 是故事编号、用途标志、问题和版本。scores 依次索引提示、层、读法、来源和七项分数。最后一维存四个柜色的词表分数、交叉熵、第一名词元和前两名分差。native 是直接完整前向。receipt.json 定义各轴顺序。

change_bits 用八个位记录各词位实际改动的 V 头。source_mask 记录预期供体范围。attention、weight_on_change 和 output_norm 记录原始权重、变化位置的权重总量和头输出改变量。cosines 是各头分别算余弦后平均。统计表中的 lo、hi 为逐项 95% 区间。sim_lo、sim_hi 用于正式同时判定。空白表示该项没有同时判据。

运行后可在执行目录内使用 `sha256sum -c SHA256SUMS` 核对归档。frozen/run.py 是初次校验代码。正式执行采用修正后的 frozen/run_v1_1.py。两版独立校验的区别和失败文件见日志。
