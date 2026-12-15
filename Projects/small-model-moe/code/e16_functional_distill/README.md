# E16 L27 特征组合与功能专家桥接

在当前工作环境的 H100 MIG 上复跑。输入是冻结 Qwen3-0.6B-Base、E16 30k SAE、DCLM DEV/EVAL、arXiv 八学科面板和既有站点标签缓存。拟合对象为离线 NMF、低秩回归器和线性探针。运行产物写入执行侧目录。

在 Research_System 根目录运行以下命令。OUT 使用新目录，完整复跑会生成约 7 GB 的中间数组。

```bash
set -e
C=Projects/small-model-moe/code/e16_functional_distill
OUT=/data/250010109/MoE_Router/experiments/1129_e16_functional_distill_replay
mkdir -p "$OUT"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python tools/check_assets.py --strict \
  --asset model_qwen3_0p6b_base_official_a5 \
  --asset sae_qwen3_0p6b_e16_layer27_final_1b \
  --asset dataset_teacher_routing_dev_eval_20261109 \
  --asset analysis_hd4_e16_tree_20261113 \
  --asset representation_e16_dclm_documents_20261121 \
  --asset analysis_v62_a0_frequency_baseline_20261126 \
  --asset analysis_narrow896_frozen_readout_hifer_20261129 > "$OUT/asset_access.log"
python "$C/inputs.py" --out "$OUT"
python "$C/molecule.py" fit --out "$OUT"
python "$C/molecule.py" infer --out "$OUT"
python "$C/molecule.py" semantic --out "$OUT"
python "$C/molecule.py" grad --out "$OUT"
python "$C/function.py" --out "$OUT"
python "$C/figures.py" --out "$OUT"
python "$C/provenance.py" --out "$OUT"
```

- `semantic_metrics.csv` 记录主题聚类和线性读出，`gradient_metrics.csv` 记录原生 CE 梯度和匹配差值，`gradient_support.csv` 记录每组梯度的文档支持数。
- `function_metrics.csv` 覆盖重建、路由、负载和独立文档复拟合。固定专家在 DEV bridge 选定，所有逐 token 头使用同一个 DEV bridge 目标。少数专家特别稀疏，逐类召回在 Bootstrap 样本空类时按零记分。
- `expert_atoms.csv` 记录每个分类权重行的最高十个 SAE 系数，`split_cases.csv` 记录不同文档且居中隐藏余弦高的配对和互换专家的重建代价。
- `summary.csv` 合并三张指标表。每行的样本数、重抽单位数和 95% 区间可与 `sha256_manifest.json` 中的对应输出表哈希核对。
