# E16 L27 NLL 软监督回插判决

从 Research_System 根目录运行。输入是上一轮校验清单锁定的 DEV/EVAL 残差缓存、同一教师的 E16 Top‑32 激活、教师最终 RMSNorm 和冻结共享词表头。优化固定秩的 L27 替代映射和两个线性桥接头。整条流水线不需要重放 L0–L26。

```bash
set -e
C=Projects/small-model-moe/code/e16_nll_distill
OUT=/data/250010109/MoE_Router/experiments/1130_e16_nll_distill_replay
mkdir -p "$OUT"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python tools/check_assets.py --strict \
  --asset analysis_e16_balanced_topk_native_nll_20261129 \
  --asset model_qwen3_0p6b_base_official_a5 \
  --asset sae_qwen3_0p6b_e16_layer27_final_1b \
  --asset dataset_teacher_routing_dev_eval_20261109 \
  --asset analysis_hd4_e16_tree_20261113 \
  --asset representation_e16_dclm_documents_20261121 \
  --asset analysis_v62_a0_frequency_baseline_20261126 > "$OUT/asset_access.log"
python "$C/core.py" --out "$OUT"
python "$C/fit.py" --stage main --out "$OUT"
python "$C/eval_nll.py" --mode arms --out "$OUT"
python "$C/fit.py" --stage refit --out "$OUT"
python "$C/eval_nll.py" --mode stability --out "$OUT"
python "$C/fit.py" --stage route_checkpoints --out "$OUT"
python "$C/eval_nll.py" --mode route-selected --out "$OUT"
python "$C/balance_readout.py" --out "$OUT"
python "$C/summary.py" --out "$OUT"
python "$C/figures.py" --out "$OUT"
python "$C/provenance.py" --out "$OUT"
```

- `summary.csv` 包含 NLL、配对差、桥接 KL、软目标支持覆盖、oracle 获益保留率及专家统计。
- `decision.json` 逐配置、逐路由列出稀有词和低频 SAE 的红线判定。每档须同时击败对应固定组合、同负载打乱以及秩 192 全局 MSE/NLL 两条线。
- `stability.csv` 报告独立文档复拟合的主专家 ARI 和子集 Jaccard。主配置与 DEV 路由选轮次对照的模型均可由各自存档追溯。
- `expert_diagnostics.csv` 记录逐专家的占用、均值范数、词类比例与极端范数指标。
