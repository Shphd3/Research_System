# E16 L27 均衡低秩组合回插

在 Research_System 根目录运行固定入口。使用现有 CUDA 环境和冻结教师文件。完整复跑输出约 3.5 GB，建议新建执行目录。

```bash
set -e
C=Projects/small-model-moe/code/e16_topk_distill
OUT=/data/250010109/MoE_Router/experiments/1129_e16_topk_distill_replay
mkdir -p "$OUT"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python tools/check_assets.py --strict \
  --asset model_qwen3_0p6b_base_official_a5 \
  --asset sae_qwen3_0p6b_e16_layer27_final_1b \
  --asset dataset_teacher_routing_dev_eval_20261109 \
  --asset analysis_hd4_e16_tree_20261113 \
  --asset representation_e16_dclm_documents_20261121 \
  --asset analysis_v62_a0_frequency_baseline_20261126 > "$OUT/asset_access.log"
python "$C/replay.py" --out "$OUT"
python "$C/fit_experts.py" --out "$OUT"
python "$C/evaluate.py" --out "$OUT"
python "$C/summarize.py" --out "$OUT"
python "$C/figures.py" --out "$OUT"
python "$C/provenance.py" --out "$OUT"
```

- `replay.py` 复核原缓存且复用其位置，缓存 BF16 原始残差位图。
- `fit_experts.py` 拟合专家和独立文档复本。每位置穷举全部 `choose(8,k)` 个专家子集，并解带岭约束的实值权重。负载在 DEV 通过对偶价格和硬容量检查控制。
- `evaluate.py` 在 DEV 桥接段拟合 SAE 线性权重和固定组合，在 EVAL 计算真实下一词 NLL。它记录后验 MSE oracle、EVAL 强制平衡 oracle、用固定 DEV 价格的 oracle、固定组合、同负载打乱、SAE 线性路由及两种无专家线性基线。
- `summarize.py` 输出全部指标、配对差、逐专家诊断和一千次序列级区间。Oracle 收益保留率仅在原样本及全体重抽样的基线减 oracle 均为正时报告，避免除以接近零或变号的收益。
- 旧 EVAL 面板中仅抽样内容或稀有目标的并集。每条序列从补集补抽 32 处，对两组按逆纳入概率加权。历史 SAE 档使用冻结的逐位置激活事件权重。
- 图表以 nat 表达 NLL。每个频率档的 NLL 以事件为分母，同一位置可对多个档贡献。辅助的原样本无权重内容与稀有目标结果也在表中。
