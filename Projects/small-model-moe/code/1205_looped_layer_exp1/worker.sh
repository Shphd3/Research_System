#!/usr/bin/env bash
set -euo pipefail
run=/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1
layer=/data/250010109/dependency_packages
export PYTHONPATH="$layer/dense_baseline_torch280_cu128_py310/site-packages:$layer/hf_transformers_qwen3:$layer/h768_tensorboard_analysis_220:$run/input/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sha256sum --check --quiet "$run/receipts/release_${LOOP_RELEASE:-02}.sha256"
exec python -u worker.py
