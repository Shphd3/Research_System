#!/usr/bin/env bash
set -euo pipefail
dep=/data/250010109/dependency_packages
export PYTHONPATH="$dep/dense_baseline_torch280_cu128_py310/site-packages:$dep/hf_transformers_qwen3:$dep/h768_tensorboard_analysis_220"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec python -u worker_detail.py /data/250010109/MoE_Router/experiments/1205_rankone_detail_qk
