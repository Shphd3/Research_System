#!/usr/bin/env bash
set -euo pipefail
dep=/data/250010109/dependency_packages
export PYTHONPATH="$dep/dense_baseline_torch280_cu128_py310/site-packages:$dep/hf_transformers_qwen3"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec python -u worker.py /data/250010109/MoE_Router/experiments/1204_independent_qk
