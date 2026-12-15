#!/usr/bin/env bash
set -euo pipefail

release_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
experiment_root=/data/250010109/MoE_Router/experiments
a0="$experiment_root/20261031_dense_order_aligned_moe_baseline"
sd_moe="$experiment_root/1125_sd_moe"

[[ "${RESOURCE_PROFILE:-}" == h100-2x2-reserved-sd-moe ]]
export PYTHONPATH="/data/250010109/dependency_packages/hf_transformers_qwen3:$a0:$a0/vendor:$sd_moe"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

exec python -u "$release_dir/worker.py" "${1:?expected the absolute formal run root}"
