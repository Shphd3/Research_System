#!/usr/bin/env bash
set -euo pipefail
head_sae_release="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
head_sae_data=/data/250010109
head_sae_native="$head_sae_data/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline"
head_sae_previous="$head_sae_data/MoE_Router/experiments/1205_rankone_detail_qk/release_03"
head_sae_deps="$head_sae_data/dependency_packages"
export PYTHONPATH="$head_sae_release:$head_sae_native:$head_sae_native/vendor:$head_sae_deps/dense_baseline_torch280_cu128_py310/site-packages:$head_sae_deps/hf_transformers_qwen3:$head_sae_deps/h768_tensorboard_analysis_220:$head_sae_previous"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
