#!/usr/bin/env bash
set -eu
experiments=/data/250010109/MoE_Router/experiments/1202_twohop_sae_routing
export PYTHONPATH="$experiments/B/runtime_verified:/data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages:${PYTHONPATH:-}"
export ROUND2_DELTA_TRIANGULAR=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
exec python -u c_transfer.py
