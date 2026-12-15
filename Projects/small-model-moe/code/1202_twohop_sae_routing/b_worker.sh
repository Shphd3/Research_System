#!/usr/bin/env bash
set -eu
base=/data/250010109/MoE_Router/experiments/1202_twohop_sae_routing/B
export PYTHONPATH="$base/runtime_verified:/data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages:${PYTHONPATH:-}"
export ROUND2_DELTA_TRIANGULAR=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
if [ "$1" = rescreen ];then
    shift
    exec python -u b_rescreen.py "$@"
elif [ "$1" = extend ];then
    exec python -u b_natural.py --extend
elif [ "$1" = natural ];then
    python -u b_panels.py
    exec python -u b_natural.py
else
    exec python -u b_weather.py "$1"
fi
