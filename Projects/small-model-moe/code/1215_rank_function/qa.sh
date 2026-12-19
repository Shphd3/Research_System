#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
root=/data/250010109/MoE_Router/experiments/1215_attention_update_allocation
envdir=$(mktemp -d /tmp/loop1215-XXXXXXXX)
trap 'rm -rf "$envdir"' EXIT
tar -xf "$root/env/runtime.tar" -C "$envdir"
export PYTHONPATH="/data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages:$envdir"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
python "${1:-evidence.py}"
