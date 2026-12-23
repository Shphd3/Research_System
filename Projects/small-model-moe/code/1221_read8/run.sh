#!/bin/bash
set -euo pipefail
C=$PWD/Projects/small-model-moe/code
R=/data/250010109/MoE_Router/experiments
export OUT=${1:-$R/1221_read8} W=$R/1219_v6_long/reserved384c B=$R/1219_loop TD=.research/runtime/1220_kv/data
export PYTHONPATH=$C/1221_link:$C/1220_relation:$C/1220_kv:$C/1219_loop:$PWD/.research/runtime/1219_value_test/deps:$R/1205_looped_layer_exp1/input/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir "$OUT"
python -u "$C/1221_read8/probe.py" 2>&1 | tee "$OUT/run.log"
