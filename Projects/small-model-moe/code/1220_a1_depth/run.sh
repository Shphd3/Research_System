#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export A=/data/250010109/MoE_Router/experiments/1220_a1_depth
export B="$PWD/Projects/small-model-moe/code/1220_a1_depth"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
for step in "$@";do
 python "$B/check.py" "$step"
 python -u "$B/measure.py" --step "$step" 2>&1 | tee "$A/main_$step.log"
 python -u "$B/score_native.py" "$step" 2>&1 | tee "$A/native_$step.log"
done
