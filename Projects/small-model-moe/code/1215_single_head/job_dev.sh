#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT=/data/250010109/MoE_Router/experiments/1215_single_head
export OUT="$ROOT/$1"
mkdir "$OUT"
sha256sum --check --status code.sha256
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv | tee "$OUT/devices.csv"
[[ $(grep -c 5090 "$OUT/devices.csv") == 4 ]]
envdir=$(mktemp -d /tmp/e02-XXXXXXXX)
tar -xf "$ROOT/../1215_attention_update_allocation/env/runtime.tar" -C "$envdir"
export PYTHONPATH="/data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages:$envdir"
export PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
sha256sum --check --status "$ROOT/inputs/resume.sha256"
python3 -u run.py smoke | tee "$OUT/smoke.log"
pids=()
for rank in 0 1 2 3; do
  (GPU_ID=$rank python3 -u extend.py 2>&1 | tee "$OUT/dev-$rank.log") &
  pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
if ((fail)); then exit 1; fi
date -u | tee "$OUT/DONE"
