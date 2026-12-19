#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT=/data/250010109/MoE_Router/experiments/1215_tail_acquisition/E03
export OUT="$ROOT/$1"
mkdir "$OUT"
sha256sum --check --status code.sha256
sha256sum --check --status "$ROOT/inputs/inputs.sha256"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv | tee "$OUT/devices.csv"
[[ $(grep -c 5090 "$OUT/devices.csv") == 4 ]]
envdir=$(mktemp -d /tmp/acq3-XXXXXXXX)
tar -xf /data/250010109/MoE_Router/experiments/1215_attention_update_allocation/env/runtime.tar -C "$envdir"
export PYTHONPATH="/data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages:$envdir:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
function stage_worlds {
    local stage=$1 pid rank fail=0
    local -a pids=()
    for rank in 0 1 2 3; do
        (GPU_ID=$rank python3 -u -m acquisition.run --stage "$stage" 2>&1 | tee "$OUT/$stage-$rank.log") &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    if ((fail)); then return 1; fi
}
python3 -u -m acquisition.run --stage smoke | tee "$OUT/smoke.log"
stage_worlds dev
python3 -u -m acquisition.score select
if [[ ! -f "$OUT/DEV_ONLY" ]]; then
    stage_worlds confirm
    python3 -u -m acquisition.score decide
fi
date -u | tee "$OUT/DONE"
