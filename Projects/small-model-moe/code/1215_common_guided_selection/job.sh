#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../.. && pwd)"
stage="$1"
src=/data/250010109/Research_System
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
sha256sum --check code.sha256
test "$RESOURCE_PROFILE" = h100-1-reserved
test "$IMAGE_ID" = shphd-lite-0911
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv | tee "$root/devices-$stage.csv"
python3 "$src/tools/check_assets.py" --strict --asset "data_e10_selection_$stage"_20261215_v01 --output "$root/inputs-$stage.json"
function e10_stage {
    timeout "$1" python3 -u run.py --revision v0.1 --stage "$2" --root "$root" | tee "$root/$2.log"
}
if [[ "$stage" == dev ]]; then
    e10_stage 5m preflight
    e10_stage 15m smoke
    e10_stage 60m dev
elif [[ "$stage" == confirm ]]; then
    e10_stage 240m confirm
fi
date -u | tee "$root/$stage.end"
