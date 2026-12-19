#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exp=$1 stage=$2 attempt=$3
export OUT="$(cd ../.. && pwd)/$attempt"
mkdir "$OUT"
sha256sum --check --status code.sha256
test "$RESOURCE_PROFILE" = 5090-4-reserved
test "$IMAGE_ID" = shphd-lite-0911
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv | tee "$OUT/devices.csv"
[[ $(grep -c 5090 "$OUT/devices.csv") == 4 ]]
date -u | tee "$OUT/start"
envdir=$(mktemp -d /tmp/cl16-XXXXXXXX)
tar -xf /data/250010109/MoE_Router/experiments/1215_attention_update_allocation/env/runtime.tar -C "$envdir"
export PYTHONPATH="/data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages:$envdir:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
declare -a ids=()
while read -r x;do [[ -n "$x" ]] && ids+=(--asset "$x");done < inputs.txt
python3 /data/250010109/Research_System/tools/check_assets.py --strict "${ids[@]}" --output "$OUT/checked.json"
runner=$exp.py
if [[ "$stage" == swap || "$stage" == audit ]];then runner="$exp"_"$stage.py";fi
if [[ "$stage" == dev || "$stage" == pilot || "$exp" == e07 || "$exp" == e14 || "$exp" == e15 || "$exp" == e08 || "$exp" == e09 ]];then
 GPU_ID=0 python3 -u "$runner" smoke 2>&1 | tee "$OUT/smoke.log"
fi
pids=()
for rank in 0 1 2 3;do
 (GPU_ID=$rank python3 -u "$runner" "$stage" 2>&1 | tee "$OUT/$stage-$rank.log") &
 pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1;done
if ((fail));then exit 1;fi
date -u | tee "$OUT/DONE"
