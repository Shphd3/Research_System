#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export ROOT=/data/250010109/MoE_Router/experiments/1216_fact_acquisition
export OUT="$ROOT/$1/$2"
mkdir "$OUT"
sha256sum --check --status code.sha256
test "$RESOURCE_PROFILE" = 5090-4-reserved
test "$IMAGE_ID" = shphd-lite-0911
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv | tee "$OUT/devices.csv"
[[ $(grep -c 5090 "$OUT/devices.csv") == 4 ]]
date -u | tee "$OUT/start"
envdir=$(mktemp -d /tmp/e10-XXXXXXXX)
tar -xf "$ROOT/../1215_attention_update_allocation/env/runtime.tar" -C "$envdir"
export PYTHONPATH="/data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages:$envdir:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
declare -a ids=()
while read -r x;do [[ -n "$x" ]] && ids+=(--asset "$x");done < inputs.txt
python3 /data/250010109/Research_System/tools/check_assets.py --strict "${ids[@]}" --output "$OUT/checked.json"
sha256sum --check --status "$ROOT/prepare/v01/streams.sha256"
if [[ "$1" = smoke ]];then
  GPU_ID=0 python3 -u run.py smoke 2>&1|tee "$OUT/smoke.log"
  test -s "$OUT/smoke.json"
  mkdir "$OUT/entry"
  GPU_ID=0 OUT="$OUT/entry" python3 -u run.py entry 2>&1|tee "$OUT/entry.log"
else
  pids=()
  for r in 0 1 2 3;do
    (GPU_ID=$r python3 -u run.py "$1" 2>&1|tee "$OUT/gpu$r.log") &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1;done
  test "$failed" = 0
fi
date -u |tee "$OUT/DONE"
