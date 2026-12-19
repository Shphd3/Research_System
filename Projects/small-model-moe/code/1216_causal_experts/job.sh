#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CE_HOME=/data/250010109/MoE_Router/experiments/1216_causal_experts
export OUT="$CE_HOME/remote/$1/results" RELEASE=$1
mkdir "$OUT"
sha256sum --check --status code.sha256
sha256sum --check --status data.sha256
test "$RESOURCE_PROFILE" = "$(cat profile.txt)"
test "$IMAGE_ID" = shphd-lite-0911
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv | tee "$OUT/devices.csv"
case "$RESOURCE_PROFILE" in
  5090-4-reserved) [[ $(grep -c 5090 "$OUT/devices.csv") == 4 ]] ;;
  5090-2-spot) [[ $(grep -c 5090 "$OUT/devices.csv") == 2 ]]; export EXPERIMENT_GPUS=2 ;;
  h100-4-reserved) [[ $(grep -c H100 "$OUT/devices.csv") == 4 ]] ;;
  *) exit 41 ;;
esac
date -u | tee "$OUT/start"
envdir=$(mktemp -d /tmp/ce16-XXXXXXXX)
tar -xf "$CE_HOME/../1215_attention_update_allocation/env/runtime.tar" -C "$envdir"
export PYTHONPATH="/data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages:$envdir:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
declare -a ids=()
while read -r x;do [[ -n "$x" ]] && ids+=(--asset "$x");done < inputs.txt
python3 /data/250010109/Research_System/tools/check_assets.py --strict "${ids[@]}" --output "$OUT/checked.json"
python3 -u remote.py "$1"
date -u |tee "$OUT/DONE"
