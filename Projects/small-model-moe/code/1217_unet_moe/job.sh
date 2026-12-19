#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export UM_HOME=/data/250010109/MoE_Router/experiments/1217_unet_moe
export OUT="$UM_HOME/remote/$1/results" RELEASE=$1
mkdir "$OUT"
trap 'status=$?; if [[ $status != 0 ]]; then date -u | tee "$OUT/FAILED"; fi' EXIT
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
envdir=$(mktemp -d /tmp/um17-XXXXXXXX)
tar -xf "$UM_HOME/../1215_attention_update_allocation/env/runtime.tar" -C "$envdir"
export PYTHONPATH="/data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages:$envdir:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 CE_VERIFY_THREADS=4
declare -a ids=()
while read -r x;do [[ -n "$x" ]] && ids+=(--asset "$x");done < inputs.txt
python3 /data/250010109/Research_System/tools/check_assets.py --strict "${ids[@]}" --output "$OUT/checked.json"
if grep -q '"offline": "a0_scale"' "$1.json"; then
  sha256sum --check --status native.txt
  export PYTHONPATH="$PWD/native:$PWD/native/vendor:$PYTHONPATH"
  export A0_TMP=$(mktemp -d /tmp/a0-XXXXXXXX)
  export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
  for mode in engineering train;do
    python3 -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 a0_trial.py "$1" "$mode"
    python3 -u a0_verify.py "$1" "$mode"
  done
elif grep -q '"offline": "boundary"' "$1.json"; then
  python3 -u boundary_replay.py "$1"
elif grep -q '"offline": "route_sae"' "$1.json"; then
  python3 -u functional_probe.py "$1"
else
  python3 -u remote.py "$1"
fi
date -u |tee "$OUT/DONE"

