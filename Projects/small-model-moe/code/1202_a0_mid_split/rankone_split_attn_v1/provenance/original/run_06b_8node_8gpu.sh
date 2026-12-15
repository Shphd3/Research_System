#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "usage: $0 <node-rank> <master-address> <master-port> [train.py arguments...]" >&2
  exit 2
fi

NODE_RANK="$1"
MASTER_ADDRESS="$2"
MASTER_PORT="$3"
shift 3
PROJECT_DIR="${RANKONE_PROJECT_DIR:-/mnt/workspace/odt/qwen3_rankone}"

if [[ -f /usr/local/PPU_SDK/envsetup.sh ]]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/local/PPU_SDK/envsetup.sh
  set -u
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_SOCKET_IFNAME="${RANKONE_NCCL_SOCKET_IFNAME:-net0}"
export CUDA_VISIBLE_DEVICES="${RANKONE_DEVICES:-0,1,2,3,4,5,6,7}"

cd "${PROJECT_DIR}"
exec torchrun \
  --nnodes=8 \
  --nproc-per-node=8 \
  --node-rank="${NODE_RANK}" \
  --master-addr="${MASTER_ADDRESS}" \
  --master-port="${MASTER_PORT}" \
  --max-restarts=0 \
  train.py "$@"
