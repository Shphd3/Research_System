#!/usr/bin/env bash
set -euo pipefail
node_rank="$1"; master_address="$2"; master_port="$3"; shift 3
set +u
source /usr/local/PPU_SDK/envsetup.sh
set -u
unset PYTORCH_CUDA_ALLOC_CONF
export NCCL_SOCKET_IFNAME=net0 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
cd "${RANKONE_PROJECT_DIR:?missing frozen source directory}"
exec torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$node_rank" --master-addr="$master_address" --master-port="$master_port" --max-restarts=0 train.py "$@"
