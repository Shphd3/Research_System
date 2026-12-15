#!/usr/bin/env bash
# The ACP node mounts exactly the same code and model inputs used by the local smoke.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
run_root=/data/250010109/MoE_Router/experiments/1202_qo_training
run_dir="$run_root/runs/shared_s17"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
launcher=(python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4)
"${launcher[@]}" hardware_e04.py --output "$run_root/receipts"
"${launcher[@]}" train_e04.py --run-dir "$run_dir" --require-world-size 4
python evaluate_e04.py --run-dir "$run_dir"
