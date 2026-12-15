#!/usr/bin/env bash
set -euo pipefail
run=/data/250010109/MoE_Router/experiments/1202_a0_mid_split/spot5090
cd "$run/release"
sha256sum --check --quiet "$run/receipts/release.sha256"
test "${RESOURCE_PROFILE:?}" = 5090-4-spot
dep=/data/250010109/dependency_packages
export PYTHONPATH="$dep/dense_baseline_torch280_cu128_py310/site-packages:$dep/hf_transformers_qwen3:$dep/h768_tensorboard_analysis_220"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset A0_PRECHECK_SERIAL_LANES MASTER_ADDR MASTER_PORT RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK
python -c 'import torch; assert torch.__version__.startswith("2.8.") and torch.version.cuda=="12.8"; print(torch.__version__,torch.version.cuda,flush=True)'
launch=(python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 --max_restarts=0)
"${launch[@]}" hardware_5090.py --output "$run/receipts/hardware"
python verify_architecture.py --out "$run/gates_remote"
python - "$run/gates_remote/audit_results.json" <<'PY'
import json,sys
assert [(t['id'],t['status']) for t in json.load(open(sys.argv[1]))['tests']]==[(i,'PASS') for i in range(1,8)]
PY
"${launch[@]}" train.py --config configs/a0_8l_mid_split_hier_qo_submit.json --out-dir "$run/formal"
