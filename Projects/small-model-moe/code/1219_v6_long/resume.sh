#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test "${RESOURCE_PROFILE}" = h100-1-reserved
test "${IMAGE_ID}" = shphd-lite-0911
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
layer=/data/250010109/dependency_packages
export PYTHONPATH="$layer/dense_baseline_torch280_cu128_py310/site-packages:$layer/hf_transformers_qwen3:$layer/h768_tensorboard_analysis_220"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sha256sum --check --quiet receipts/release.sha256
cd src
exec python -u -c '
import torch, sys
print("Python",sys.version,"torch",torch.__version__,"cuda",torch.version.cuda,flush=True)
assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0)
print("adapter",torch.cuda.get_device_name(0),flush=True)
import h100_progress
h100_progress.install()
print("runtime=expert-row-padding watchdog=600s",flush=True)
import runpy
runpy.run_path("single.py",run_name="__main__")
' --arm "$1" --data ../input --out "../run_$1"
