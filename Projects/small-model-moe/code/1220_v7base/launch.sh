#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test "${RESOURCE_PROFILE}" = 5090-2-spot
test "${IMAGE_ID}" = shphd-lite-0911
stage="$1"
mb="$2"
test "$mb" = 8 || test "$mb" = 4
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
layer=/data/250010109/dependency_packages
export PYTHONPATH="$layer/dense_baseline_torch280_cu128_py310/site-packages:$layer/hf_transformers_qwen3:$layer/h768_tensorboard_analysis_220"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sha256sum --check --quiet receipts/release.sha256
cd src
python -u - <<'PY'
import torch,sys
print("Python",sys.version,"torch",torch.__version__,"cuda",torch.version.cuda)
assert torch.cuda.device_count()==2 and "sm_120" in torch.cuda.get_arch_list()
for i in range(2):
    print(i,torch.cuda.get_device_name(i))
    assert torch.cuda.get_device_capability(i)==(12,0) and "5090" in torch.cuda.get_device_name(i)
PY
launch=(python -m torch.distributed.run --standalone --nproc_per_node=2 train_base.py --data ../input --micro-batch "$mb")
case "$stage" in
  smoke)
    test ! -e "../smoke$mb/checkpoint.pt"
    "${launch[@]}" --out "../smoke$mb" --smoke-through 2
    test -s "../smoke$mb/checkpoint.pt"
    exec "${launch[@]}" --out "../smoke$mb" --smoke-through 3 ;;
  train)
    (cd ..; sha256sum -c --quiet "receipts/approved$mb.sha256")
    exec "${launch[@]}" --out ../run ;;
  *) exit 2 ;;
esac
