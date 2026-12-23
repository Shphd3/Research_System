#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test "$RESOURCE_PROFILE" = h100-1-reserved
test "$IMAGE_ID" = shphd-lite-0911
exec 9>>pilot.lock
flock -n 9
test ! -e success
sha256sum --check --quiet release.sha256
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
layer=/data/250010109/dependency_packages
export PYTHONPATH="$PWD/src:$layer/dense_baseline_torch280_cu128_py310/site-packages:$layer/hf_transformers_qwen3:$layer/h768_tensorboard_analysis_220"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python - <<'PY'
import torch
print(torch.__version__,torch.cuda.get_device_name(0))
assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0)
assert 'H100' in torch.cuda.get_device_name(0) and torch.__version__.startswith('2.8.')
assert torch.cuda.get_device_properties(0).total_memory > 70*2**30 and hasattr(torch, '_grouped_mm')
PY
for STOP_STEP in 1 10 250 500 750 1000 1250 1500 1750 2000; do
    export STOP_STEP
    order="reuse base"
    if (( STOP_STEP==10 || STOP_STEP%500==0 )); then order="base reuse"; fi
    for arm in $order; do
        echo "$(date -u +%FT%TZ) arm=$arm through=$STOP_STEP"
        python -B -u src/pair_single.py --arm "$arm" --data /data/250010109/MoE_Router/experiments/1220_pair/d384/input --out "run_$arm"
    done
    python - <<'PY'
from pathlib import Path
import os,json,math
n=int(os.environ['STOP_STEP'])
def check(m):
    p=Path('run_'+m)
    s=json.loads((p/'smoke.json').read_text())
    assert s['passed'] and s['checkpoint_roundtrip'] and s['tensorboard_verified']
    assert s['input_sha256']=='08ee25f4a1c9a5bbeccd0406530fccebbbd2e45cb0ffda4ee7eec1df85702b93'
    a={}
    for file in sorted((p/m).glob('from*.jsonl')):
        for line in file.open():
            r=json.loads(line)
            if r['event']=='train':
                assert math.isfinite(r['loss']) and r['effective_tokens']==130944
                a[r['step']]=r['input_sha256'],r['lr']
            if r['event']=='eval': assert math.isfinite(r['loss']) and r['eval_targets']==1047552
    assert set(a)==set(range(1,n+1))
    return a
assert check('base')==check('reuse')
print('Matched inputs, rates and progress',n)
PY
done
date -u >success
