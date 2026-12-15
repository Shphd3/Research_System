#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH=/data/250010109/dependency_packages/hf_transformers_qwen3:/data/250010109/dependency_packages/h768_tensorboard_analysis_220${PYTHONPATH:+:$PYTHONPATH}
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset A0_PRECHECK_SERIAL_LANES
evidence=/data/250010109/MoE_Router/experiments/1202_a0_mid_split/receipts
mkdir -p "$evidence"
sha256sum --check --quiet "$evidence/launch_files.sha256"
launcher=(python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4)
record_failure() {
    python - "$1" "$evidence" <<'PY'
import json,sys,time
from pathlib import Path
receipt=Path(sys.argv[2])/"startup_failure.json"
receipt.write_text(json.dumps(dict(process_exit=int(sys.argv[1]),at_unix=time.time()))+"\n")
out=receipt.parent.parent/"runs/formal/run_status.json"
if out.exists():
    data=json.loads(out.read_text())
    if data.get("status")=="RUNNING":
        data.update(status="FAILED",process_exit=int(sys.argv[1]))
        tmp=out.with_suffix(".failed.tmp");tmp.write_text(json.dumps(data)+"\n");tmp.replace(out)
PY
}
trap 'rc=$?; if ((rc)); then record_failure "$rc"; fi' EXIT
"${launcher[@]}" ../../1202_qo_training/hardware_e04.py --output "$evidence"
"${launcher[@]}" train.py --config configs/a0_8l_mid_split_hier_qo_submit.json
