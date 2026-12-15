#!/usr/bin/env bash
set -euo pipefail
project=/data/250010109/Research_System/Projects/small-model-moe/code/hd4_causal_followup
exp=/data/250010109/MoE_Router/experiments
out=$exp/1130_hd4_causal_followup
orig=$exp/1127_qwen_hd4_oracle
base=$exp/20261031_dense_order_aligned_moe_baseline
sd=$exp/1125_sd_moe
runtime=/tmp/1130-causal-spectral
packages=/data/250010109/dependency_packages
exec 8>/tmp/1130-causal-spectral.lock
flock 8
if [[ ! -e $runtime/.ready ]]; then
  mkdir -p "$runtime"
  tar -xf "$orig/runtime/spectral.tar" -C "$runtime"
  touch "$runtime/.ready"
fi
flock -u 8
sha256sum --check --status "$out/release.sha256"
test "$RESOURCE_PROFILE" = 5090-4-spot
export PYTHONPATH="$project:$orig:$sd/standard_5090:$sd:$base:$base/vendor:$exp/1126_v62_tree:$packages/dense_baseline_torch280_cu128_py310/site-packages:$runtime/lib/python3.10/site-packages"
export LD_LIBRARY_PATH="$runtime/lib:${LD_LIBRARY_PATH:-}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_NCCL_ASYNC_ERROR_HANDLING=1
py=python
"$py" - <<'PY'
import importlib.util
from pathlib import Path
import torch
source = Path("/data/250010109/MoE_Router/experiments/1123_four_leaf/scaling_1124/three_models/model.py")
spec = importlib.util.spec_from_file_location("qwen_extract_preflight",source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert hasattr(module,"Qwen3_5TextModel")
assert torch.__version__.startswith("2.8.") and torch.version.cuda=="12.8"
assert torch.cuda.device_count() == 4
for i in range(4):
    p = torch.cuda.get_device_properties(i)
    assert "5090" in p.name and (p.major,p.minor)==(12,0) and p.total_memory > 30*2**30
    x = torch.ones((256,256),device=f"cuda:{i}",dtype=torch.bfloat16)
    assert (x@x)[0,0].item()==256
print("Verified four physical RTX 5090s:", [torch.cuda.get_device_name(i) for i in range(4)])
PY
unset MASTER_ADDR MASTER_PORT WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK
launch() {
  "$py" -m torch.distributed.run --standalone --nproc_per_node 4 --max_restarts 0 "$project/shuffled_train.py" "$@"
}
handoff() {
  "$py" -m torch.distributed.run --standalone --nproc_per_node 4 --max_restarts 0 "$project/handoff.py" "$@"
}
report() {
  if ! "$py" -u "$project/trajectory.py" --mode all; then
    echo "Analysis plotting needs the project CPU runtime. Preserved all evaluation payloads."
  fi
  "$py" -u "$project/report.py"
}
if [[ "${1:-}" == shuffled ]]; then
  test -s "$out/branch_causal_interventions.csv"
  launch smoke 5
  launch smoke 6
  "$py" - <<'PY'
import json
from pathlib import Path
import gate
gate.P = Path("/data/250010109/MoE_Router/experiments/1130_hd4_causal_followup")
arm = "Qwen-HD4-Oracle"
result = gate.qualify(arm,end=6)
(gate.P/"runs"/"smoke"/arm/"passed.json").write_text(json.dumps(result,indent=2)+"\n")
print("Frozen mapping smoke accepted")
PY
  launch formal 1908
  "$py" - <<'PY'
import json
from pathlib import Path
root = Path("/data/250010109/MoE_Router/experiments/1130_hd4_causal_followup/runs/formal/Qwen-HD4-Oracle")
evals = {json.loads(p.read_text())["tokens"]:p for p in root.glob("eval_*.json")}
for tokens in (62_652_416,250_000_000,500_000_000):
    assert evals[tokens].with_name(evals[tokens].name.replace("eval_", "positions_")).with_suffix(".npz").is_file()
    assert (root/"milestones"/f"token_{tokens:012d}"/"state.pt").is_file()
(root/"training_completed.json").write_text(json.dumps({"tokens":500_000_000,"step":1908,
    "evals":{t:str(p) for t,p in evals.items()}},indent=2)+"\n")
PY
  "$py" -u "$project/gate2.py" stage2
  report
  test -s "$out/stage2_verified.json"
  sha256sum --check --status "$out/handoff_release.sha256"
  handoff
  if "$py" -u "$project/gate2.py" extension; then
    handoff --extend-to-3b
  fi
  report
else
  echo 'Unknown workflow' >&2
  exit 2
fi
