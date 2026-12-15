#!/usr/bin/env bash
set -euo pipefail
repo=/data/250010109/Research_System
run=/data/250010109/MoE_Router/experiments/1204_independent_qk
export SCO_PROFILE=h100-2x2-reserved-sd-moe SCO_IMAGE=shphd-lite-0911 JOB_NAME=e06-independent-qk-s17-full
export REMOTE_DIR="$run/release" REMOTE_CMD='bash worker.sh' RUN_ROOT="$run/receipts" POD_LOG_DIR="$run/receipts/pod"
export ACP_COMPAT_PORT=18087
tmpl="$repo/templates/execution/acp_submit_template.sh"
if [[ "${1:-preview}" == preview ]]; then exec env DRY_RUN=1 bash "$tmpl"; fi
[[ "$1" == submit ]]
exec 9>"$RUN_ROOT/submit.lock"; flock -n 9
guide=/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py
python "$guide" --workspace share jobs list --user-name 250010109 --page-size 100 -o json |
  python -c 'import json,sys,os; assert not any(j.get("display_name")==os.environ["JOB_NAME"] for j in json.load(sys.stdin))'
python - "$run" <<'PY'
import hashlib,json,math,sys
from pathlib import Path
r=Path(sys.argv[1])
assert not (r/'formal').exists()
assert not any(json.loads(f.read_text())['status']=='SUBMITTED' for f in (r/'receipts').glob('submit-e06-*.json'))
assert json.loads((r/'receipts/functional.json').read_text())['status']=='PASS'
cfg=r/'release/config.json'
c=json.loads(cfg.read_text())
history=[json.loads(x) for x in (r/'local_real1_final/history.jsonl').read_text().splitlines()]
start,=filter(lambda d:d['event']=='start',history)
assert start['config_sha256']==hashlib.sha256(cfg.read_bytes()).hexdigest()
row,=filter(lambda d:d['event']=='train',history)
assert row['step']==1 and row['valid_targets']==262144 and math.isfinite(row['train_nll'])
assert json.loads((r/'local_real1_final/run_status.json').read_text())['status']=='PRECHECK_COMPLETE'
base=json.loads(Path(c['a0_reference']['resolved_config']).read_text())['config']
same={'max_steps':c['training']['max_steps'], 'micro_batch_size':c['training']['micro_batch_size'],
      'gradient_accumulation_steps':c['training']['grad_accum_steps'], 'world_size':c['distributed']['world_size'],
      'seed':c['run']['seed'], 'data_manifest_path':c['data']['manifest'],
      'learning_rate':c['optimizer']['lr'], 'warmup_steps':c['optimizer']['warmup_steps'],
      'validation_every_updates':c['run']['eval_every'], 'checkpoint_every_updates':c['run']['checkpoint_every']}
for key,v in same.items(): assert base[key]==v,(key,base[key],v)
PY
(cd "$REMOTE_DIR" && sha256sum --check --quiet "$RUN_ROOT/release.sha256")
exec env DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 SMOKE_GATE_PASSED=1 bash "$tmpl"
