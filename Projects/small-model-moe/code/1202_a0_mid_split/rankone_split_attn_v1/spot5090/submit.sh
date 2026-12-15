#!/usr/bin/env bash
set -euo pipefail
repo=/data/250010109/Research_System
run=/data/250010109/MoE_Router/experiments/1202_a0_mid_split/spot5090
export SCO_PROFILE=5090-4-spot SCO_IMAGE=shphd-lite-0911 JOB_NAME=e05-a0-mid-qo-s17-5090-full
export REMOTE_DIR="$run/release" REMOTE_CMD='bash worker.sh' RUN_ROOT="$run/receipts" POD_LOG_DIR="$run/receipts/pod"
cd "$REMOTE_DIR"
sha256sum -c --quiet "$RUN_ROOT/release.sha256"
case "${1:-preview}" in
preview) export DRY_RUN=1 ;;
submit)
  export ACP_COMPAT_PORT=18087
  guide=/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide
  python "$guide/sco_workspace.py" --workspace share jobs list --user-name 250010109 --page-size 100 -o json | python -c 'import json,sys,os; jobs=json.load(sys.stdin); assert not any(j.get("display_name")==os.environ["JOB_NAME"] for j in jobs), "existing job"'
  exec 9>"$RUN_ROOT/submit.lock"; flock -n 9
  python - "$run" <<'PY'
import json,sys,hashlib
from pathlib import Path
r=Path(sys.argv[1])
assert not any(json.loads(p.read_text())['status']=='SUBMITTED' for p in (r/'receipts').glob('submit-*.json'))
assert not (r/'formal').exists()
assert [i['status'] for i in json.loads((r/'gates_local_28/audit_results.json').read_text())['tests']]==['PASS']*7
receipt=json.loads((r.parent/'audit/real5_final/gate3.json').read_text())
assert receipt['pass'] and receipt['config_sha256']==hashlib.sha256((r/'release/configs/a0_8l_mid_split_hier_qo_submit.json').read_bytes()).hexdigest()
PY
  export DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 SMOKE_GATE_PASSED=1 ;;
*) exit 2 ;;
esac
exec bash "$repo/templates/execution/acp_submit_template.sh"
