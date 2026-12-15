#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../../../.." && pwd)
export RESERVED_WORKSPACE=share JOB_NAME=e05-a0-mid-split-qo-s17-full
export RUN_ROOT=/data/250010109/MoE_Router/experiments/1202_a0_mid_split/receipts
export POD_LOG_DIR="$RUN_ROOT/pod" REMOTE_DIR="$here" REMOTE_CMD='bash run_reserved.sh'
case "${1:-preview}" in
  preview) export DRY_RUN=1 ;;
  submit)
    export DRY_RUN=0
    cd "$here"
    python - <<'PY'
import hashlib,json
from pathlib import Path
p=Path('audit')
cfg=Path('configs/a0_8l_mid_split_hier_qo_submit.json')
receipt=json.loads((p/'real5_final/gate3.json').read_text())
assert receipt['pass'] and receipt['config_sha256']==hashlib.sha256(cfg.read_bytes()).hexdigest()
assert [t['status'] for t in json.loads((p/'receipt/audit_results.json').read_text())['tests']]==['PASS']*7
assert json.loads((p/'hybrid_final_4rank_gloo.json').read_text())['status']=='PASS'
out=Path(json.loads(cfg.read_text())['run']['out_dir'])
assert not out.exists() or not any(out.iterdir())
PY
    mkdir -p "$RUN_ROOT"
    exec 9>"$RUN_ROOT/submit.lock"
    flock -n 9
    sha256sum --check --quiet "$RUN_ROOT/launch_files.sha256"
    ;;
  *) exit 2 ;;
esac
exec bash "$repo/templates/execution/acp_submit_reserved_workspace.sh"
