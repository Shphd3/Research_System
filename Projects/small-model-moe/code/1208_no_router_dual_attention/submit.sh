#!/usr/bin/env bash
set -euo pipefail
repo=/data/250010109/Research_System
root=/data/250010109/MoE_Router/experiments/1208_no_router_dual_attention
export SCO_PROFILE="${NO_ROUTER_SCO_PROFILE:-h100-2x2-reserved-sd-moe}" SCO_IMAGE=shphd-lite-0911
export JOB_NAME=no-router-common-tail-half-a0-1b-s17-full
export REMOTE_DIR="$root/release" RUN_ROOT="$root/receipts" POD_LOG_DIR="$root/receipts/pod"
export REMOTE_CMD='source activate.sh && exec python -u worker.py'
template="$repo/templates/execution/acp_submit_template.sh"
if [[ "${1:-preview}" == preview ]]; then
    exec env DRY_RUN=1 bash "$template"
fi
[[ "$1" == submit ]]
exec 9>"$RUN_ROOT/submission.lock"
flock -n 9
(cd "$REMOTE_DIR" && sha256sum --check --quiet "$RUN_ROOT/release.sha256")
sha256sum --check --quiet "$RUN_ROOT/dependencies.sha256"
python - "$root" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
receipts = root / "receipts"
q = json.loads((receipts/"local_qualification.json").read_text())
assert q["status"] == "PASS"
assert q["release_manifest_sha256"] == hashlib.sha256((receipts/"release.sha256").read_bytes()).hexdigest()
assert not list(receipts.glob("submit-no-router-common-tail-half-a0-1b-s17-*.json"))
PY
exec env DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 SMOKE_GATE_PASSED=1 bash "$template"
