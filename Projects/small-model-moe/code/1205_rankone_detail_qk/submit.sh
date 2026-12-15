#!/usr/bin/env bash
set -euo pipefail
repo=/data/250010109/Research_System
run=/data/250010109/MoE_Router/experiments/1205_rankone_detail_qk
attempt="${DETAIL_ATTEMPT:-01}"
export SCO_PROFILE=h100-2x2-reserved-sd-moe SCO_IMAGE=shphd-lite-0911
export JOB_NAME="rankone-detail-qk-s17-50b-$attempt" REMOTE_DIR="$run/release_$attempt"
export DETAIL_OUTPUT_NAME="${DETAIL_OUTPUT_NAME:-formal}"
printf -v REMOTE_CMD 'DETAIL_ATTEMPT=%q DETAIL_RESUME=%q DETAIL_OUTPUT_NAME=%q bash worker_detail.sh' "$attempt" "${DETAIL_RESUME:-}" "$DETAIL_OUTPUT_NAME"
export REMOTE_CMD RUN_ROOT="$run/receipts" POD_LOG_DIR="$run/receipts/pod" ACP_COMPAT_PORT=18087
template="$repo/templates/execution/acp_submit_template.sh"
if [[ "${1:-preview}" == preview ]]; then exec env DRY_RUN=1 bash "$template"; fi
[[ "$1" == submit ]]
exec 9>"$RUN_ROOT/submission.lock"
flock -n 9
(cd "$REMOTE_DIR" && sha256sum --check --quiet "$RUN_ROOT/release_$attempt.sha256")
python - "$run" "$attempt" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
attempt = sys.argv[2]
receipt = root / "receipts"
approved = json.loads((receipt / f"qualification_{attempt}.json").read_text())
assert approved["status"] == "PASS"
release = receipt / f"release_{attempt}.sha256"
assert approved["release_manifest_sha256"] == hashlib.sha256(release.read_bytes()).hexdigest()
for path in receipt.glob("submit-rankone-detail-qk-*.json"):
    record = json.loads(path.read_text())
    if record.get("status") == "SUBMITTED":
        assert record.get("job_name") != os.environ["JOB_NAME"], path
        terminal = json.loads(path.with_suffix(".terminal.json").read_text())
        assert terminal["state"] in {"FAILED", "SUCCEEDED", "STOPPED", "SUSPENDED"}
if not os.environ.get("DETAIL_RESUME"):
    output = os.environ["DETAIL_OUTPUT_NAME"]
    assert Path(output).name == output and not (root / output).exists()
PY
exec env DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 SMOKE_GATE_PASSED=1 bash "$template"
