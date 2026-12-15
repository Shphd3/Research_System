#!/usr/bin/env bash
set -euo pipefail
repo=/data/250010109/Research_System
root=/data/250010109/MoE_Router/experiments/1206_head_sae_branch
attempt="${HEAD_SAE_ATTEMPT:-01}"
export SCO_PROFILE=h100-2x2-reserved-sd-moe SCO_IMAGE=shphd-lite-0911
policy="${HEAD_SAE_ROUTER_POLICY:-}"
export HEAD_SAE_ROUTER_POLICY="$policy"
export JOB_NAME="head-sae-a0-1b-s17-50b-full-$attempt" REMOTE_DIR="$root/release_$attempt"
if [[ -n "$policy" ]]; then
    export JOB_NAME="head-sae-common-s17-50b-full-$attempt"
    printf -v REMOTE_CMD 'source activate.sh && exec python -u worker.py %q %q %q' "$root" "$attempt" "$policy"
else
    printf -v REMOTE_CMD 'source activate.sh && exec python -u worker.py %q %q' "$root" "$attempt"
fi
export REMOTE_CMD RUN_ROOT="$root/receipts" POD_LOG_DIR="$root/receipts/pod" ACP_COMPAT_PORT="${ACP_COMPAT_PORT:-18098}"
template="$repo/templates/execution/acp_submit_template.sh"
if [[ "${1:-preview}" == preview ]]; then
    exec env DRY_RUN=1 bash "$template"
fi
[[ "$1" == submit ]]
exec 9>"$RUN_ROOT/submission.lock"
flock -n 9
(cd "$REMOTE_DIR" && sha256sum --check --quiet "$RUN_ROOT/release_$attempt.sha256")
sha256sum --check --quiet "$RUN_ROOT/dependencies.sha256"
python - "$RUN_ROOT" "$attempt" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

receipts = Path(sys.argv[1])
attempt = sys.argv[2]
record = json.loads((receipts / f"qualification_{attempt}.json").read_text())
release = receipts / f"release_{attempt}.sha256"
assert record["status"] == "PASS"
assert record["release_manifest_sha256"] == hashlib.sha256(release.read_bytes()).hexdigest()
if policy := os.environ.get("HEAD_SAE_ROUTER_POLICY"):
    assert record["policy_sha256"] == hashlib.sha256(Path(policy).read_bytes()).hexdigest()
for prior in receipts.glob("submit-head-sae-*.json"):
    if prior.name.endswith(".terminal.json"):
        continue
    old = json.loads(prior.read_text())
    if old["status"] == "SUBMITTED":
        terminal = json.loads(prior.with_suffix(".terminal.json").read_text())
        assert terminal["state"] in {"FAILED", "SUCCEEDED", "STOPPED", "SUSPENDED"}
PY
exec env DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 SMOKE_GATE_PASSED=1 bash "$template"
