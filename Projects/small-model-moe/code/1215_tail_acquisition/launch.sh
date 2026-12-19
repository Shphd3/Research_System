#!/usr/bin/env bash
# Run from Research_System. One reviewed bundle per attempt.
set -euo pipefail
attempt=$1
[[ "$attempt" =~ ^r[0-9]+$ ]]
export SCO_PROFILE=5090-4-reserved SCO_IMAGE=shphd-lite-0911 ACP_COMPAT_PORT=18087
export REMOTE_DIR=/data/250010109/MoE_Router/experiments/1215_tail_acquisition/E03
export RUN_ROOT="$REMOTE_DIR/acp_receipts"
HELPER=/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py
src=Projects/small-model-moe/code/1215_tail_acquisition
prev=Projects/small-model-moe/code/1215_attention_update_allocation
export JOB_NAME="acq3-1215-$attempt"
ver="$REMOTE_DIR/registered/$attempt"
export REMOTE_CMD="timeout 120m bash $ver/job.sh $attempt"
mkdir -p "$RUN_ROOT"
sha256sum --check --status "$REMOTE_DIR/registered/approval.sha256"
sha256sum --check --status "$REMOTE_DIR/inputs/deps.sha256"
if [[ "$2" == dry ]]; then
  mkdir "$ver"
  cp -r "$src"/{acquisition,launch.sh,job.sh} "$ver"/
  cp "$prev"/{world,tiny,telemetry,synthetic,split}.py "$ver"/
  (cd "$ver"; sha256sum -- acquisition/*.py acquisition/*.json *.py *.sh > code.sha256)
  DRY_RUN=1 bash templates/execution/acp_submit_template.sh | tee "$ver/plan.txt"
  exit 0
fi
[[ "$2" == submit && -s "$ver/plan.txt" && ! -d "$REMOTE_DIR/$attempt" ]] || exit 1
(cd "$ver"; sha256sum --check --status code.sha256)
if compgen -G "$RUN_ROOT/submit-$JOB_NAME-*.json" >/dev/null; then exit 1; fi
python3 "$HELPER" --workspace share jobs list --user-name 250010109 --page-size 100 -o json |
   python3 "$prev/receipt.py" list >"$ver/active.json"
cat "$ver/active.json"
if grep -q 'acq3-1215-' "$ver/active.json";then exit 1;fi
DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 bash templates/execution/acp_submit_template.sh
