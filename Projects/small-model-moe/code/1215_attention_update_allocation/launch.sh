#!/usr/bin/env bash
# Run from the Research_System root. Always dry-run before the matching submit.
set -euo pipefail
export SCO_PROFILE=5090-4-reserved SCO_IMAGE=shphd-lite-0911 ACP_COMPAT_PORT=18087
export REMOTE_DIR=/data/250010109/MoE_Router/experiments/1215_attention_update_allocation
export RUN_ROOT=$REMOTE_DIR/acp_receipts
HELPER=/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py
SRC=Projects/small-model-moe/code/1215_attention_update_allocation
stage=$1
attempt=$2
[[ "$stage" =~ ^[a-z0-9]+$ && "$attempt" =~ ^[a-z0-9]+$ ]]
export JOB_NAME="attention1215-$stage-$attempt"
ver="$REMOTE_DIR/registered/$stage-$attempt"
export REMOTE_CMD="bash $ver/job.sh $stage $attempt"
mkdir -p "$RUN_ROOT"
if [[ "$3" == dry ]]; then
  mkdir "$ver"
  cp "$SRC"/*.py "$SRC"/*.sh "$ver"/
  cp Projects/small-model-moe/code/1204_attention_cluster_hypothesis/{panel,attention_inputs}.py "$ver"/
  (cd "$ver"; sha256sum -- *.py *.sh > code.sha256)
  DRY_RUN=1 bash templates/execution/acp_submit_template.sh | tee "$ver/plan.txt"
  exit 0
fi
[[ "$3" == submit ]] && [[ -s "$ver/plan.txt" ]] || exit 1
(cd "$ver"; sha256sum --check --status code.sha256)
sha256sum --check --status "$REMOTE_DIR/registered/approval.sha256"
! compgen -G "$RUN_ROOT/submit-$JOB_NAME-*.json" >/dev/null || exit 1
python3 "$HELPER" --workspace share jobs list --user-name 250010109 --page-size 100 -o json | \
   python3 "$ver/receipt.py" list >"$ver/active.json"
cat "$ver/active.json"
DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 bash templates/execution/acp_submit_template.sh
