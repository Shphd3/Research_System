#!/usr/bin/env bash
# Preview by default. Submit one allocation in the selected workspace after actual local smoke.
set -euo pipefail
mode=${1:-preview}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
export RESERVED_WORKSPACE=${RESERVED_WORKSPACE:-share}
export JOB_NAME=e04-qo-retention-s17-full
export RUN_ROOT=/data/250010109/MoE_Router/experiments/1202_qo_training/receipts
export POD_LOG_DIR="$RUN_ROOT/pod"
export REMOTE_DIR="$here"
export REMOTE_CMD='bash run_reserved.sh'
case "$mode" in
  preview) export DRY_RUN=1 ;;
  submit)
    export DRY_RUN=0
    : "${ALLOW_SUBMIT:?Set ALLOW_SUBMIT=1 for the authorized training}"
    : "${PROTOCOL_APPROVED:?Set PROTOCOL_APPROVED=1 for the authorized protocol}"
    : "${SMOKE_GATE_PASSED:?Set SMOKE_GATE_PASSED=1 after the local smoke has passed}"
    for script in train_e04.py evaluate_e04.py hardware_e04.py run_reserved.sh; do
      test -s "$here/$script" || { echo "Missing execution file $script" >&2; exit 2; }
    done
    mkdir -p "$RUN_ROOT"
    exec 9>"$RUN_ROOT/submit.lock"
    flock -n 9 || { echo "A submission is already in progress." >&2; exit 2; }
    ;;
  *) echo 'Usage: bash submit_reserved.sh [preview|submit]' >&2; exit 2 ;;
esac
exec bash "$repo/templates/execution/acp_submit_reserved_workspace.sh"
