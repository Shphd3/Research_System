#!/usr/bin/env bash
set -euo pipefail
slot=${1:?slot number}
case "$slot" in 0|1|2|3) ;; *) exit 2 ;; esac
mode=${2:-preview}
code=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
system=$(cd "$code/../../../.." && pwd)
root=/data/250010109/MoE_Router/experiments/1203_attention_encoder_split
export SCO_PROFILE=h100-1-reserved ACP_COMPAT_PORT=18087
export REMOTE_DIR="$root/single_source"
export REMOTE_CMD="python -u launch_single.py $slot"
export JOB_NAME=${JOB_NAME:-attn-encoder-e06-slot${slot}-full}
export RUN_ROOT="$root/receipts/single"
export POD_LOG_DIR="$root/receipts/pod"
mkdir -p "$RUN_ROOT"
cd "$system"
case "$mode" in
  preview) export DRY_RUN=1 ;;
  submit)
    test -s "$RUN_ROOT/original_suspended.json"
    test -s "$root/receipts/train_smoke.json"
    test -s "$REMOTE_DIR/launch_single.py"
    test -s "$RUN_ROOT/launcher_sha256.json"
    exec 9>"$RUN_ROOT/submit-slot$slot.lock"
    flock -n 9 || exit 2
    shopt -s nullglob
    receipts=("$RUN_ROOT"/submit-"$JOB_NAME"-*.json)
    if ((${#receipts[@]})); then echo "Existing submission receipt $JOB_NAME" >&2; exit 2; fi
    export DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 SMOKE_GATE_PASSED=1 ;;
  *) exit 2 ;;
esac
exec bash templates/execution/acp_submit_template.sh
