#!/usr/bin/env bash
# Submit one H100 Reserved node. Run "prepare" after the trainer smoke passes.
set -euo pipefail
mode=${1:-preview}
code=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
system=$(cd "$code/../../../.." && pwd)
root=/data/250010109/MoE_Router/experiments/1203_attention_encoder_split
export RESERVED_WORKSPACE=${RESERVED_WORKSPACE:-share}
export JOB_NAME=${JOB_NAME:-attn-encoder-split-e06-full}
export REMOTE_DIR="$root/source"
export REMOTE_CMD="python -u launch_workers.py run"
export RUN_ROOT="$root/receipts"
export POD_LOG_DIR="$RUN_ROOT/pod"
cd "$system"
case "$mode" in
    prepare)
        python "$code/launch_workers.py" prepare
        exit ;;
    preview) export DRY_RUN=1 ;;
    submit)
        test -s "$root/config/plan.json"
        test -s "$root/source/train.py"
        test -s "$root/receipts/train_smoke.json"
        export DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 SMOKE_GATE_PASSED=1
        mkdir -p "$RUN_ROOT"
        exec 9>"$RUN_ROOT/submit.lock"
        flock -n 9 || { echo 'Concurrent submission in progress' >&2; exit 2; } ;;
    *) echo 'Use prepare, preview or submit' >&2; exit 2 ;;
esac
exec bash templates/execution/acp_submit_reserved_workspace.sh
