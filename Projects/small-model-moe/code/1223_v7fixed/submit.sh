#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source .research/runtime/1222_v7full/env.sh
export REMOTE_DIR=/data/250010109/MoE_Router/experiments/1223_v7fixed
export RUN_ROOT="$REMOTE_DIR/receipts" SCO_PROFILE=h100-1-spot
export SCO_ACP_COMPONENT="$RUN_ROOT/acp-resume.sh"
export ACP_COMPAT_PORT="${CHECK_PORT:-21636}"
export JOB_NAME=v7-fixedhistory-d384-1223 REMOTE_CMD='bash src/launch.sh fixed'
if [[ ${DRY_RUN:-1} == 0 ]]; then
    test ! -d "$REMOTE_DIR/run_fixed"
    test -s "$RUN_ROOT/fixed.dry"
    grep -q '^Aligned with actual D init and schedule' "$RUN_ROOT/verify.log"
    grep -q '^quota_type .*spot' "$RUN_ROOT/fixed.dry"
    ! compgen -G "$RUN_ROOT/submit-$JOB_NAME-*.json" >/dev/null || exit 9
    sha256sum --check --quiet "$RUN_ROOT/program.sha256"
    (cd "$REMOTE_DIR"; sha256sum --check --quiet receipts/release.sha256)
fi
bash templates/execution/acp_submit_template.sh
