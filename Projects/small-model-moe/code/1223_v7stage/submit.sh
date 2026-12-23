#!/bin/bash
set -euo pipefail
source .research/runtime/1223_v7stage/env.sh
export ACP_COMPAT_PORT="${CHECK_PORT:-21655}"
export JOB_NAME=v7-stagefirst-d384-1223 REMOTE_CMD='bash src/launch.sh stage'
if [[ ${DRY_RUN:-1} == 0 ]]; then
    test ! -d "$REMOTE_DIR/run_stage"
    test -s "$RUN_ROOT/stage.dry"
    grep -q '^stage match init' "$RUN_ROOT/verify.log"
    grep -q '^source per reader' "$RUN_ROOT/verify.log"
    grep -q '^quota_type .*spot' "$RUN_ROOT/stage.dry"
    ! compgen -G "$RUN_ROOT/submit-$JOB_NAME-*.json" >/dev/null || exit 9
    sha256sum --check --quiet "$RUN_ROOT/program.sha256"
    (cd "$REMOTE_DIR"; sha256sum --check --quiet receipts/release.sha256)
fi
bash templates/execution/acp_submit_template.sh
