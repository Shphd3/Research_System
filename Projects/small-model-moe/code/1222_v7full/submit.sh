#!/bin/bash
set -eu
source .research/runtime/1222_v7full/env.sh
case "$1" in
    smoke) export JOB_NAME=v7-write-smoke-d384-1222 REMOTE_CMD="V7_FIRST_ONLY=1 bash src/launch.sh full"
           test ! -d "$REMOTE_DIR/run_full" ;;
    full) export JOB_NAME=v7-write-full-d384-1222 REMOTE_CMD="bash src/launch.sh full"
          if [[ ${DRY_RUN:-1} == 0 ]]; then
            test -s "$REMOTE_DIR/run_full/checkpoint.pt"
            test -s "$RUN_ROOT/first-pass.log"
            grep -q '^PASS full step 1' "$RUN_ROOT/first-pass.log"
          fi ;;
    *) exit 2 ;;
esac
if [[ ${DRY_RUN:-1} == 0 ]]; then
    test -s "$RUN_ROOT/$1.dry"
    grep -q "^full match init" "$RUN_ROOT/verify.log"
    ! compgen -G "$RUN_ROOT/submit-$JOB_NAME-*.json" >/dev/null || exit 9
    (cd "$REMOTE_DIR"; sha256sum --check --quiet receipts/release.sha256)
fi
bash templates/execution/acp_submit_template.sh
