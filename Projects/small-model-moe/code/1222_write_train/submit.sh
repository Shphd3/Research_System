#!/bin/bash
set -eu
source .research/runtime/1222_write_train/env.sh
case "$1" in l5|l8) ;; *) exit 2 ;; esac
export JOB_NAME="v7-write-$1-d384-1222" REMOTE_CMD="bash src/launch.sh $1"
if [[ ${DRY_RUN:-1} == 0 ]]; then
    test -s "$RUN_ROOT/$1.dry"
    grep -q "^$1 match init" "$RUN_ROOT/verify.log"
    ! compgen -G "$RUN_ROOT/submit-$JOB_NAME-*.json" >/dev/null || exit 9
    test ! -d "$REMOTE_DIR/run_$1"
fi
bash templates/execution/acp_submit_template.sh
