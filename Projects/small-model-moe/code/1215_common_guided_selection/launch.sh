#!/usr/bin/env bash
# From Research_System, launch.sh r01 dev dry, inspect the tuple, then submit.
set -euo pipefail
attempt="$1"
stage="$2"
[[ "$attempt" =~ ^r[0-9]+$ && "$stage" =~ ^(dev|confirm)$ ]]
base=/data/250010109/MoE_Router/experiments/1215_common_guided_selection/E10
proto=research/small-model-moe/main/experiments/08_common_tail_attention_overlap/E10_common_guided_selection/protocol.md
code=Projects/small-model-moe/code
here="$code/1215_common_guided_selection"
export REMOTE_DIR="$base/$attempt"
pkg="$REMOTE_DIR/release/$stage"
export SCO_PROFILE=h100-1-reserved SCO_IMAGE=shphd-lite-0911 ACP_COMPAT_PORT=18087
export RUN_ROOT="$REMOTE_DIR/acp_receipts" JOB_NAME="cgs1215-$stage-$attempt"
export REMOTE_CMD="bash $pkg/job.sh $stage"
helper=/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py
sha256sum --check "$base/registry/frozen.sha256"
if [[ "$stage" == confirm ]]; then
    python3 -c "import json; assert json.load(open('$REMOTE_DIR/dev.json'))['ready']"
    export JOB_NAME="cgs1215-full-$attempt" SMOKE_GATE_PASSED=1
fi
if [[ "$3" == dry ]]; then
    mkdir -p "$RUN_ROOT" "$REMOTE_DIR/release"
    mkdir "$pkg"
    cp "$here"/*.py "$here"/*.sh "$code/1205_looped_layer_exp1/experiment1.py" "$proto" "$pkg/"
    git rev-parse HEAD > "$pkg/git-base.txt"
    cp "$base/inputs/$stage/manifest.json" "$pkg/input-manifest.json"
    (cd "$pkg" && sha256sum *.py *.sh *.md *.txt *.json "$base/inputs/$stage/manifest.json" >code.sha256)
    DRY_RUN=1 bash templates/execution/acp_submit_template.sh | tee "$pkg/dry-run.txt"
    exit 0
fi
[[ "$3" == submit && -s "$pkg/dry-run.txt" && ! -d "$REMOTE_DIR/$stage" ]]
(cd "$pkg" && sha256sum --check --status code.sha256)
if compgen -G "$RUN_ROOT/submit-$JOB_NAME-*.json" >/dev/null; then exit 1; fi
python3 "$helper" --workspace share jobs list --user-name 250010109 --page-size 30 -o table >"$RUN_ROOT/existing-$stage.txt"
if grep -q "$JOB_NAME" "$RUN_ROOT/existing-$stage.txt"; then exit 1; fi
DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 bash templates/execution/acp_submit_template.sh
