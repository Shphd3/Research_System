set -euo pipefail
cd /data/250010109/Research_System
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
export ACP_COMPAT_PORT=18087
if [ "${DRY_RUN:-1}" = 0 ]; then
 python3 "$BASE/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py" --workspace share jobs list --user-name 250010109 --page-size 1 -o json > "$WORK/inputs/workspace-$1.txt"
fi
export SCO_PROFILE=h100-1-reserved SCO_IMAGE=shphd-lite-0911
export REMOTE_DIR="$WORK" RUN_ROOT="$WORK/acp_receipts"
export JOB_NAME="$1" REMOTE_CMD="$2"
bash templates/execution/acp_submit_template.sh
