#!/usr/bin/env bash
set -euo pipefail
lane=${1:?worker number}
export DRY_RUN=${2:-1} SCO_PROFILE=h100-1-reserved ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 ACP_COMPAT_PORT=18087
export JOB_NAME=entity-e03-lane-${lane}
export REMOTE_DIR=/data/250010109/Research_System/Projects/small-model-moe/code/1202_entity_routing
export RUN_ROOT=/data/250010109/MoE_Router/experiments/1202_entity_routing/receipts
export POD_LOG_DIR="${RUN_ROOT}/pod"
export REMOTE_CMD="python queue_e03.py worker ${lane}"
bash templates/execution/acp_submit_template.sh
