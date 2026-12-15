#!/usr/bin/env bash
set -euo pipefail
lane=${1:?single-card lane index}
export DRY_RUN=${2:-1}
export SCO_PROFILE=h100-1-reserved ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1
export ACP_COMPAT_PORT=${ACP_COMPAT_PORT:-18087}
export JOB_NAME=lookup-e02-${lane}
export REMOTE_DIR=/data/250010109/Research_System/Projects/small-model-moe/code/1202_twohop_sae_routing
export RUN_ROOT=/data/250010109/MoE_Router/experiments/1202_twohop_sae_routing/receipts
export POD_LOG_DIR="${RUN_ROOT}/pod"
export REMOTE_CMD="python dispatch.py worker ${lane}"
bash templates/execution/acp_submit_template.sh
