set -euo pipefail
export SYS=/data/250010109/Research_System
export BASE=/data/250010109/MoE_Router/experiments
export WORK=$BASE/1214_v5_bridge
export SRC=$SYS/Projects/small-model-moe/code/1214_v5_bridge
source "$SYS"/Projects/small-model-moe/code/1214_evidence_gradient/env.sh
export PYTHONPATH="$PYTHONPATH:$BASE/20260930_natural_ntp_compatibility/runtime_packages"
export PYTHONUNBUFFERED=1
