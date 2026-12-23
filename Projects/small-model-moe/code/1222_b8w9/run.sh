#!/usr/bin/env bash
set -eo pipefail
source Projects/small-model-moe/code/1222_b8w9/env.sh
python "$H17_CODE/prepare.py"
python -u "$H17_CODE/cross.py" base-15259 action_0 fresh_0 reserved_0 action_1 actionshift_0
python -u "$H17_CODE/cross.py" base-30518 action_0 fresh_0
python "$H17_CODE/score.py"
python "$H17_CODE/audit.py"
