set -euo pipefail
cd /data/250010109/Research_System
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
bash "$SRC/run_ramp.sh" rampFit1
python "$SRC/recover_codes.py" codeFull1 100
