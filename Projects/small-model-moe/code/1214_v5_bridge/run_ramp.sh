set -euo pipefail
cd /data/250010109/Research_System
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
python tools/check_assets.py --strict --asset data_e07_chinese_fields_20261214 --asset checkpoint_e07_public_20261214 --asset checkpoint_e07_fixed_v5_20261214 --asset checkpoint_e07_blocks_v5_20261214 --output "$WORK/inputs/$1.json"
nvidia-smi --query-gpu=name,memory.total,uuid --format=csv
python "$SRC/word_ramp.py" "$@"
