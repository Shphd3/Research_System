set -euo pipefail
cd /data/250010109/Research_System
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
python "$SRC/asset_outputs.py" "$1"
python "$SRC/word_stats.py" "$2" "${2}_stats"
python tools/check_assets.py --strict --asset data_e07_chinese_fields_20261214 --asset "checkpoint_e07_${1}_v5_20261214" --output "$WORK/inputs/transfer-$2.json"
python "$SRC/word_transfer.py" "$2" "${2}_transfer"
