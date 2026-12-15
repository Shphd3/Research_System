set -euo pipefail
cd /data/250010109/Research_System
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
python tools/check_assets.py --strict --asset model_qwen3_0p6b_base_official_a5 --asset tokenizer_qwen3_0p6b_base_official_a5 --asset data_e09_qwen_red_blue_20261214 --asset checkpoint_e09_cards_v5_20261214 --output "$WORK/inputs/$1.json"
nvidia-smi --query-gpu=name,memory.total,uuid --format=csv
python "$SRC/cards_long.py" "$@"
