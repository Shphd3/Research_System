set -euo pipefail
cd /data/250010109/Research_System
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
python tools/check_assets.py --strict --asset data_common_tail_popqa_pair_panel_e01_20261210 --asset model_qwen3_8b_base_shared_20261210 --asset analysis_e05_qkv_bridge_20261214 --asset tokenizer_qwen3_0p6b_base_official_a5 --output "$WORK/inputs/$1.json"
python "$SRC/position_precision.py" "$1"
