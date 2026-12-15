set -euo pipefail
cd /data/250010109/Research_System
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
export OPENBLAS_NUM_THREADS=3
python tools/check_assets.py --strict --asset model_qwen3_0p6b_base_official_a5 --asset tokenizer_qwen3_0p6b_base_official_a5 --output "$WORK/inputs/$1.json"
python "$SRC/word_features.py" "$1"
