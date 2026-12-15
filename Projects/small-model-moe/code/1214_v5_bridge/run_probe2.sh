set -euo pipefail
cd /data/250010109/Research_System
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
python tools/check_assets.py --strict --asset data_common_tail_popqa_pair_panel_e01_20261210 --asset analysis_common_tail_v1_e01_20261210 --asset model_qwen3_0p6b_base_official_a5 --asset tokenizer_qwen3_0p6b_base_official_a5 --asset data_e05_lexical_repeat_20261214 --asset dclm_pair_v1 --output "$WORK/inputs/probe$1.json"
nvidia-smi --query-gpu=name,memory.total,uuid --format=csv
failure=0
if ! python "$SRC"/stream_grad.py "stream_grad$1";then failure=1;fi
if ! python "$SRC"/extra.py "extra$1";then failure=1;fi
exit $failure
