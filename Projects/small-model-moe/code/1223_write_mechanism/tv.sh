set -eu
source Projects/small-model-moe/code/1223_write_mechanism/env.sh
export PYTHONPATH="$WM:$C/1223_k_overlap:$PYTHONPATH"
export KOUT="$WO/../1223_k_overlap"
python -u "$WM/global_tv.py" > "$WO/common_tv.log" 2>&1
