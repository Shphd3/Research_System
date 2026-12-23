set -eu
source Projects/small-model-moe/code/1223_write_mechanism/env.sh
export PYTHONPATH="$WM:$C/1223_k_overlap:$PYTHONPATH"
export KOUT="$WO/../1223_k_overlap"
python -u "$WM/probe.py" base-61036 > "$WO/base1.log" 2>&1
python -u "$WM/spectrum.py" > "$WO/spec1.log" 2>&1 || echo "see spec1.log"
python -u "$WM/probe.py" base-1000 l5-1000 l8-1000 base-500 l5-500 l8-500 base-3000 l5-3000 l8-3000 base-6000 l5-6000 l8-6000 > "$WO/d2.log" 2>&1
