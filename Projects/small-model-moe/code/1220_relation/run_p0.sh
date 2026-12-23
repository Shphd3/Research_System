#!/usr/bin/env bash
set -euo pipefail
J=Projects/small-model-moe/code/1220_relation
C=Projects/small-model-moe/code
R=/data/250010109/MoE_Router/experiments
W=$R/1219_v6_long/reserved384c
B=$R/1219_loop
Q=.research/runtime/1220_relation
O=${1:?supply new output directory}
mkdir -p "$O"
test -z "$(ls -A "$O")"
export PYTHONPATH="$PWD/$C/1220_kv:$PWD/$C/1219_loop:$PWD/.research/runtime/1219_value_test/deps:$R/1205_looped_layer_exp1/input/python" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m unittest discover -s "$J" -v
python "$J/panel.py" "$B/hrj/gpt2-tokenizer.json" "$O/panel.jsonl"
echo "99e3daba720553381b84fe9c068e903624aaac0edfcb49752c7c6f49e1277025  $O/panel.jsonl" | sha256sum -c -
for arm in full latest; do
 python -u "$J/infer.py" "$O/panel.jsonl" "$W/run_$arm/weights_030518.pt" "$arm" "$O/$arm.npz" 2>&1|tee "$O/$arm.log"
 python "$J/stats.py" "$O/panel.jsonl" "$O/$arm.npz" "$O/$arm.json"
done
