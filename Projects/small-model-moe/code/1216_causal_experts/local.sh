#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CE_HOME=/data/250010109/MoE_Router/experiments/1216_causal_experts
export PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
repo=/data/250010109/Research_System
data=${SYNTH_DATA:-story}
tag=$1
shift
[[ $tag =~ ^[a-zA-Z0-9_]+$ ]]
dest="$CE_HOME/$tag"
mkdir "$dest" "$dest/src"
cp *.py *.sh "$repo"/Projects/small-model-moe/code/1215_attention_update_allocation/telemetry.py "$repo"/research/small-model-moe/main/explore/1216_causal_experts/log.md "$dest/src/"
printf '%q ' python train.py "$data" "$dest" "$@" >"$dest/src/argv.txt"
(cd "$repo"; python tools/check_assets.py --strict --asset "ce1216_$data" --output "$dest/checked.json")
cd "$dest/src"
sha256sum -- *.py *.sh *.md *.txt > code.sha256
sha256sum -c --status code.sha256
export RELEASE="$tag"
python -u train.py "$data" "$dest" "$@" 2>&1 | tee "$dest/console.log"
date -u > "$dest/DONE"
