#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
home=/data/250010109/MoE_Router/experiments/1216_causal_experts
export PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
series=$1 start=$2 end=$3 split=$4
shift 4
[[ $split = dev || $split = eval ]]
for world in $(seq "$start" "$end");do
  tag=${series}_w${world}
  export SYNTH_DATA="${SYNTH_PREFIX:-corpus_depot}$world"
  bash local.sh "$tag" --arms "$@" --seeds $((1800+world)) >"$home/$tag.log" 2>&1
  python registry.py "$tag"
  # This script is snapshot alongside the training code. Evaluation uses exactly that snapshot.
  audit=intervene
  if [[ "${USE_HYBRID_AUDIT:-0}" = 1 ]]; then audit=hybrid_audit; fi
  python "$home/$tag/src/$audit.py" "$tag" "$split"
done
