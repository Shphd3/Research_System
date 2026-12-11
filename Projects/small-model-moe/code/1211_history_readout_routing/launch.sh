#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
run=$(cd "$here/.." && pwd)
arm=${1:?arm}
seed=${2:-0}
shift "$(( $# >= 2 ? 2 : 1 ))"
runtime=/data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
export ROUTING_UPSTREAM_LOOP="$here/upstream"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/history-readout-k1-inductor}"
cd "$here"
sha256sum -c release_sha256.txt
nvidia-smi -L
python -u train.py "$run" "$run/data" "$arm" --seed "$seed" "$@"
