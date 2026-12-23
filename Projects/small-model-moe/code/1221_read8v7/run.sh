set -euo pipefail
C=$PWD/Projects/small-model-moe/code
export PYTHONPATH="$C/1219_loop:$C/1220_kv:$PWD/.research/runtime/1219_value_test/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u "$C/1221_read8v7/probe.py" "$@"
