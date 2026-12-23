C=$PWD/Projects/small-model-moe/code
U=$C/1221_when
O=/data/250010109/MoE_Router/experiments/1221_when
L=research/small-model-moe/main/explore/1221_when
export PYTHONPATH="$C/1221_read8v7:$C/1219_loop:$C/1220_kv:$PWD/.research/runtime/1219_value_test/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
