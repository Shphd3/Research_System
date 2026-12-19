# Source from this code directory or via a full path.
OROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$OROOT/../1215_rank_function/env.sh"
export OURO_DATA=/data/250010109/MoE_Router/experiments/1216_ouro_rank
export PYTHONPATH="$OURO_DATA/hub:$OURO_DATA/deps:$OURO_DATA/input:$PYTHONPATH"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
