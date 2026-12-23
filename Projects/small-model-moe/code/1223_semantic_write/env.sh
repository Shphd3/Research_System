# Run from Research_System.
source Projects/small-model-moe/code/1223_write_mechanism/env.sh
export SX=$PWD/Projects/small-model-moe/code/1223_semantic_write
export SJ=/data/250010109/MoE_Router/experiments/1223_semantic_write
export SG=$PWD/research/small-model-moe/main/explore/1223_semantic_write
export SR=$PWD/daily_research_reports/1223/meeting_report/semantic_write
export SZ=$PWD/.research/runtime/1223_semantic_write
export PYTHONPATH="$SX:$PYTHONPATH" TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
