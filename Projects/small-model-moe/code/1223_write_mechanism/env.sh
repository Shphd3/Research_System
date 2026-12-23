source Projects/small-model-moe/code/1222_stage_write/env.sh
export WM=$C/1223_write_mechanism WL=$PWD/research/small-model-moe/main/explore/1223_write_mechanism WO=/data/250010109/MoE_Router/experiments/1223_write_mechanism WD=$PWD/daily_research_reports/1223/write_mechanism
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH="$WM:$PYTHONPATH"
