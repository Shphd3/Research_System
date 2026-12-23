# Run from the Research_System root.
source Projects/small-model-moe/code/1221_loopstudy/env.sh
export EV_CODE=$C/1222_loop_evidence EV_LOG=$PWD/research/small-model-moe/main/explore/1222_loop_evidence
export EV_OUT=/data/250010109/MoE_Router/experiments/1222_loop_evidence EV_REPORT=$PWD/daily_research_reports/1222/loop_evidence
export PYTHONPATH="$EV_CODE:$C/1221_loopstudy:$PYTHONPATH"
export MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
