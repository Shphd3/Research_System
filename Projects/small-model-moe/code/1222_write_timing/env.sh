# Run from the project root, using read-only H16 inputs.
source Projects/small-model-moe/code/1222_loop_evidence/env.sh
export TW_CODE=$C/1222_write_timing TW_LOG="$PWD/research/small-model-moe/main/explore/1222_write_timing"
export TW_OUT=/data/250010109/MoE_Router/experiments/1222_write_timing
export TW_FIG="$PWD/daily_research_reports/1222/write_timing"
export PYTHONPATH="$TW_CODE:$PYTHONPATH"
