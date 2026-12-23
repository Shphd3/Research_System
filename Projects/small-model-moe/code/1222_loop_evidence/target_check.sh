set -e
source Projects/small-model-moe/code/1222_loop_evidence/env.sh
python -u "$EV_CODE/target.py" base-15259 web hold news
python -u "$EV_CODE/target.py" base-30518 hold news
python -u "$EV_CODE/target_stats.py"
