set -e
source Projects/small-model-moe/code/1222_loop_evidence/env.sh
python -u "$EV_CODE/distance.py" base-15259 web hold news action_0 reserved_0 action_1 direct_0
python -u "$EV_CODE/distance.py" base-30518 hold news action_0 reserved_0 action_1 direct_0
python -u "$EV_CODE/distance_stats.py"
