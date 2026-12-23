set -e
source Projects/small-model-moe/code/1222_loop_evidence/env.sh
python -u "$EV_CODE/scale16.py" base-15259 web hold news
python -u "$EV_CODE/scale16.py" base-30518 hold news
python -u "$EV_CODE/scale_stats.py"
for run in base-15259 base-30518; do
  python -u "$EV_CODE/core16.py" "$run" action_0 reserved_0 actionshift_0 reservedshift_0 action_1 direct_0
done
python -u "$EV_CODE/core_stats.py"
