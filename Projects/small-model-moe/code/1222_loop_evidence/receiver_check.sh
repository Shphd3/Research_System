set -e
source Projects/small-model-moe/code/1222_loop_evidence/env.sh
for run in base-15259 base-30518; do
  python -u "$EV_CODE/receiver.py" "$run" action_0 reserved_0 action_1 direct_0 actionshift_0 reservedshift_0
done
python -u "$EV_CODE/receiver_stats.py"
