set -e
source Projects/small-model-moe/code/1222_loop_evidence/env.sh
for run in base-15259 base-30518;do
 python -u "$EV_CODE/live16.py" "$run" pilot fresh maxctx news
done
python -u "$EV_CODE/live_stats.py"
