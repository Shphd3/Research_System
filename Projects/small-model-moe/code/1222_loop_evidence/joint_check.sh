set -e
source Projects/small-model-moe/code/1222_loop_evidence/env.sh
python -u "$EV_CODE/joint16.py" base-15259 action_0 direct_0 action_1 direct_1 challenge web news long
python -u "$EV_CODE/joint16.py" base-30518 action_0 direct_0 action_1 direct_1 challenge hold news long
python -u "$EV_CODE/joint16.py" nomix-30518 challenge
