set -e
source Projects/small-model-moe/code/1222_loop_evidence/env.sh
python -u "$EV_CODE/structure16.py" base-15259 challenge web news
python -u "$EV_CODE/structure16.py" base-30518 challenge hold news
python -u "$EV_CODE/structure16.py" nomix-30518 challenge
