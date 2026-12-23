set -e
source Projects/small-model-moe/code/1222_loop_evidence/env.sh
for v in base-15259/web base-15259/hold base-15259/news base-30518/hold base-30518/news nomix-30518/hold; do
   case="$(dirname "$v")"
   split="$(basename "$v")"
   python -u "$EV_CODE/parts.py" "$case" "$split" >"$EV_OUT/${case}_parts_${split}.log" 2>&1
   python "$EV_CODE/parts_stats.py" natural "$case" "$split"
done
