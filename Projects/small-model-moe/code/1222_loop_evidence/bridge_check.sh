set -e
source Projects/small-model-moe/code/1222_loop_evidence/env.sh
for v in base-15259/hold base-15259/news base-30518/hold base-30518/news nomix-30518/hold; do
   case="$(dirname "$v")"
   split="$(basename "$v")"
   python -u "$EV_CODE/bridge.py" "$case" "$split" >"$EV_OUT/${case}_bridge_${split}.log" 2>&1
   python "$EV_CODE/bridge_stats.py" "$case" "$split"
done
