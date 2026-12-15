set -eu
d="$(dirname "$0")"
source "$d/env.sh"
out=/data/250010109/MoE_Router/experiments/1130_long_range_reasoning/round3_nonlexical_mlp_trace
m="$1"
while [ ! -s "$out/proof_${m}_trace.jsonl" ] || [ "$(wc -l < "$out/proof_${m}_trace.jsonl")" -lt 60 ]; do sleep 5; done
python "$d/gate.py" "$m" > "$out/gate_${m}.log" 2>&1
for dataset in proof natural history; do
  python "$d/run.py" "$m" "$dataset" --follow --batch 6 > "$out/${dataset}_${m}_follow.log" 2>&1
done
