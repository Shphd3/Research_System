#!/usr/bin/env bash
# Local only. Fresh stage name per experiment. Smoke always uses six updates.
set -euo pipefail
cd "$(dirname "$0")"
home=/data/250010109/MoE_Router/experiments/1216_causal_experts
tag=$1; epochs=$2; shift 2
[[ "$tag" =~ ^s[[:digit:]]+[[:alpha:]]*$ && ( "$epochs" = 1 || "$epochs" = 2 ) ]]
python -m pytest -q test*.py
first=${FIRST_WORLD:-11}
[[ "$first" =~ ^[1-9][0-9]*$ ]]
SYNTH_DATA=corpus_badge$first bash local.sh "${tag}smoke" --smoke --batch 64 --seeds $((2000+first)) --arms "$@"
python registry.py "${tag}smoke"
for w in $(seq "$first" "$((first+7))");do
    run="${tag}_w$w"
    SYNTH_DATA="corpus_badge$w" bash local.sh "$run" --epochs "$epochs" --batch 64 --seeds $((2000+w)) --arms "$@"
    python registry.py "$run"
    python -u "$home/$run/src/badge_audit.py" "$run" eval
done
