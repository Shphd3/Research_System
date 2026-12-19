#!/usr/bin/env bash
set -euo pipefail
run_local_trial() {
cd "$(dirname "$0")"
home=/data/250010109/MoE_Router/experiments/1217_unet_moe
repo=/data/250010109/Research_System
tag=$1
stem=${2:-$tag}
mode=${3:-all}
[[ $tag =~ ^[a-z0-9_]+$ && $stem =~ ^[a-z0-9_]+$ ]]
folder=$home/$tag
src=$folder/src
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir "$folder" "$src"
cp *.py *.sh ../1216_causal_experts/{util,events}.py ../1215_attention_update_allocation/telemetry.py "$repo/research/small-model-moe/main/explore/1217_unet_moe/log.md" "$src/"
cp "recipes/$stem.json" "$src/recipe.json"
(cd "$src";sha256sum -- *.py *.sh *.md *.json >code.sha256;sha256sum --status -c code.sha256)
(cd "$repo"
for i in $(python -c "import json;t=json.load(open('$src/recipe.json'));print(' '.join((['um1217_inputs_'+t['data']] if t.get('shared_data') else ['um1217_inputs_'+t.get('data','lookup')+str(x) for x in t['worlds']])+['um1217_'+t['fork'].replace('/','_')+str(x) for x in t['worlds'] if 'fork' in t]+['um1217_'+p.replace('/','_')+str(x) for p in sorted(set(m['parent'] for m in t['models'] if 'parent' in m)) for x in t['worlds']]+t.get('extra_assets',[])))");do
python tools/check_assets.py --strict --asset "$i" --output "$folder/$i.json"
done)
cd "$src"
if [[ "$mode" = all && "$(python -c "import json;print(json.load(open('recipe.json')).get('nodecheck',False))")" = True ]];then
  python local_validation.py "$folder"
else
  python matrix.py recipe.json "$folder/smoke" --smoke
fi
if [[ $mode = all ]];then
python matrix.py recipe.json "$folder/train"
fi
date -u > "$folder/DONE"
python registry.py "$tag"
}
run_local_trial "$@"
