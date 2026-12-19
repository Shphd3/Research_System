#!/usr/bin/env bash
# From Research_System. Only registered experiments, each in its own directory.
set -euo pipefail
exp=$1 stage=$2 attempt=$3 act=$4
[[ "$exp" =~ ^(e11|e05|e12|e13|e14|e15|e06|e07|e08|e09)$ && "$stage" =~ ^(dev|confirm|swap|audit|pilot|long)$ && "$attempt" =~ ^r[0-9]+$ ]]
home=/data/250010109/MoE_Router/experiments/1216_condition_loop
work=$home/$exp/$stage
export SCO_PROFILE=5090-4-reserved SCO_IMAGE=shphd-lite-0911 ACP_COMPAT_PORT=18087
export REMOTE_DIR="$work" RUN_ROOT="$work/acp_receipts"
export JOB_NAME="cl16-$exp-$stage-$attempt"
ver=$work/release/$attempt
src=Projects/small-model-moe/code
mine=$src/1216_condition_loop
e=research/small-model-moe/main/experiments
case $exp in
 e11) proto=$e/08_common_tail_attention_overlap/E11_condition_loop/protocol.md;;
 e05) proto=$e/12_attention_update_allocation/E05_condition_updates/protocol.md;;
 *) proto=$(cat "$home/registry/$exp-protocol-path");;
esac
limit=180m
export REMOTE_CMD="timeout $limit bash $ver/job.sh $exp $stage $attempt"
helper=/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py
if [[ "$act" == dry ]];then
 mkdir -p "$work/release" "$RUN_ROOT"
 mkdir "$ver"
 cp "$mine"/*.py "$mine"/*.sh "$proto" "$ver/"
 if [[ "$stage" == audit && "$exp" == e09 ]];then cp "$(dirname "$proto")"/{step_replay,retention_check}.md "$ver/";fi
 if [[ "$stage" == swap && "$exp" == e11 ]];then cp "$(dirname "$proto")"/{paired_paths,round_transfer}.md "$ver/";fi
 if [[ "$stage" == swap && "$exp" == e13 ]];then cp "$e/08_common_tail_attention_overlap/E11_condition_loop/round_transfer.md" "$(dirname "$proto")/crossed_read.md" "$ver/";fi
 cp "$src/1215_common_guided_selection"/{data,readout}.py "$src/1205_looped_layer_exp1/experiment1.py" "$ver/"
 cp "$src/1215_attention_update_allocation"/{world,tiny,telemetry,synthetic,split}.py "$ver/"
 cp -r "$src/1215_tail_acquisition/acquisition" "$ver/"
 if [[ "$stage" == confirm || "$stage" == swap || "$stage" == audit || "$stage" == long ]];then
   cp "$home/registry/$exp-$stage-gate.json" "$ver/gate.json"
   python -c "import json; assert json.load(open('$ver/gate.json'))['ready']"
 fi
 cp "$home/registry/$exp-$stage-inputs.txt" "$ver/inputs.txt"
 git rev-parse HEAD > "$ver/git-base.txt"
 (cd "$ver"; sha256sum -- acquisition/*.py acquisition/*.json *.py *.sh *.md *.txt $(find . -maxdepth 1 -name '*.json' -print) > code.sha256)
 DRY_RUN=1 bash templates/execution/acp_submit_template.sh | tee "$ver/plan.txt"
 exit 0
fi
[[ "$act" == submit && -s "$ver/plan.txt" && ! -d "$work/$attempt" ]]
(cd "$ver"; sha256sum --check --status code.sha256)
cmp "$proto" "$ver/protocol.md"
if compgen -G "$RUN_ROOT/submit-$JOB_NAME-*.json" >/dev/null;then exit 1;fi
python "$helper" --workspace share jobs list --user-name 250010109 --page-size 100 -o json |
  python3 -c 'import json,sys;print(json.dumps([dict((k,j.get(k)) for k in ("name","state","display_name")) for j in json.load(sys.stdin) if j["state"] not in ("SUCCEEDED","FAILED","STOPPED","CANCELED","SUSPENDED","COMPLETED")]))' >"$ver/active.json"
cat "$ver/active.json"
if grep -q "cl16-$exp-$stage-" "$ver/active.json";then exit 1;fi
DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 bash templates/execution/acp_submit_template.sh
