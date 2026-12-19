#!/usr/bin/env bash
set -euo pipefail
stage=$1 attempt=$2 act=$3
[[ "$stage" =~ ^(smoke|dev|confirm)$ && "$attempt" =~ ^r[0-9]+$ ]]
home=/data/250010109/MoE_Router/experiments/1216_fact_acquisition
work=$home/$stage
export SCO_PROFILE=5090-4-reserved SCO_IMAGE=shphd-lite-0911 ACP_COMPAT_PORT=18087
export REMOTE_DIR="$work" RUN_ROOT="$work/acp_receipts"
export JOB_NAME="film16-$stage-$attempt"
ver=$work/release/$attempt
src=Projects/small-model-moe/code
mine=$src/1216_fact_acquisition
proto=research/small-model-moe/main/experiments/12_attention_update_allocation/E10_fact_acquisition/protocol.md
limit=180m
if [[ "$stage" = smoke ]];then limit=20m;fi
export REMOTE_CMD="timeout $limit bash $ver/job.sh $stage $attempt"
helper=/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py
if [[ "$act" == dry ]];then
 mkdir -p "$work/release" "$RUN_ROOT"
 mkdir "$ver"
 cp "$mine"/*.py "$mine"/*.sh "$proto" "$ver/"
 cp "$src/1215_attention_update_allocation"/{qwen,split,telemetry}.py "$src/1204_attention_cluster_hypothesis"/{attention_inputs,panel}.py "$ver/"
 grep -v "^analysis_qwen_pair_l15_preqkv_sae_cluster_hypotheses_20261204$" "$home/prepare/v01/inputs.txt" >"$ver/inputs.txt"
 echo dataset_e10_artist_streams_v01_20261216 >>"$ver/inputs.txt"
 if [[ "$stage" != smoke ]];then
   cp "$home/registry/$stage-gate.json" "$ver/gate.json"
   python -c "import json; d=json.load(open('$ver/gate.json'));assert d['ready'];print(d['asset'])" >>"$ver/inputs.txt"
 fi
 git rev-parse HEAD > "$ver/git-base.txt"
 (cd "$ver"; sha256sum -- *.py *.sh *.md *.txt $(find . -maxdepth 1 -name '*.json' -print) > code.sha256)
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
if grep -q "film16-$stage-" "$ver/active.json";then exit 1;fi
DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 bash templates/execution/acp_submit_template.sh
