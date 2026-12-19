#!/usr/bin/env bash
# Run from Research_System. Use dry first. Each release gets a unique stage.
set -euo pipefail
stage=$1 action=$2
[[ "$stage" =~ ^[a-z][a-z0-9_]{0,14}$ ]]
home=/data/250010109/MoE_Router/experiments/1216_causal_experts
work="$home/remote/$stage"
ver="$work/release"
export SCO_PROFILE=${SCO_PROFILE:-5090-4-reserved} SCO_IMAGE=shphd-lite-0911 ACP_COMPAT_PORT=18087
export REMOTE_DIR="$work" RUN_ROOT="$work/acp_receipts"
export JOB_NAME="ce16-${stage//_/-}"
minutes=150
if [[ "$stage" =~ ^(r14|r16|r17|r18|r19|f13|f14|f15|f16|f17|f18|f19|f20|f21|f22|f23|f24) ]];then minutes=360;fi
if [[ "$stage" =~ ^(scale|large) ]];then minutes=360;fi
export REMOTE_CMD="timeout ${minutes}m bash $ver/job.sh $stage"
mine=Projects/small-model-moe/code/1216_causal_experts
log=research/small-model-moe/main/explore/1216_causal_experts/log.md
helper=/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py
if [[ "$action" = dry ]];then
  mkdir -p "$home/remote"
  mkdir "$work" "$ver" "$RUN_ROOT"
  cp "$mine"/*.py "$mine"/*.sh "$mine/recipes/$stage.json" "$log" "$ver/"
  cp Projects/small-model-moe/code/1215_attention_update_allocation/telemetry.py "$ver/"
  git rev-parse HEAD > "$ver/git-base.txt"
  echo "$SCO_PROFILE" > "$ver/profile.txt"
  python3 - "$ver" "$stage" "$home" <<'PY'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1]); f=json.loads((p/(sys.argv[2]+'.json')).read_text())
h=pathlib.Path(sys.argv[3])
ids=f.get('assets',['ce1216_text'])
(p/'inputs.txt').write_text(''.join(a+'\n' for a in ids))
data=f.get('data','text')
sources=[data]+f.get('also_check',[])
expected=set('ce1216_'+x for x in sources)
extra=''
if f.get('finish_r15'):
    import hashlib
    expected.add('ce1216_remote_r15_results_train')
    manifest=h/'remote/r15/results/train/manifest.json'
    extra=hashlib.sha256(manifest.read_bytes()).hexdigest()+'  '+str(manifest)+'\n'
assert expected==set(ids)
profile=(p/'profile.txt').read_text().strip()
assert len(f['queues'])=={'5090-2-spot':2,'5090-4-reserved':4,'h100-4-reserved':4}[profile]
(p/'data.sha256').write_text(''.join(v+'  '+str(h/group/k)+'\n' for group in sources
     for k,v in json.load(open(h/group/'manifest.json'))['files'].items())+extra)
PY
  python3 tools/check_assets.py --strict $(sed 's/^/--asset /' "$ver/inputs.txt") --output "$ver/local_checked.json"
  sha256sum --check --status "$ver/data.sha256"
  (cd "$ver"; sha256sum -- *.py *.sh *.txt *.md *.json data.sha256 > code.sha256)
  DRY_RUN=1 bash templates/execution/acp_submit_template.sh | tee "$ver/plan.txt"
  exit 0
fi
[[ "$action" = submit && -s "$ver/plan.txt" && ! -d "$work/results" ]]
[[ "$SCO_PROFILE" = "$(cat "$ver/profile.txt")" ]]
(cd "$ver"; sha256sum --check --status code.sha256)
cmp "$log" "$ver/log.md"
if compgen -G "$RUN_ROOT/submit-$JOB_NAME-*.json" >/dev/null;then exit 1;fi
python "$helper" --workspace share jobs list --user-name 250010109 --page-size 100 -o json |
  python3 "$ver/quota.py" "$helper" "$SCO_PROFILE" | tee "$ver/active.json"
DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1 bash templates/execution/acp_submit_template.sh
