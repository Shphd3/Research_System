#!/usr/bin/env bash
# Run from Research_System. Use dry first. Each release gets a unique stage.
set -euo pipefail
stage=$1 action=$2
[[ "$stage" =~ ^[a-z][a-z0-9_]{0,14}$ ]]
home=/data/250010109/MoE_Router/experiments/1217_unet_moe
work="$home/remote/$stage"
ver="$work/release"
export SCO_PROFILE=${SCO_PROFILE:-5090-4-reserved} SCO_IMAGE=shphd-lite-0911 ACP_COMPAT_PORT=18087
export REMOTE_DIR="$work" RUN_ROOT="$work/acp_receipts"
export JOB_NAME="um17-${stage//_/-}"
minutes=240
if grep -q '"offline": "a0_scale"' "Projects/small-model-moe/code/1217_unet_moe/recipes/$stage.json";then minutes=720;fi
export REMOTE_CMD="timeout ${minutes}m bash $ver/job.sh $stage"
mine=Projects/small-model-moe/code/1217_unet_moe
log=research/small-model-moe/main/explore/1217_unet_moe/log.md
helper=/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py
if [[ "$action" = dry ]];then
  mkdir -p "$home/remote"
  mkdir "$work" "$ver" "$RUN_ROOT"
  cp "$mine"/*.py "$mine"/*.sh "$mine/recipes/$stage.json" "$log" "$ver/"
  cp Projects/small-model-moe/code/1215_attention_update_allocation/telemetry.py "$ver/"
  cp Projects/small-model-moe/code/1216_causal_experts/{util,events}.py "$ver/"
  if grep -Eq '"offline": "(route_sae|boundary)"' "$ver/$stage.json";then
    cp Projects/small-model-moe/code/1216_causal_experts/{sae_fit,topk_sae}.py "$ver/"
  fi
  if grep -q '"offline": "a0_scale"' "$ver/$stage.json";then
    ref=/data/250010109/MoE_Router/experiments/20261031_dense_order_aligned_moe_baseline
    mkdir -p "$ver/native/moe_baseline" "$ver/native/vendor/dense_sae"
    cp "$ref"/moe_baseline/*.py "$ver/native/moe_baseline/"
    cp "$ref"/vendor/dense_sae/*.py "$ver/native/vendor/dense_sae/"
    (cd "$ver"; sha256sum native/moe_baseline/*.py native/vendor/dense_sae/*.py > native.txt)
  fi
  git rev-parse HEAD > "$ver/git-base.txt"
  echo "$SCO_PROFILE" > "$ver/profile.txt"
  python3 - "$ver" "$stage" "$home" <<'PY'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1]); f=json.loads((p/(sys.argv[2]+'.json')).read_text())
h=pathlib.Path(sys.argv[3])
import hashlib
sources=['inputs/'+f['data']] if f.get('shared_data') else ['inputs/'+f.get('data','lookup')+str(w) for w in f['worlds']]
if 'fork' in f:sources+=[f['fork']+str(w) for w in f['worlds']]
parents=sorted(set(m['parent'] for m in f['models'] if 'parent' in m))
sources+=[p+str(w) for p in parents for w in f['worlds']]
assert len(set(sources))==len(sources) and all(x.replace('/','').replace('_','').isalnum() for x in sources)
ids=['um1217_'+x.replace('/','_') for x in sources]+f.get('extra_assets',[])
(p/'inputs.txt').write_text(''.join(a+'\n' for a in ids))
profile=(p/'profile.txt').read_text().strip()
n={'5090-2-spot':2,'5090-4-reserved':4,'h100-4-reserved':4}[profile]
if f.get('offline')=='a0_scale':
    assert n==4 and f['models']==[{'label':f['variant']}] and f['data']=='a0'
    assert f['native_code']==hashlib.sha256((p/'native.txt').read_bytes()).hexdigest()
else:assert len(f['models'])>=n
assert len(set(x['label'] for x in f['models']))==len(f['models'])
assert all(x['label'].replace('_','').isalnum() for x in f['models'])
checks=[]
for group in sources:
    d=h/group
    m=d/'manifest.json'
    checks.append(hashlib.sha256(m.read_bytes()).hexdigest()+'  '+str(m))
    for k,v in json.load(open(m))['files'].items():checks.append(v+'  '+str(d/k))
if f.get('offline')=='a0_scale':
    initial=json.load(open(h/'inputs/a0/initial.json'))
    checks.append(initial['sha256']+'  '+initial['path'])
    checks.append(f['train']['data_manifest_sha256']+'  '+f['train']['data_manifest_path'])
if f.get('offline') in ('route_sae','boundary'):
    for row in f['models']:
        assert row['root']=='remote/n10e/results/train/'+row['label']
        for key,digest in row['hashes'].items():
            assert key in ('final.pt','config.json','metrics.json','tail_2048.npz')
            checks.append(digest+'  '+str(h/row['root']/key))
(p/'data.sha256').write_text('\n'.join(checks)+'\n')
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

