"""Index completed E03 material. No claims about the downstream stage."""
from pathlib import Path
import json,sys,hashlib,os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone

repo=Path(__file__).resolve().parents[4]
run=Path(sys.argv[1]).resolve()
root=run.parent
reg=root/'registered'/run.name
audit=json.loads((root/('checked-'+run.name+'.json')).read_text())
protocol='research/small-model-moe/main/experiments/12_attention_update_allocation/E03_acquisition/protocol.md'
platform=json.loads((reg/'current.json').read_text())
assert platform['state']=='SUCCEEDED' and platform['display_name']=='acq3-1215-'+run.name
job=platform['name']
assert (run/'DONE').exists() and (run/'worlds.csv').is_file()
catalog=repo/'assets/catalog.json'
def hash_record(p):
    b=p.read_bytes()
    assert len(b)
    return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def member(f):
    row=hash_record(f)
    if f.suffix=='.pt':
        p=f.parent/('warm.json' if f.name=='warm.pt' else 'result.json')
        row['meta']=str(p)
        row['meta_sha256']=hash_record(p)['sha256']
    return row

rows=[]
def add(key,title,paths,scope,parents,category):
    assert paths
    with ThreadPoolExecutor(8) as pool:
        members=list(pool.map(member,sorted(set(paths))))
    source=[str(reg/'code.sha256'),str(root/'registered/approval.sha256'),str(root/'inputs/inputs.sha256')]
    meta=root/'registry'/f'{key}.json'
    meta.parent.mkdir(exist_ok=True)
    obj=dict(id=key,scope=scope,parents=parents,jobs=[job],protocol=protocol,
        protocol_sha256=hash_record(repo/protocol)['sha256'],source=source,member_count=len(members),members=members)
    if meta.exists(): assert json.loads(meta.read_text())==obj
    else:
        with meta.open('x') as f: json.dump(obj,f,indent=1,ensure_ascii=False)
    samples=[str(meta),*(members[i]['path'] for i in sorted({0,len(members)//2,len(members)-1}))]
    state=category=='checkpoint'
    row=dict(id=key,category=category,title_cn=title,kind='synthetic_attention_model' if state else 'attention_acquisition_traces',
        payload_status='MODEL_STATE_PRESENT' if state else 'ARRAY_FILES_PRESENT',
        projects=['small-model-moe'],required_projects=[],storage_owner='MoE_Router',
        identity=dict(inputs=parents,protocol=protocol,source=source,members=len(members),jobs=[job],
                      manifest=str(meta),sha256=hash_record(meta)['sha256'],interface=scope),
        locations=[dict(expected='directory',path=str(root),probes=[dict(expected='file',path=t)for t in samples])])
    rows.append(row)
    print(key,len(members),sum(x['bytes'] for x in members),flush=True)

key='analysis_e03_acq_20261215_'+run.name
ids=[]
payload=[run/'worlds.csv',run/'selection.json',root/('checked-'+run.name+'.json')]
if 'confirm' in audit['stages']: payload.append(run/'decision.json')
for stage,label in [('smoke','工程校验'),('dev','开发选步长'),('confirm','独立确认')]:
    if stage not in audit['stages']: continue
    ck='ckpt_e03_acq_'+stage+'_20261215_'+run.name
    members=list((run/stage).rglob('*.pt'))
    spec=audit['stages'][stage]
    assert len(members)==2*spec['trajectories']+(spec['worlds'] if stage!='dev' else 0)
    add(ck,'E03 单头例外习得 · '+label,members,
        stage+'. One-head width 96 per layer. Restore model/SGD (no momentum) and offset under matching manifest. Warm parents only in development. Engineering runs excluded from assessment.',
        ['ckpt_e02_onehead_dev_20261215_r1'] if stage=='dev' else [],'checkpoint')
    ids.append(ck)
    for pattern in ['*/manifest.json','*/streams.npz','*/scores.csv','*/start.json','*/*/*/*/rounds.csv']:
        payload.extend((run/stage).glob(pattern))
add(key,'E03 训练流、逐题轨迹与开发选择',payload,
    'E03 manifest, full stream, paired trajectories, waiting times, selection and eligible stage boundaries. Seed 0 in worlds.csv denotes the overall mean.',ids,'analysis')
raw=catalog.read_text()
orig=json.loads(raw)['assets']
for row in rows:
    same=[a for a in orig if a['id']==row['id']]
    assert not same or same==[row]
new=[r for r in rows if r not in orig]
if new:
    marker='"assets": [\n'
    text=raw.replace(marker,marker+''.join('    '+json.dumps(r,ensure_ascii=False,separators=(',',':'))+',\n' for r in new),1)
    assert json.loads(text)['assets']==new+orig and catalog.read_text()==raw
    catalog.write_text(text)
