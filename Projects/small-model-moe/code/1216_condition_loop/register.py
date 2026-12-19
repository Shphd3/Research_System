"""Finalize only completed ACP signals. Snapshots/measurements have separate manifests.
Usage: python register.py e11 dev r02 [expected numerical counts of ckpts for each group]
"""
from common import *
from datetime import datetime
import subprocess
def immutable(p,obj):
    if p.exists():assert jload(p)==obj,p
    else:write(p,obj)
def member(p):
    size=p.stat().st_size
    assert size,p
    return dict(path=str(p),bytes=size,sha256=sha(p))
def put(key,cat,label,interface,paths,root,common):
    paths=sorted(set(paths))
    assert paths
    manifest=ROOT/'registry'/(key+'.json')
    with ThreadPoolExecutor(8) as pool:
        members=list(pool.map(member,paths))
    obj=dict(id=key,interface=interface,members=members,**common)
    immutable(manifest,obj)
    checkpoints=cat=='checkpoint'
    probes=[dict(path=str(p),expected='file') for p in [manifest,paths[0],paths[-1],paths[len(paths)//2]]]
    submit_entry(dict(id=key,category=cat,title_cn=label,kind='synthetic_attention_model' if checkpoints else 'attention_measurement',
        payload_status='MODEL_STATE_PRESENT' if checkpoints else 'ARRAY_FILES_PRESENT',
        projects=['small-model-moe'],required_projects=[],storage_owner='MoE_Router',
        identity=dict(manifest=str(manifest),sha256=sha(manifest),members=len(paths),interface=interface,**common),
        locations=[dict(expected='directory',path=str(root),probes=probes)]))
    print(key,len(paths),sum(m['bytes'] for m in members),flush=True)
def receipts(exp,stage,at,expected):
    w=ROOT/exp/stage
    ver=w/'release'/at
    root=w/at
    sub,=list((w/'acp_receipts').glob(f'submit-cl16-{exp}-{stage}-{at}-*.json'))
    reg=jload(sub)
    role=reg['resolved_tuple']
    status=jload(ver/'status.json')
    job=status['name']
    name=reg['job_name']
    assert name==status['display_name'] and job in reg['raw_output'] and status['state']=='SUCCEEDED'
    assert role['RESOURCE_PROFILE']=='5090-4-reserved' and role['QUOTA_TYPE']=='reserved'
    assert (root/'DONE').is_file()
    assert len((root/'devices.csv').read_text().splitlines())==5
    assert (root/'devices.csv').read_text().count('5090')>=4
    subprocess.run(['sha256sum','--check','--status','code.sha256'],cwd=ver,check=True)
    subdata=[t.strip() for t in (ver/'inputs.txt').read_text().splitlines() if t.strip()]
    catalog={r['id']:r for r in jload(REPO/'assets/catalog.json')['assets']}
    assert all(k in catalog for k in subdata)
    freeze=ROOT/'registry'/f'{exp}-freeze.sha256'
    targets=[line.split('  ',1) for line in freeze.read_text().splitlines() if line.endswith('/protocol.md')]
    (expected_sha,proto),=targets
    assert sha(REPO/proto)==sha(ver/'protocol.md')==expected_sha
    base=dict(inputs=subdata,jobs=[job],source=str(ver/'code.sha256'),code_sha256=sha(ver/'code.sha256'),protocol=proto,protocol_sha256=sha(REPO/proto))
    files=sorted(p for p in root.rglob('*') if p.is_file())
    checks=[p for p in files if p.suffix=='.pt']
    smoke=[p for p in checks if 'smoke' in p.parts]
    normal=[p for p in checks if p not in smoke]
    assert list(map(len,(smoke,normal)))==expected,[len(smoke),len(normal)]
    outputs=[]
    for tag,paths in [('smoke',smoke),(stage,normal)]:
        if not paths:continue
        key=f'ckpt_cl_{exp}_{stage}_{tag}_20261216_{at}' if tag=='smoke' else f'ckpt_cl_{exp}_{stage}_20261216_{at}'
        desc=('E11/E12 width 96 R4 (arm D has four independent layers), vocab 71, answer cursor, model, AdamW, RNG and seed. See run.json.' if exp.startswith('e1') else
              'One-head 2x96. Warm starting weights only. P2 batched models by cell. P3 models by arm with gates, D, rates and bases. SGD without momentum. Restore from matching stream, step, token cursor and state.')
        if exp=='e06':desc='One-head 2x96. Warm start and vectorized P3 model, bias, D, prior and posterior, default, flag, basis, SGD without momentum, ordered 42-example epochs. Restore from matching e06 input, step, token cursor and state.'
        if exp=='e08':desc='One common warm start, Native and Rotated data versions, single head two layers width 96. SGD, 12 projections, Wc, Wf, D, slots, routing and exclusion-free assignment; see e08*.py for exact inputs.'
        if exp=='e09':desc='E09 paired writes. One common warm state, two rule versions, 28 independent models for each, single-head 2x96, SGD, word at index 12, prefix-only gates. See e09*.py for the stopped per-token writes and state.' 
        if exp=='e07':desc='Two-layer single-head 96-wide conventional model. Common warm start. Three ordered P2 histories per world, each with 42 copies by target. SGD no momentum. LR, step, data cursor, token count, seed and complete RNG state. Probes are discarded copies.'
        if exp=='e09' and stage=='audit':desc+=' Paired states before and after the recorded largest single-step increase. Replay only; original step, tokens and data cursor (order dictionary with absolute completed_steps).'
        if tag=='smoke':desc+=' Engineering only. Do not pool into scientific comparisons.'
        put(key,'checkpoint',f'{exp.upper()} {stage} 单头注意力检查点 · {tag}',desc,paths,root,base)
        outputs.append(key)
    report=f'analysis_cl_{exp}_{stage}_20261216_{at}'
    data=[p for p in files if p.suffix in ('.json','.csv','.npz') and p.name not in ('partial.npz','certificate.json')]
    put(report,'analysis',exp.upper()+' '+stage+' 逐题读数、更新轨迹和检查结果','Per-world raw measurements, unaggregated evaluation, counters, source snapshot references. Smoke subdirectory is engineering only.',data,root,dict(base,inputs=subdata+outputs))
    outputs.append(report)
    logs=sorted(root.glob(stage+'-*.log'))
    assert len(logs)==4
    env=[p.read_text().splitlines()[0] for p in logs]
    assert all('5090' in v and '2.8.0+cu128' in v for v in env)
    actual=dict(logs=list(map(str,logs)),gpu=(root/'devices.csv').read_text().splitlines(),actual_env=env[0],start=(root/'start').read_text().strip(),done=(root/'DONE').read_text().strip())
    tb=list(root.rglob('events.out.tfevents.*'))
    if normal:
        assert tb
        from telemetry import check_events
        if exp.startswith('e1'):
            done=jload(sorted((root/stage).glob('*/*/done.json'))[0])
            sample=sorted((root/stage).glob('*/*/done.json'))[0].parent
            check_events(sample,done['end'],done['tokens'])
            counters=dict(step_valid=64,global_batch=64,token_budget=done['tokens'],checkpoints=[p.stem for p in sorted(sample.glob('*.pt'))],microbatch=64)
        elif exp=='e09' and stage=='audit':
            more=REPO/Path(proto).parent/'step_replay.md'
            assert sha(more)==sha(ver/'step_replay.md')
            replay=[]
            for done in sorted((root/stage).glob('*/done.json')):
                a=jload(done)
                assert not any(row['changed'] for row in a['checks'])
                sample=done.parent/a['arm'];check_events(sample,a['steps'],a['targets'])
                replay.append({k:a[k] for k in ['world','arm','begin','end','step','steps','targets']})
            assert len(replay)==4 and len(tb)==112
            counters=dict(step_valid=[14,182,182,182],global_batch=[1,13,13,13],microbatch=[1,13,13,13],
                replay=replay,protocol=str(more),sha256=sha(more),checkpoints=['before','after'],timing='TensorBoard counters relative to start. Checkpoint counters absolute.')
        elif exp in ('e08','e09'):
            sample=sorted((root/stage).glob('*/Native/D22'))[0]
            check_events(sample,10752,1505280)
            counters=dict(step_valid=[14,182,182,182],global_batch=[1,13,13,13],microbatch=[1,13,13,13],warm=[256,896,229376],P3=[10752,1505280],versions=['Native','Rotated'],checkpoints=[32,64])
        elif exp=='e07':
            sample=sorted((root/stage).glob('*/Spread/*/tensorboard/events.out.tfevents.*'))[0].parent.parent
            check_events(sample,1024,143360)
            counters=dict(step_valid=[14,182,182,182],global_batch=[1,13,13,13],microbatch=[1,13,13,13],warm=[256,896,229376],P2=[1024,143360],diagnostics=10080,checkpoints=[64,128,256])
        else:
            sample=sorted((root/stage).glob('*/P3/D10' if exp=='e06' else '*/P3/Dense_0.10'))[0]
            check_events(sample,10752,1505280)
            counters=dict(step_valid=[14,182,182,182],global_batch=[1,13,13,13],microbatch=[1,13,13,13],warm=[256,896,229376],P2=[256,35840],P3=[10752,1505280],checkpoints=[32,64])
            if exp=='e06':counters.pop('P2')
        counters.update(dp=1,accumulation=1,axis='valid prediction targets',loss='tokens/train_lm_loss, valid target mean, no auxiliary loss',schedule='see training protocol and token-aligned TensorBoard events',sample_verified=str(sample),tensorboard_files=len(tb),resume='smoke restored the midpoint; no interruption or resume during the scientific run')
        if exp=='e09' and stage=='audit':counters['resume']='Diagnostic reproduction from existing warm or epoch-32 checkpoints. All 28 arms use original data, no new training comparisons.'
    else:
        counters='NOT_APPLICABLE frozen intervention'
    cert=dict(**base,stage=stage,attempt=at,platform=status,submitted=reg,created=actual,gate='user P0-P3, approved protocol, 4 independent ranks, DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1, smoke local + in dev, check_assets --strict',monitor_owner='01a2700c-00d2-7ca0-be2c-3f34f6354f14',
        retries=len([p for p in (w/'acp_receipts').glob(f'submit-cl16-{exp}-{stage}-*.json') if p.stem<sub.stem]),
        command=f'timeout 180m bash {ver}/job.sh {exp} {stage} {at}',entry=str(ver/'plan.txt'),runner=str(ver/'job.sh'),dependency='Torch 2.8.0+cu128 py310 overlay, runtime.tar from 1215_attention_update_allocation',
        training=counters,outputs=outputs,outputs_strict=f'assets/checks/2026-12-16_cl_{exp}_{stage}_{at}.json',run=str(root),scope='Independent worlds or frozen counterfactual conditional retrieval and updates. No public deployment.',scientific_acceptance='Unknown')
    immutable(ver/'certificate.json',cert)
    subprocess.run([sys.executable,'tools/check_assets.py','--strict',*(v for ident in outputs for v in ('--asset',ident)),'--output',cert['outputs_strict']],cwd=REPO,check=True)
if __name__=='__main__':
    receipts(*sys.argv[1:4],list(map(int,sys.argv[4:])))
