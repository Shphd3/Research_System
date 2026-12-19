"""Consolidate immutable release, platform query, environment and outcome evidence."""
from universal import *
import sys
def certificate(stage):
    base=ROOT/'remote'/stage
    log=base/'acp_receipts'
    run=base/'results'
    ver=base/'release'
    receipt=json.loads(next(log.glob('submit-*.json')).read_text())
    state=json.loads(sorted((log/'states').glob('*.json'))[-1].read_text())
    assert state['name'] in receipt['raw_output']
    recovery=None
    if (run/'recovery_proof.json').is_file():
        assert state['state'] in ('SUSPENDED','STOPPED','SUCCEEDED')
        rd=ROOT/'interruptions'/'recovery0758'
        recovery=read(rd/(stage+'_acceptance.json'))
        assert recovery['sha']==sha(run/'train_checked.json') and recovery['code']==sha(ver/'code.sha256')
        assert recovery['source']==str(run) and recovery['retained']+recovery['recovered']==recovery['complete']
        assert recovery['retained']==len(read(run/'recovery_proof.json')['complete'])
        assert state['name'] in (log/'stop-after-verified.txt').read_text() and (run/'recovery_train_complete').exists()
        recovery.update(method='Original pod, same released matrix, new output on temporary disk. Validated all runs again on persistent volume before stopping stalled workers.',evidence=str(rd),raw_job_state=state['state'])
    else:
        assert state['state']=='SUCCEEDED'
    assert (run/'DONE').exists()
    spec=json.load(open(ver/(stage+'.json')))
    cmd=next(x for x in (ver/'plan.txt').read_text().splitlines() if x.startswith('set -euo'))
    is_spot=(ver/'profile.txt').read_text().strip()=='5090-2-spot'
    cert=dict(owner='research/small-model-moe/main/explore/1217_unet_moe/log.md',
              monitor_owner='Codex 01a27e01-aa37-7fb2-9715-8db9f5cfade0',
              subject='U-Net 内的粗语境和细粒度计算',job=state,receipt=receipt,
              scope=('同预算开发小试，用户本轮授权单机两张 5090 Spot' if is_spot else '模型开发及留出验证，用户授权 Reserved 合计最多四张，单机独立实验'),
              gates='dry run then ALLOW_SUBMIT PROTOCOL_APPROVED, embedded per-arm smoke and cross-arm check before training',
              command=cmd,roots=dict(release=str(ver),results=str(run),log=str(log/'pod')),
              train_config=spec,devices=(run/'devices.csv').read_text().splitlines(),startup=(run/'start').read_text().strip(),
              terminal=(run/'DONE').read_text().strip(),retries=int('retry_of' in spec),retry_of=spec.get('retry_of'),
              inputs=(ver/'inputs.txt').read_text().splitlines(),activation=(ver/'job.sh').read_text(),
              validation_hashes={str(p):sha(p) for p in [ver/'code.sha256',ver/'data.sha256',run/'checked.json']},
              monitoring='sco describe, retained pod log, gpu logs and event/checkpoint readback',
              eligibility='Exploratory only. Scientific determination belongs to the researcher.')
    if recovery:
        cert.update(storage_recovery=recovery,retries=1)
    train=read(run/'train_checked.json')
    smoke=read(run/'smoke_checked.json')
    restarts=read(run/'restart_checked.json')
    assert len(train)==len(spec['worlds'])*len(spec['models'])*len(spec.get('doses',['H','L']))
    assert len(smoke)==len(spec['models']) and all(r['exact'] for r in restarts.values())
    B=spec.get('batch',64)
    cert.update(engineering_checkpoints=len(smoke),replay=restarts,gpu_used=True,resource_profile=(ver/'profile.txt').read_text().strip(),
        execution_surface='acp',image_id='shphd-lite-0911',
        training=dict(dp=1,accumulation=1,microbatch=B,global_batch=B,
                      loss='mean next token cross-entropy over valid targets plus explicit load term',
                      schedule='frozen matrix recipe, per-update lr in updates.npz, annealing in engine.rate',
                      tensorboard='train/<world>_<dose>_<id>_<label>/tensorboard',
                      events='dual time axis, all CE and all unscaled / scaled regularizers',
                      resume='full optimizer, model, cursor and RNG. 4 then 8 steps',
                      activation='Torch 2.8 cu128 and 1215_attention_update_allocation runtime'),
        arms=train)
    for v,h in zip(train,file_digests([run/'train'/x['name']/'final.pt' for x in train]),strict=True):
        assert v['ckpt']['sha']==h and v['ckpt']['tokens']==v['budget']
    if 'retained' in spec:
        proof=read(run/'retained.json')
        d=ROOT/spec['retained']
        assert proof==read(d/'proof.json') and proof['original_job']==spec['retry_of']
        assert sha(d/'manifest.json')==spec['retained_sha']
        assert proof['complete']=={r['name']:r['ckpt']['sha'] for r in train if r['name'] in proof['complete']}
        kept=[s[5:].strip() for p in (run/'train').glob('gpu*.log') for s in p.read_text().splitlines() if s.startswith('kept ')]
        assert sorted(kept)==sorted(proof['complete'])
        cert.update(reuse=proof,fresh=len(train)-len(kept))
    save(base/'execution_certificate.json',cert)
    print(state['name'],state['state'],cert['terminal'],len(train))
if __name__=='__main__':
    for stage in sys.argv[1:]:certificate(stage)

