"""Read back actual smoke traces, stream counts, independent gate and stage receipts."""
from register import *
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
A=R/'audit/r02'
j=lambda p:json.loads(p.read_text())
def verify():
    z=j(V/'roles.json'); web=set(); raw=np.load(V/'web.npz'); avail=set(raw['docs'].tolist())
    for n in z['seeds']:
        for step,docs in enumerate(j(V/f'{n}.json'),1):
            assert sum(x[2] for x in docs)==1024
            assert sorted(i for k,i,v in docs if k=='film')==(list(range(12)) if step<=64 and step%2==1 else [])
            for k,i,count in docs:
                if k=='web':
                    assert i in avail and i not in web and 1<=count<=64
                    web.add(i)
        assert step==72
    webmeta=j(V/'web_ids.json')
    assert not web.intersection(webmeta['sae_dev']+webmeta['replicate'])
    checks={}
    for name in ['D','S','Rnd','Ideal','Same','L','P','G']:
        r=R/'smoke/r02'/name
        tb=EventAccumulator(str(r/'tensorboard')).Reload()
        events=j(r/'events.json')
        assert len(events)==4
        for key in ['tokens/train_lm_loss','tokens/train_total_loss','progress/optimizer_step','updates/train_lm_loss','updates/learning_rate','updates/router_lr','progress/tokens_seen','progress/effective_tokens_per_update']:
            assert key in tb.Tags()['scalars']
        for k in tb.Tags()['scalars']:
            rows=tb.Scalars(k);unit=1024 if k.startswith('tokens/') or k=='progress/optimizer_step' else 1
            assert [r.step for r in rows]==[unit*i for i in range(1,5)]
            assert all(np.isfinite(r.value) for r in rows)
            if k.startswith('tokens/train_'):
                assert np.allclose([r.value for r in rows],[q['lm' if k=='tokens/train_lm_loss' else 'loss'] for q in events])
        if name in ['L','P','G']:
            for k in ['tokens','updates']:
                for loss in ['pair','bal']:
                    for suffix in ['raw','weighted']:
                        assert f'{k}/loss_component/{loss}_{suffix}' in tb.Tags()['scalars']
            for q in events:assert abs(q['lm']+.01*q['bal']+q['coefficient']*q['pair']-q['loss'])<1e-7
        checks[name]=dict(step=4,targets=4096,tags=tb.Tags()['scalars'],final=events[-1]['lm'])
    for reg in ['dataset_e10_artist_streams_v01','checkpoint_e10_artist_smoke_r02','analysis_e10_artist_entry_r02']:
        d=j(R/'registry'/(reg+'_20261216.json'))
        for item in d['members']:assert item==member(Path(item['path'])),item
    return dict(streams=len(z['seeds']),unique_training_docs=len(web),events=checks)
if __name__=='__main__':
    audit=verify()
    (A/'checked.json').write_text(json.dumps(audit,indent=2))
    for i in [1,2]:
        tag='r%02d'%i;root=R/'smoke'/tag;ver=R/'smoke/release'/tag
        sub,=(R/'smoke/acp_receipts').glob('submit-*'+tag+'*.json')
        receipt=j(sub);term=j(ver/'terminal.json')
        assert term['display_name']==receipt['job_name'] and term['state']==['FAILED','SUCCEEDED'][i-1]
        log,=(R/'smoke/acp_receipts/pod').glob('*'+tag+'*.log')
        cert=dict(protocol=str(proto),protocol_sha256=sha(ver/'protocol.md'),job=term,resolved=receipt['resolved_tuple'],submitted_at=receipt['submitted_at'],terminal_record='update_time is observed platform timestamp, not guaranteed exact end time',gpu_used=(i==2),gpu_ids_used=[0] if i==2 else [],devices=(root/'devices.csv').read_text(),receipt=str(sub),retry=i-1,activation='job.sh torch280-cu128-py310 overlay and 1215 runtime.tar',command=f'timeout 20m bash {ver}/job.sh smoke {tag}',release=str(ver),source=member(ver/'code.sha256'),gate='user approved E10 v0.1 smoke then dev baseline only after smoke, DRY_RUN=0 ALLOW_SUBMIT=1 PROTOCOL_APPROVED=1',scope='no development matrix, no confirmation',root=str(root),log=str(log),monitor='01a2700c-00d2-7ca0-be2c-3f34f6354f14',observed='preflight parent access check only; missing archived analyses' if i==1 else 'smoke accepted; dev entry failed old denominator; formal run ineligible',scientific_acceptance='Unknown',training='NOT_APPLICABLE')
        if i==2:
            cert.update(training=dict(global_batch='1024 valid targets: 12 mock sentences plus web filler on odd steps, 16 web on even steps',accumulation=1,dp=1,microbatch='entire update',ledger=audit,telemetry='*/tensorboard, tokens/train_lm_loss global mean, valid next token axis',coefficients='bal .01 for L P G, pair .05 for P G, means as protocol 8.2',checkpoints=[2,4],resume='independent exact repeat steps 3/4',schedule='constant 0.0001, 4096 primary targets per mock arm; replay 2048 extra',heldout='read-only dev entry',wall_end=(root/'DONE').read_text().strip()))
        (ver/'certificate.json').write_text(json.dumps(cert,indent=2))
    register('analysis','audit_r02',A,list(A.glob('*.*')),dict(job='pt-5nupvjs0 + independent CPU replay',inputs=['analysis_e10_artist_entry_r02_20261216','checkpoint_e10_artist_smoke_r02_20261216'],interface='264 dev strings and table audit, no fitted film effects',sources=[member(Path(__file__).with_name(s)) for s in ['audit.py','replay.py','certify.py']]))
    print('verified',audit['streams'],audit['unique_training_docs'])
