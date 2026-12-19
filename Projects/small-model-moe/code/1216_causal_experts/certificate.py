"""Consolidate immutable release, platform query, environment and outcome evidence."""
from util import *
import sys
def certificate(stage):
    base=ROOT/'remote'/stage
    log=base/'acp_receipts'
    run=base/'results'
    ver=base/'release'
    receipt=json.loads(next(log.glob('submit-*.json')).read_text())
    state=json.loads(sorted((log/'states').glob('*.json'))[-1].read_text())
    assert state['name'] in receipt['raw_output'] and state['state']=='SUCCEEDED'
    assert (run/'DONE').exists()
    spec=json.load(open(ver/(stage+'.json')))
    cmd=next(x for x in (ver/'plan.txt').read_text().splitlines() if x.startswith('set -euo'))
    is_spot=(ver/'profile.txt').read_text().strip()=='5090-2-spot'
    cert=dict(owner='research/small-model-moe/main/explore/1216_causal_experts/log.md',
              monitor_owner='Codex 01a27e01-aa37-7fb2-9715-8db9f5cfade0',
              subject='公共预测与因果专家 DCLM 探索',job=state,receipt=receipt,
              scope=('合并模型的小试，用户本轮授权单机两张 5090 Spot' if is_spot else '模型开发及留出验证，用户授权 Reserved 合计最多四张，单机独立实验'),
              gates='dry run then ALLOW_SUBMIT PROTOCOL_APPROVED, embedded per-arm smoke and cross-arm check before training',
              command=cmd,roots=dict(release=str(ver),results=str(run),log=str(log/'pod')),
              train_config=spec,devices=(run/'devices.csv').read_text().splitlines(),startup=(run/'start').read_text().strip(),
              terminal=(run/'DONE').read_text().strip(),retries=int('retry_of' in spec),retry_of=spec.get('retry_of'),
              inputs=(ver/'inputs.txt').read_text().splitlines(),activation=(ver/'job.sh').read_text(),
              validation_hashes={str(p):sha(p) for p in [ver/'code.sha256',ver/'data.sha256',run/'checked.json']},
              monitoring='sco describe, retained pod log, gpu logs and event/checkpoint readback',
              eligibility='Exploratory only. Scientific determination belongs to the researcher.')
    if (run/'train_checked.json').exists():
        r=json.load(open(run/'train_checked.json'))
        s=json.load(open(run/'smoke_checked.json'))
        assert all(v['smoke']['max_diff']<1e-5 for v in s)
        cert.update(
            engineering_checkpoints=len(s),max_resume_error=max(v['smoke']['max_diff'] for v in s),
            training=dict(dp=1,accumulation=1,microbatch=spec['batch'],global_batch=spec['batch'],
                          regular_tokens_per_update=spec['batch']*r[0]['model']['span'],
                          primary='cumulative valid prediction tokens',loss='tokens/train_lm_loss, mean per valid token',
                          components=[],schedule='5% token warmup then cosine to 10%, check dev at 10/25/50/75/100 percent of updates',
                          tensorboard='train/s*/tensorboard',resume='step and cumulative token readback',
                          activation='Torch 2.8 cu128 + 1215_attention_update_allocation runtime layer'),
            arms=[])
        roots=[run/'train'/('s'+str(x['seed'])+'_'+x['model']['arm']) for x in r]
        for x,p,actual in zip(r,roots,file_digests([p/'final.pt' for p in roots]),strict=True):
            first=json.loads((p/'curve.jsonl').read_text().splitlines()[0])
            assert np.isfinite(first['train_nll'])
            assert actual==x['checkpoint']['sha256']
            cfg=json.load(open(p/'config.json'))
            components=cfg.get('component_registry',{})
            if components:
                new=dict(arm=x['model']['arm'],registry=components)
                if new not in cert['training']['components']:cert['training']['components'].append(new)
                assert x['tensorboard'].get('aux')
                assert np.isfinite(first['total_loss'])
            cert['arms'].append(dict(arm=x['model']['arm'],seed=x['seed'],first=first,
                             objective=cfg.get('objective','NLL'),components=components,
                             tokens=x['budget'],steps=x['updates'],params=x['params'],
                             eval_positions=[z['tokens'] for z in x['history']],
                             checkpoint=x['checkpoint'],path=str(p),events=x['tensorboard'],
                             train_seconds=x['train_seconds'],device=x['device'],torch=x['torch']))
    if (run/'eval/manifest.json').exists():
        m=run/'eval/manifest.json'
        cert['heldout']=dict(path=str(m),sha256=sha(m),runs=json.load(open(m))['training_runs'])
    save(base/'execution_certificate.json',cert)
    print(state['name'],state['state'],cert['terminal'],len(cert.get('arms',[])))
if __name__=='__main__':
    for stage in sys.argv[1:]:certificate(stage)
