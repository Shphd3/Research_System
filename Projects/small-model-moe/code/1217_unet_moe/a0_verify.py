"""Reject nonmatching A0 updates or an incomplete training release before counting success."""
from universal import *
from a0_inputs import BASE,TOKENS
from a0_eval import aggregates
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def lines(f):return [json.loads(t) for t in f.read_text().splitlines()]
def verify(spec,d,mode):
    records=lines(d/'metrics.jsonl')
    stop=3 if mode=='engineering' else 3816
    origin=0 if mode=='engineering' else spec.get('first_done',0)
    end=read(d/'complete.json')
    meta=read(d/'source.json')
    assert meta['model']==spec['train'] and meta['params']['total']==507988992 and meta['world']==4
    assert meta['identity']==read(BASE/'initial.json') and meta['contract']==end['contract']
    assert len(records)==stop-origin and end['steps']==stop and end['mode']==mode
    assert end['tokens']==records[-1]['tokens_seen']
    expected=read(BASE/'batches.json')
    for j,z in enumerate(records,origin):
        E=expected[j]
        assert z['optimizer_step']==j+1
        assert [z['global_sample_mask_sha256'],z['effective_tokens_per_update'],z['tokens_seen']]==E[:3]
        assert z['global_sample_id_sha256']==E[-1] and abs(z['learning_rate']-E[3])<1.e-12
        assert z['lm_loss']==z['total_loss'] and np.isfinite([z['lm_loss'],z['gradient_norm'],z['valid_tokens_per_second']]).all()
        assert z['original_a0']==E[4] and len(z['layers'])==8
        assert min(z['query_gradient_norms'])>0 and min(z['router_gradient_norms'])>0
        for layer in z['layers']:
            assert len(layer['expert_counts'])==8 and sum(layer['expert_counts'])==E[1]*2
            assert layer['bias_updates']==j+1 and layer['dropped_assignments']==0
    e=EventAccumulator(str(d/'tensorboard'),size_guidance={'scalars':0}).Reload()
    for tag,key,axis in [('tokens/train_lm_loss','lm_loss','tokens_seen'),('tokens/train_total_loss','total_loss','tokens_seen'),
              ('updates/train_lm_loss','lm_loss','optimizer_step'),('updates/train_total_loss','total_loss','optimizer_step'),
              ('updates/learning_rate','learning_rate','optimizer_step'),('progress/tokens_seen','tokens_seen','optimizer_step'),
              ('progress/optimizer_step','optimizer_step','tokens_seen'),
              ('progress/effective_tokens_per_update','effective_tokens_per_update','optimizer_step')]:
        v=e.Scalars(tag)
        assert [t.step for t in v]==[r[axis] for r in records]
        np.testing.assert_array_equal([t.value for t in v],np.array([r[key] for r in records],dtype='f'))
    if mode=='engineering':
        for r in range(4):
            q=read(d/f'replay_{r}.json')
            assert q['exact_loads'] and q['steps']==3 and abs(q['ce']-q['replay_ce'])<=1.e-6 and q['max_abs']<=2.e-6
        assert abs(records[0]['lm_loss']-expected[0][4])<.12
    else:
        for step,n in zip((1908,3816),TOKENS):
            if step<=origin:continue
            p=d/'milestones'/('token_%012d'%n)
            index=read(p/'manifest.json')
            assert index['complete'] and index['tokens_seen']==n and index['optimizer_step']==step
            assert len(index['files'])==5
            check_files(p,{f['path']:f['sha256'] for f in index['files']})
            meta=read(d/f'heldout_{step:09d}.json')
            raw=d/f'heldout_{step:09d}.npz'
            assert meta['tokens']==n and meta['sha']==sha(raw) and meta['source']==sha(BASE/'eval.npy')
            with np.load(raw) as a:assert meta['metrics']==aggregates(a['loss'])
    return dict(rows=len(records),first_step=origin+1,last_step=stop,targets=end['tokens'],
         training_tok_s=sum(t['effective_tokens_per_update'] for t in records)/sum(t['step_seconds'] for t in records),
         peak_gib=max(t['peak_reserved_gib'] for t in records),seconds=end['seconds'],history=sha(d/'metrics.jsonl'),
         tbevents='ok',masks='A0 same ordered sample IDs, effective masks and learning rates')

if __name__=='__main__':
    tag,mode=sys.argv[1:]
    dest=Path(os.environ['OUT'])
    facts=verify(read(tag+'.json'),dest/mode,mode)
    save(dest/(mode+'_checked.json'),facts)
    print(tag,mode,facts,flush=True)

