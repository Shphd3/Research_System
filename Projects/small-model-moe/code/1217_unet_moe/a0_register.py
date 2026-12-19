"""Reopen the model, optimizer and RNG for all saved A0 recovery and evaluation points."""
from universal import *
import torch,gc
from a0_inputs import BASE,TOKENS
from a0_eval import aggregates
from accept_release import certificate
from registry import register

def reopen(folder,spec,identity):
    from a0_bridge import LayerRead
    h=read(folder/'manifest.json')
    assert h['complete'] and len(h['files'])==5
    state=torch.load(folder/'state.pt',map_location='cpu',weights_only=False,mmap=True)
    cursor=state['optimizer_step']
    tokens=state['tokens_seen']
    assert [cursor,tokens]==[h['optimizer_step'],h['tokens_seen']]
    assert read(BASE/'batches.json')[cursor-1][2]==tokens
    cfg=spec['train']
    ext=state['extra_training_state']
    assert ext['model_config']==cfg['model'] and ext['arm']==spec['variant']
    assert ext['initial_identity']==read(BASE/'initial.json') and ext['window']==cfg['window']
    assert ext['training_contract_sha256']==identity['contract']
    assert len(ext['lane_states'])==4 and state['scheduler']['last_epoch']==cursor
    for i in range(4):
        rng=torch.load(folder/f'rng_rank_{i:05d}.pt',map_location='cpu',weights_only=False)
        assert set(('python','numpy','torch_cpu','torch_cuda')).issubset(rng)
        assert rng['torch_cpu'].numel()>0 and len(rng['torch_cuda'])>0
    with torch.device('meta'):
        m=LayerRead(cfg['model'],cfg['arm'],cfg['window'])
    m.load_state_dict(state['model'],strict=True,assign=True)
    assert m.parameter_counts()==identity['params'] and m.parameter_counts()['total']==507988992
    assert all(b.moe.load_bias_updates.item()==cursor for b in m.blocks)
    weights=[p for p in m.parameters() if p.ndim>=2]+[p for p in m.parameters() if p.ndim<2]
    opt=state['optimizer']
    inds=[j for g in opt['param_groups'] for j in g['params']]
    assert len(inds)==len(set(inds))==len(opt['state'])==len(weights)
    def finite(t):
        assert t.dtype==torch.float32
        for v in t.detach().reshape(-1).split(1048576):assert torch.isfinite(v).all()
    for p,idx in zip(weights,inds,strict=True):
        finite(p)
        z=opt['state'][idx]
        assert z['step'].item()==cursor and z['exp_avg'].shape==z['exp_avg_sq'].shape==p.shape
        finite(z['exp_avg']);finite(z['exp_avg_sq'])
    return dict(optimizer_step=cursor,tokens_seen=tokens,weights=len(inds),strict=True,
                optimizer_finite=True,contract=identity['contract'],manifest=sha(folder/'manifest.json'))

def main(tag):
    rel=f'remote/{tag}/results'
    d=ROOT/rel
    ver=d.parent/'release'
    sys.path[:0]=[str(ver),str(ver/'native'),str(ver/'native/vendor')]
    cert=certificate(tag)
    spec=cert['train_config']
    assert spec['offline']=='a0_scale' and spec['variant']==spec['train']['arm']
    ident=read(d/'train/source.json')
    assert spec['train']==ident['model'] and ident['identity']==read(BASE/'initial.json')
    for step,n in zip((1908,3816),TOKENS):
        if step<=spec.get('first_done',0):continue
        raw=d/'train'/f'heldout_{step:09d}.npz'
        ref=read(raw.with_suffix('.json'))
        assert ref['source']==sha(BASE/'eval.npy') and ref['sha']==sha(raw)
        with np.load(raw) as a:
            assert int(a['tokens'])==n and aggregates(a['loss'])==ref['metrics']
            np.testing.assert_array_equal(a['seq_ids'],np.arange(1024))
    snapshots=sorted((d/'train').glob('*/*/state.pt'))
    assert any('milestones' in p.parts for p in snapshots)
    proof={}
    for state in snapshots:
        p=state.parent
        proof[str(p.relative_to(d))]=reopen(p,spec,ident)
        gc.collect()
        print('read',p,flush=True)
    payload=dict(id=registry_id(rel),kind='a0_complete',job=cert['job']['name'],variant=spec['variant'],checkpoints=proof)
    if not (d/'manifest.json').exists():seal(d,payload)
    meta=read(d/'manifest.json')
    assert payload=={k:v for k,v in meta.items() if k!='files'}
    for state in snapshots:
        p=state.parent
        for f in read(p/'manifest.json')['files']:
            assert f['sha256']==meta['files'][str((p/f['path']).relative_to(d))]
    register(rel)

if __name__=='__main__':main(sys.argv[1])

