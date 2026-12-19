"""Immutable optimizer forks. Each branch gets the exact model, Adam states and cursor.
Only relative step sizes change. Reproduce the unmodified post-switch trajectory first.
"""
from universal import *
from registry import register

def archive(tag,code,world):
    src=ROOT/tag
    if not (src/'train').is_dir():src=ROOT/'remote'/tag/'results'
    key=f'models/{tag}_{int(code):02d}_{world}'
    out=ROOT/key
    if (out/'manifest.json').exists():
        register(key);return
    parent={}
    for dose in ['H','L']:
        p,=list((src/'train').glob(f'{world}_{dose}_{int(code):02d}_*'))
        cfg=read(p/'config.json')
        assert cfg['task']=='books' and 'fork' not in cfg and not cfg['smoke']
        a=(cfg['epochs']+cfg['task_config'].get('foundation',2))*64512//cfg['batch']
        m=read(p/'metrics.json')
        snaps=read(p/'checkpoints.json')
        step=f'step{a}.pt'
        assert snaps[step]['sha']==sha(p/step)
        assert snaps['final.pt']['sha']==m['sha']==sha(p/'final.pt')
        assert m['evals']==read(p/'curve.json')
        portion=[r for r in m['evals'] if r['step']<=a]
        assert portion[-1]['step']==a
        d=out/dose;d.mkdir(parents=True)
        for k in ['config.json','start.json']:shutil.copyfile(p/k,d/k)
        shutil.copyfile(p/step,d/'final.pt')
        assert sha(d/'final.pt')==snaps[step]['sha']
        save(d/'curve.json',portion)
        for tick in portion:
            for pan in ('tail','old','parent'):
                if pan in tick:
                    k=pan+'_'+str(tick['step'])+'.npz'
                    shutil.copyfile(p/k,d/k)
                    assert sha(d/k)==sha(p/k)
        with np.load(p/'updates.npz') as f:
            np.savez(d/'reference.npz',rows=f['rows'][a:],lr=f['lr'][a:],count=f['count'][a:])
        parent[dose]=dict(from_dir=str(p),step=a,checkpoint=snaps[step],reference=m['final'],source_summary=sha(p/'metrics.json'))
    seal(out,dict(id=registry_id(key),parents=parent,producer=sha(Path(__file__))))
    register(key)

def annotate(c,stage,overrides):
    rel=stage['fork']+str(c['world'])
    p=ROOT/rel/c['dose']
    base=read(p/'config.json')
    for field,v in c.items():
        if field not in {'label','smoke'}:
            assert base[field]==v,(field,base[field],v)
    assert c['rates']=={}
    entry=ROOT/rel/'manifest.json'
    meta=read(entry)
    c['fork']=dict(source=rel,hash=sha(entry),path=rel+'/'+c['dose'],ref=meta['parents'][c['dose']],scales=overrides)

def restore(c,model,opt):
    from engine import load_state
    cfg=c['fork']
    folder=ROOT/cfg['path']
    assert sha(folder.parent/'manifest.json')==cfg['hash']
    assert sha(folder/'final.pt')==cfg['ref']['checkpoint']['sha']
    prior=read(folder/'config.json')
    result=load_state(prior,folder/'final.pt',model,opt)
    assert result==(cfg['ref']['step'],cfg['ref']['checkpoint']['tokens'])
    # Empty overrides reproduce the archived continuation, including its
    # optimizer regrouping at the switch. Explicit overrides replace it.
    allocate(model,opt,cfg['scales'] or prior.get('post_rates',{}))
    if 'floor' in c:
        for g in opt.param_groups:g['eps']=c['floor']
    return result

def allocate(model,opt,scales):
    """Split existing Adam groups by role without touching step, moments or params."""
    parts={id(p):k for k,g in model.groups().items() for p in g}
    names={id(p):s for s,p in model.named_parameters()}
    def category(param):
        k=parts[id(param)]
        name=names[id(param)]
        if name=='tok_emb.weight':return 'token'
        if name=='lm_head.weight':return 'output'
        if name=='pos_emb':return 'position'
        if name in ('expert_w1','expert_w2'):return name
        if hasattr(model,'depth') and name.startswith(f'layers.{model.depth-1}.attn.') and k in ('qk','vo'):
            if k=='vo':return 'decoder_vo'
            if name.endswith('q_proj.fine'):return 'fine_query'
            if name.endswith('q_proj.context'):return 'condition_query'
            if 'k_proj.' in name:return 'decoder_key'
            return 'decoder_query'
        if k=='qk' and getattr(model,'query_paths',None):
            if name=='dec_attn.q_proj.fine':return 'fine_query'
            if name=='dec_attn.q_proj.context':return 'condition_query'
        if k=='qk' and name.startswith('dec_attn.') and name.endswith(('.fine','.coarse')):
            return name.rsplit('.',1)[-1]+'_qk'
        if name.startswith('dec_attn.') and k in ('qk','vo'):return 'decoder_'+k
        return k
    known={category(x) for x in model.parameters()}|set(parts.values())|{'all'}
    assert scales.keys()<=known,(scales,known)
    groups=[]
    for group in opt.param_groups:
        new={}
        for p in group['params']:
            key=category(p)
            scale=float(scales.get(key,scales.get(parts[id(p)],scales.get('all',1.0))))
            assert np.isfinite(scale) and scale>=0
            new.setdefault(scale,[]).append(p)
        for scale,subset in new.items():
            groups.append(dict(group,params=subset,lr=group['lr'].clone(),scale=scale))
    opt.param_groups=groups
    assert sum(len(g['params']) for g in groups)==len(parts)

def control(c,path):
    if 'fork' in c and not c['smoke'] and not c['fork']['scales'] and not c.get('refresh') and 'teacher' not in c:
        ref=c['fork']['ref']
        assert read(path/'metrics.json')['final']==ref['reference'],'unmodified learning failed to replay'
        with np.load(path/'updates.npz') as a,np.load(ROOT/c['fork']['path']/'reference.npz') as b:
            for k in ('rows','count','lr'):assert np.array_equal(a[k],b[k]),k
        save(path/'replay.json',dict(exact=True,final=ref['reference'],step=ref['step']))

if __name__=='__main__':
    for world in sys.argv[3:]:archive(sys.argv[1],sys.argv[2],int(world))

