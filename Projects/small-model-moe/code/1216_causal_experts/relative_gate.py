"""Causal exchange test. Swap only the proportions over expert transformations.

Keep pointer, recipient memory, public logits and total readout weight fixed. Pair
distinct documents symmetrically and never use an outcome to select a donor.
"""
import sys,torch
from util import ROOT, HERE, sha, np, json, shutil, seal
from confirm import restore
from real_results import dump, previous, verify

def pairs(data,dominant,vocab,same_y=False,seed=197771):
    n,t=dominant.shape
    assert data.shape==(n,t+1)
    lag=np.floor(np.log2(1+np.arange(t))).astype('int64')
    x=data[:,:-1].astype('int64')
    key=x*int(lag[-1]+1)+lag
    if same_y:key=key*vocab+data[:,1:]
    k=key.ravel()
    a=dominant.ravel()
    rng=np.random.default_rng(seed)
    perm=np.lexsort((rng.random(n*t),a,k))
    _,start,count=np.unique(k[perm],return_index=True,return_counts=True)
    # Within each stratum sort by dominant expert; pair lower and upper halves.
    # Discard collisions, no rematching by outcome, one donor use per position.
    j=np.arange(n*t)
    offset=j-np.repeat(start,count)
    size=np.repeat(count,count)
    take=j[offset<size//2]
    p,q=perm[take],perm[take+(size[take]+1)//2]
    use=(a[p]!=a[q])&(p//t!=q//t)
    p,q=p[use],q[use]
    assert np.all(k[p]==k[q])
    sw=j.copy()
    sw[p]=q;sw[q]=p
    assert np.all(sw[sw]==j)
    return sw.reshape(n,t)

def reassign(r,donors,skip):
    k=int(skip)
    mass=r[...,k:].sum(-1,keepdim=True)
    d=donors[...,k:];den=d.sum(-1,keepdim=True)
    # No available weight at the donor means the intervention is undefined.
    if not torch.all(den>0):raise ValueError("donor has no relative gate")
    return torch.cat([r[...,:k],d*(mass/den)],-1)

def revise(m,z,u,r):
    if hasattr(m,'study_u'):
        gated=(u.unflatten(-1,(m.study_experts,m.study_group_dim))*r[...,None]).flatten(-2)
        logits=z+(gated.to(m.study_u.dtype)@m.study_u.T).float()
    else:logits=m.revise(z,u,r)
    return logits.log_softmax(-1)

@torch.inference_mode()
def run_one(m,docs,rare,ref,name,folder):
    skip=not hasattr(m,'study_u')
    start=int(skip)
    data=torch.as_tensor(docs,device='cuda',dtype=torch.long)
    bs=32
    with torch.autocast('cuda',torch.bfloat16):
        r=torch.cat([m.traces(row[:,:-1])[2]['r'] for row in data.split(bs)])
    dom=r[...,start:].argmax(-1).cpu().numpy()
    assert dom.max()>0 and r.shape[-1]-start>=2
    ix=np.arange(dom.size).reshape(dom.shape)
    swaps={s:pairs(docs,dom,m.vocab,s=='matched_y') for s in ['matched_x','matched_y']}
    routes={}
    for label,swap in swaps.items():
        donor=r.flatten(0,1)[torch.as_tensor(swap,device='cuda')]
        rr=reassign(r,donor,skip)
        valid=torch.as_tensor(swap!=ix,device='cuda')
        routes[label]=torch.where(valid[...,None],rr,r)
        torch.testing.assert_close(routes[label][...,start:].sum(-1),r[...,start:].sum(-1),atol=2e-6,rtol=1e-6)
    save={'dom':dom.astype('int8')}
    records={k:[] for k in ['native']+list(routes)}
    for j,row in enumerate(data.split(bs)):
        x,y=row[:,:-1],row[:,1:]
        pred=[]
        hook=m.lm_head.register_forward_hook(lambda layer,args,val:pred.append(val.float()))
        try:
            with torch.autocast('cuda',torch.bfloat16):
                pub,base,info=m.traces(x)
                assert len(pred)==1
                sl=slice(j*bs,(j+1)*bs)
                assert torch.equal(info['r'],r[sl])
                for k,g in dict(native=r,**routes).items():
                    lp=revise(m,pred[0],info['u'],g[sl])
                    if k=='native':assert torch.equal(lp,base[0])
                    val=-m.target((lp,*pub[1:]),x,y)
                    records[k].append(val.cpu().numpy())
        finally:hook.remove()
    base=np.concatenate(records['native'])
    err=base-ref
    assert abs(err.mean())<1.e-4
    tail=rare[docs[:,1:]]
    first=~previous(docs,m.vocab)
    masks=dict(all=np.ones_like(tail),freq=~tail,tail=tail,tail_new=tail&first,tail_seen=tail&~first)
    seed,arm=name.split('_',1)
    rows=[]
    for k,p in swaps.items():
        mask=p!=ix
        diff=np.concatenate(records[k])-base
        assert np.all(diff[~mask]==0) and np.isfinite(diff).all()
        save[k+'_permutation']=p.astype('int32')
        save[k+'_delta']=diff
        for g,s in masks.items():
            keep=mask&s
            assert np.any(keep)
            rows.append(dict(seed=int(seed[1:]),arm=arm,match=k,subset=g,n=int(keep.sum()),total=int(s.sum()),
              docs=int(keep.any(-1).sum()),baseline=float(base[keep].mean(dtype='float64')),
              delta=float(diff[keep].mean(dtype='float64')),delta_per_all=float(diff[s].mean(dtype='float64')),
              avg_device_difference=float(err.mean()),mean_absolute_error=float(np.abs(err).mean())))
    np.savez(folder/(name+'.npz'),**save)
    return rows

def main(stage,arms):
    base=ROOT/'remote'/stage
    spec=json.load(open(base/'release'/(stage+'.json')))
    src=base/'results/eval'
    trainset=ROOT/spec.get('data','text')
    data=ROOT/spec.get('eval_source',trainset.name)
    for d in dict.fromkeys((data,trainset,src)):verify(d)
    out=ROOT/(stage+'_relative')
    out.mkdir()
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    x=np.load(data/'eval.npy')
    rare=np.load(trainset/'groups.npy')>=2
    rows=[]
    for arm in arms:
        for seed in spec['seeds']:
            name=f's{seed}_{arm}'
            model=restore(base/'results/train'/name)
            with np.load(src/name/'text.npz') as f:loss=f['raw_loss']
            add=run_one(model,x,rare,loss,name,out)
            rows.extend(add)
            print(name,[(c['n'],round(c['delta'],6)) for c in add if c['subset']=='all'],flush=True)
            del model
    dump(out/'scores.csv',rows)
    shutil.copy(HERE/'relative_gate.py',out)
    seal(out,dict(stage=stage,unit='directed endpoints, two per symmetric matched pair for all',arms=arms,
                  docs=len(x),source=sha(src/'manifest.json'),preserve='total readout weight, memory, pointer, public'))
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
