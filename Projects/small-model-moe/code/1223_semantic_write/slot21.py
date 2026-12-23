"""Post-result S2. Source controls at the L7 reader with original V0 branch retained."""
from runner21 import *
from tasks import enc
def mixes(p,t):
    n=p.n
    layers=[i for i in p.v if i<=t]
    assert layers[0]==0 and layers[-1]==t
    vs=[p.v[i] for i in layers]
    scores=n.slot_gates[len(vs)-2](p.u[t]).unflatten(-1,(4,len(vs))).transpose(1,2)
    def mix(sel):
        g=scores[...,sel].softmax(-1)
        return sum(g[...,l:l+1]*vs[k] for l,k in enumerate(sel))
    sel=list(range(len(vs)))
    err=(mix(sel)-p.mem[t][1]).abs().max().item()
    assert err<1e-4,err
    out={'no0':mix(sel[1:]),'two':mix([0,len(vs)-1]),'now':vs[-1],'zero':vs[0],'old':mix(sel[:-1]),'native':p.mem[t][1]}
    return out,scores.softmax(-1),layers
def features(n,f,a,s):
    dest=J/f'slot_{key(a,s)}.npz'
    if dest.exists():return
    ds=readset('questions')
    z=collections.defaultdict(list)
    for i in range(0,len(ds),128):
        entries=ds[i:i+128];txt=[enc(q['stem']) for q in entries]
        ids=np.full((len(txt),26),50256,np.int32)
        for u,b in enumerate(txt):ids[u,:len(b)]=b
        p=Replay(n,gpu(ids));mask=(torch.arange(ids.shape[1],device='cuda')[None,:]<gpu([len(x) for x in txt])[:,None])[:,None,:,None]
        def pool(x):return ((x*mask).sum(2)/mask.sum(2)).cpu().numpy()
        for t in sorted(n.ref_set):
            v,weights,layers=mixes(p,t)
            for k,b in v.items():z[f'{k}{t}'].append(pool(b).reshape(len(txt),-1))
            z[f'weights{t}'].append(pool(weights))
            z[f'norms{t}'].append(pool(torch.stack([p.v[l].norm(dim=-1) for l in layers],-1)))
            z[f'weighted{t}'].append(pool(torch.stack([p.v[l].norm(dim=-1) for l in layers],-1)*weights))
        del p
    z={k:np.concatenate(v) for k,v in z.items()}
    with np.load(J/f'feats_{key(a,s)}.npz') as src:
        for t in n.ref_set:assert np.max(abs(z[f'native{t}']-src[f'F{t}']))<1.e-4
    save(dest,z)
    print('saved',dest.name,flush=True)
def control(n,f,a,s):
    dest=J/f'slot_read_{key(a,s)}.npz'
    if dest.exists():return
    t=7;task=Tasks('questions')
    values={}
    for i,b in enumerate(task.batches()):
        p=Replay(n,b.x)
        v,_,_=mixes(p,t)
        if i==0:validate(n,f,a,b,f(n,b.x))
        for name,ff in v.items():
            # Reads in L8 and L9 use the ordinary K7,F7 memory.
            h=p.suffix({t:(p.mem[t][0],ff)})
            arr=values.setdefault(name,task.empty())
            np.add.at(arr,b.targets,b.score(n,h))
        if i%10==0:print('slot',a,s,i,flush=True)
    values={k:u.reshape(-1,2) for k,u in values.items()}
    err=abs(values['native']-np.load(path(a,s,'questions'))['lp']).max()
    assert err<1.e-4
    save(dest,dict(**values,**task.meta(),err=err))
@torch.no_grad()
def main(spec):
    init()
    for a,s in points(spec):
        n,f=load(a,s)
        features(n,f,a,s)
        control(n,f,a,s)
        del n,f;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main(sys.argv[1])
