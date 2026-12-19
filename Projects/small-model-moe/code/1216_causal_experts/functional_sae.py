"""AE with optional route-score and downstream-write penalties. Frozen model only."""
from util import ROOT,HERE,json,np,Path,sha,save,seal,shutil
from real_results import dump,verify
from routing_neighbors import trace,donors,evaluate,STEPS,FIT
from confirm import restore
from sae_fit import fit,check,dense_codes,fingerprint
import sys,torch
import torch.nn.functional as F

def centered_router(m,i=-1):
    w=m.intra_routers[i].weight.float().detach().reshape(m.fair_groups,4,m.dim)
    return (w-w.mean(1,keepdim=True)).flatten(0,1)

@torch.no_grad()
def responses(m,x,i=-1,chunk=512):
    """Squared norm of changing group g from its current write to expert e."""
    assert not m.training and x.ndim==2 and x.shape[1]==m.dim
    i=i%len(m.intra_layers)
    G=m.fair_groups
    ff=[m.blocks[m.intra_layers[i]].ffn,m.intra_extra_ffns[i]]
    D=m.dim
    V=torch.cat([f.w_down.weight for f in ff],1).T.reshape(4,G,-1,D).flatten(0,1).contiguous()
    energy=torch.empty(len(x),G,4,device=x.device)
    for start in range(0,len(x),chunk):
        a=x[start:start+chunk]
        n=len(a)
        gate=m._route_detailed(a[None],i)[0].reshape(n,G,4)
        z=torch.cat([F.silu(f.w_gate(a))*f.w_up(a) for f in ff],1).view(n,4*G,-1)
        v=torch.bmm(z.transpose(0,1),V).transpose(0,1).reshape(n,4,G,D).transpose(1,2)
        base=(gate[...,None]*v).sum(2,keepdim=True)
        energy[start:start+n]=(v-base).square().sum(-1)
    return energy.flatten(1)

class Metric:
    @torch.no_grad()
    def __init__(self,m,x,kind,energy):
        self.w=centered_router(m)
        self.recon_scale=float(1./x.var(0,unbiased=False).mean())
        self.logit_scale=float(1./F.linear(x,self.w).var(0,unbiased=False).mean())
        self.importance=None
        self.meta=dict(penalty=kind,operator='group-centered logits',width=self.w.size(0))
        if kind=='effect':
            assert energy.shape==(len(x),len(self.w)) and torch.isfinite(energy).all()
            t=(energy/energy.mean()).clamp_(.05,20.)
            t/=t.mean()
            self.importance=t
            self.meta.update(mean=float(t.mean()),std=float(t.std()),energy_mean=float(energy.mean()),
                             weight_shape=list(t.shape),max_weight=float(t.max()))
        else:assert kind=='score'
    def __call__(self,residual,idx):
        sq=F.linear(residual,self.w).square()
        if self.importance is not None:sq=sq*self.importance[idx]
        return sq.mean()

@torch.no_grad()
def select(keys,pool):
    """Each matched site may use only its own key and eight candidate keys."""
    best=torch.full_like(pool[:,:,0],-1)
    for t,v in enumerate(keys):
        x=F.normalize(v.flatten(1).float(),dim=-1)
        for a in range(0,len(x),512):
            z=pool[t,a:a+512];idx=z[:,0]>=0
            if not idx.any():continue
            subset=z[idx]
            sim=(x[a:a+512][idx,None]*x[subset]).sum(-1)
            best[t,a:a+512][idx]=subset.gather(1,sim.argmax(-1,keepdim=True))[:,0]
    assert ((best[:,:,None]==pool).any(-1)).all()
    return best

def scores(parent,dst):
    from routing_neighbors import summarize
    base=np.load(parent/'actual.npz')
    with np.load(parent/'matches.npz') as q:
        valid=q['valid']
    losses={}
    for folder in (parent,dst):
        for f in folder.glob('*.npz'):
            if f.name=='matches.npz':continue
            with np.load(f) as d:
                for k in ('low','fresh','targets','sources','positions'):
                    assert np.array_equal(d[k],base[k]),f
                if f.stem in losses:
                    np.testing.assert_allclose(losses[f.stem],d['loss'],rtol=1e-5,atol=2e-5)
                losses[f.stem]=d['loss'].copy()
    rng=np.random.default_rng(6710);n=valid.shape[1]
    dist=rng.multinomial(n,np.ones(n)/n,size=2000).astype('float64')
    out=[]
    for g,mask in [('all',valid),('tail',valid & base['low']),('first',valid & base['low'] & base['fresh'])]:
        q=dist@mask.sum(0).astype(float)
        for kind in ('score61','score62','effect61','effect62','router'):
            for ref in ('actual','random','gate','hidden','sae61','sae62','score61','score62','router'):
                if kind==ref:continue
                a,b=losses[kind],losses[ref]
                delta=a-b
                boot=(dist@(delta*mask).sum(0))/q
                lo,hi=np.quantile(boot,[.025,.975])
                out.append(dict(group=g,matched=int(mask.sum()),model=kind,vs=ref,nll=a[mask].mean(),
                                delta=delta[mask].mean(),lo=lo,hi=hi))
    dump(dst/'scores.csv',out)

def run(tag):
    parent=ROOT/'a4_groups';base=verify(parent)
    old=json.load(open(parent/'sae61/config.json'))
    folder=Path(base['parent'])
    assert sha(folder/'final.pt')==base['weights']
    for f in ('routing_neighbors.py','grouped_layers.py','fair_layers.py','study.py','topk_sae.py'):
        assert sha(HERE/f)==sha(parent/f)
    dst=ROOT/tag;dst.mkdir()
    for f in ('routing_neighbors.py','grouped_layers.py','fair_layers.py','study.py','topk_sae.py','sae_fit.py','functional_sae.py'):
        shutil.copy(HERE/f,dst/f)
    torch.cuda.set_device(0)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=True
    m=restore(folder).requires_grad_(False).eval()
    x=trace(m,np.load(ROOT/'text/train.npy',mmap_mode='r')[:8192])
    digest=fingerprint(x)
    assert digest==old['sha']
    energy=responses(m,x)
    print('verified inputs',digest,energy.shape,float(energy.mean()),flush=True)
    models={}
    for kind in ('score','effect'):
        metric=Metric(m,x,kind,energy)
        for seed in (61,62):
            name=kind+str(seed)
            args=dict(seed=seed,provenance=old['provenance'],metric=metric,**FIT)
            fit(x,dst/('smoke_'+name),smoke=True,**args)
            models[name]=fit(x,dst/name,**args)
            print('trained',name,flush=True)
    del x,energy,metric,args
    torch.cuda.empty_cache()
    docs=np.load(ROOT/'corpus_second/eval.npy')
    h,g=trace(m,docs,STEPS)
    graph=donors(docs[:,:-1])
    ref=np.load(parent/'matches.npz')
    assert np.array_equal(graph,ref['pool'])
    assert sha(ROOT/'corpus_second/manifest.json')==json.load(open(parent/'selection.json'))['eval_hash']
    pool=torch.from_numpy(graph).long().cuda()
    np.testing.assert_array_equal(select(h,pool).cpu().numpy(),ref['hidden'])
    np.testing.assert_array_equal(select(g,pool).cpu().numpy(),ref['gate'])
    choice={'router':select(F.linear(h,centered_router(m)),pool)}
    stats={}
    for name,net in models.items():
        stats[name]=check(net,h.flatten(0,1))[0]
        choice[name]=select((dense_codes(net,b) for b in h),pool)
    save(dst/'selection.json',stats)
    np.savez_compressed(dst/'matches.npz',valid=ref['valid'],pool=graph,**{k:v.cpu().numpy()for k,v in choice.items()})
    print('fixed candidate sets',stats,flush=True)
    evaluate(m,docs,h,g,choice,dst)
    scores(parent,dst)
    seal(dst,dict(hook=base['hook'],checkpoint=base['weights'],parent=sha(parent/'manifest.json'),
                  training_states=digest,analysis='A5 frozen model transfer'))
if __name__=='__main__':run(sys.argv[1])
