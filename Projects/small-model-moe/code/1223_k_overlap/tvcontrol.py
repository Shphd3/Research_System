from query import *
@torch.no_grad()
def one(n,f,ids,dirs,first):
    x=gpu(ids[:,:-1]); y=gpu(ids[:,-32:])
    p=Panel(n,x)
    if first:validate(n,f,p)
    def loss(z):
        return -n.head(n.nf(z[:,-32:])).log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
    ref=loss(p.true)
    results={'ref':npy(ref)}
    for t in range(1,10):
        q=p.q[t]; k,fu=p.mem[t]; mask=p.m[t][-32:]
        v=torch.cat((p.write[0][1],fu),-1)
        raw=q[:,:,-32:]
        a=att(raw,k,mask)
        def tv(z):
            return .5*(att(z,k,mask)-a).abs().sum(-1)
        basis=[dirs[tag+str(READ[t])] for tag in ('hi','lo')]
        lens=[prefix_norm(k@b)[:,:,-32:] for b in basis]
        dq=[project(raw,b)*(torch.minimum(*lens)/le.clamp_min(1e-12)).repeat_interleave(2,1)[...,None] for b,le in zip(basis,lens)]
        tv0=[tv(raw-u) for u in dq]
        target=torch.minimum(*tv0)
        for tag,u,v0 in zip(('hi','lo'),dq,tv0):
            left=torch.zeros_like(target);right=torch.ones_like(target)
            for i in range(20):
                a0=(left+right)/2
                below=tv(raw-u*a0[...,None])<target
                left=torch.where(below,a0,left);right=torch.where(below,right,a0)
            factor=torch.where(v0==target,torch.ones_like(target),(left+right)*.5)
            new=q.clone()
            new[:,:,-32:]=raw-u*factor[...,None]
            val=tv(new[:,:,-32:])
            err=(val-target).abs().flatten(1).max(1).values
            assert err.max().item()<3e-5,err
            p.forced=native_sdpa(new,k,v,p.m[t])
            delta=loss(p.rerun(('probe',t,t,'')))-ref
            for key,val in [('delta',delta),('tv',val.mean(1)),('err',err),('factor',factor.mean(1))]:
                results[f'{t}_{tag}_{key}']=npy(val)
    return results
if __name__=='__main__':
    init();n,f=net()
    dirs={k:torch.tensor(a,device='cuda',dtype=torch.float32) for k,a in np.load(O/'maps.npz').items()}
    for tag in ['pilot','main','hold']:
        start=time.monotonic()
        ids=data(tag);dest=O/f'{tag}_tv.npz'
        assert not dest.exists()
        pieces=defaultdict(list)
        for i in range(0,len(ids),8):
            res=one(n,f,ids[i:i+8],dirs,i==0)
            for key,v in res.items():pieces[key].append(v)
            if i%64==0:print(tag,i,round(time.monotonic()-start,2),torch.cuda.max_memory_allocated(),flush=True)
            assert torch.cuda.max_memory_allocated()<18*1024**3
        res={k:np.concatenate(v) for k,v in pieces.items()}
        assert all(np.isfinite(a).all() for a in res.values())
        assert np.allclose(res['ref'],np.load(O/f'{tag}_q.npz')['ref'],atol=1e-5)
        print(tag,'max TV error',max(v.max() for k,v in res.items() if k.endswith('_err')),flush=True)
        np.savez(dest,**res)
