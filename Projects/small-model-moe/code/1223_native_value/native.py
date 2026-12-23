"""H22 follow-up. Single-reader value interventions, native K, no cache slot edits."""
from core22 import Replay,gpu,init,setup,load,guard,torch,F,np,os,Path,W,time,collections
import gc
out=Path(os.environ['NV_RAW'])
def close(a,b,name):
    x=float((a-b).abs().max()) if torch.is_tensor(a) else float(np.max(np.abs(a-b)))
    assert x<1e-4,(name,x)
    return x
def run(step):
    path=out/f'native{step}.npz'
    assert not path.exists()
    start=time.monotonic()
    n,ref=load('full',step)
    ids=np.load(W/'pages.npy')
    assert ids.shape==(512,129) and len(np.unique(ids,axis=0))==512
    with np.load(W/f'depth{step}.npz') as src:
        base=src['E']
        old={k:src[k][:32] for k in src.files if k[1:] in ['Fb','swap','insert']}
    with np.load(W/f'match{step}.npz') as src:
        old.update({k:src[k][:32] for k in src.files if k[1:] in ['hist','value']})
    results=collections.defaultdict(list)
    errs=collections.defaultdict(float)
    def check(k,x,y): errs[k]=max(errs[k],close(x,y,k))
    for i,u in enumerate(gpu(ids).split(32)):
        p=Replay(n,u[:,:128])
        if i==0:guard(n,ref,p,gpu([96]*len(u)))
        def score(h):
            logits=n.head(n.nf(h[:,-32:])).log_softmax(-1)
            return -logits.gather(2,u[:,97:,None]).squeeze(-1).cpu().numpy()
        l0=score(p.true)
        check('native_E22',l0,base[32*i:32*i+len(u)])
        results['base'].append(l0)
        for b in [2,5,8]:
            a=b-1;k,fb=p.mem[b];fa=p.mem[a][1];g=p.g[b]
            va,vb=p.v[a],p.v[b]
            # Same arithmetic as E22. Only the attention input changes.
            x=fa+g*(vb-fa)
            y=fb+g*(va-vb)
            dx=x-fb;dy=g*(va-vb)
            nx=dx.norm(dim=-1,keepdim=True);ny=dy.norm(dim=-1,keepdim=True)
            m=torch.minimum(nx,ny)
            mx=dx*(m/nx.clamp_min(1e-9));my=dy*(m/ny.clamp_min(1e-9))
            check('match',mx.norm(dim=-1),my.norm(dim=-1))
            pairs=dict(insert=x,swap=y,hist=fb+mx,value=fb+my)
            if i==0:
                check('identity'+str(b),p.suffix({b:(k,fb)}),p.true)
                def coef(t):return n.slot_gates[t-1](p.u[t]).unflatten(-1,(4,t+1)).softmax(-1).transpose(1,2)
                prior,current=coef(a),coef(b)
                check('old-proportions',x,sum((1-g)*prior[...,j:j+1]*p.v[j] for j in range(b))+g*vb)
                check('new-value',y,sum(current[...,j:j+1]*p.v[min(j,a)] for j in range(b+1)))
                # Reproduce historic reader t=b+1 on exactly the first matched batch.
                for label,z in dict(Fb=fb,**pairs).items():
                    q=score(p.suffix({b+1:(p.mem[b+1][0],z)}))
                    check('prior_'+label,q,old[str(a)+label])
            for label,z in pairs.items():
                results[str(b)+label].append(score(p.suffix({b:(k,z)})))
        del p
        if i==0: print('PASS pilot',step,dict(errs),flush=True)
        if i%4==0 or i==15:print('batch',step,i+1,'sec',round(time.monotonic()-start,1),'peakGB',torch.cuda.max_memory_allocated()/1e9,flush=True)
    result={k:np.concatenate(v) for k,v in results.items()}
    assert len(result)==13 and all(v.shape==(512,32) and np.isfinite(v).all() for v in result.values())
    np.savez(path,**result)
    print('PASS full',step,dict(errs),flush=True)
if __name__=='__main__':
    init();setup(122322)
    for s in (6000,3000):
        if (out/f'native{s}.npz').exists():continue
        run(s);gc.collect();torch.cuda.empty_cache()
