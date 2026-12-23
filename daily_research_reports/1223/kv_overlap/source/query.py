"""Causal, matched-key intervention for V7. One reader is changed per replay."""
from extract import *
from collections import defaultdict
import textwrap
def init():
    body=textwrap.dedent(inspect.getsource(Panel.run))
    line="    if not plan:"
    key="        y=(native_sdpa if t else softcap_sdpa)(q,kk,v,self.m[t])"
    assert body.count(key)==1
    body=body.replace(key,key+"""
        if kind=='probe' and t==reader:
            y=self.forced""")
    ctx=Panel.run.__globals__.copy()
    exec(body,ctx)
    Panel.rerun=ctx['run']
def prefix_norm(x):
    d=torch.arange(1,1+x.shape[-2],device=x.device,dtype=x.dtype)
    m=torch.ones((len(d),len(d)),device=x.device,dtype=x.dtype).tril()
    ss=(m@x.square()).sum(-1)-(m@x).square().sum(-1)/d
    return ss.clamp_min(0).sqrt()
def project(q,b):
    g=b.repeat_interleave(2,0)
    return (q@g)@g.transpose(-1,-2)
def att(q,k,m):
    s=(q@rep(k).transpose(-1,-2))/math.sqrt(q.size(-1))
    return s.masked_fill(~m,-torch.inf).softmax(-1)
def qratio(q,v):return (v.square().sum(-1)/q.square().sum(-1).clamp_min(1e-15)).mean(1)
@torch.no_grad()
def batch(n,f,ids,dirs,first):
    x=gpu(ids[:,:-1]);y=gpu(ids[:,-32:])
    p=Panel(n,x)
    if first:validate(n,f,p)
    def lp(z):return n.head(n.nf(z[:,-32:])).log_softmax(-1)
    def val(a):return -a.gather(-1,y[...,None]).squeeze(-1)
    base=lp(p.true);ref=val(base); bp=base.exp()
    out={'ref':npy(ref),'y':npy(y).astype(int)}
    if first:
        for t in [1,2,3,4,7,9]:
            k,fus=p.mem[t]
            p.forced=native_sdpa(p.q[t],k,torch.cat([p.write[0][1],fus],-1),p.m[t])
            e=(p.rerun(('probe',t,t,''))-p.true).abs().max().item()
            assert e<1e-4,e
        print('sham passed',flush=True)
    normerr=0
    for t in range(1,10):
        src=READ[t];q=p.q[t];k,fu=p.mem[t];mm=p.m[t]
        assert torch.equal(mm,torch.ones_like(mm).tril())
        v=torch.cat((p.write[0][1],fu),-1)
        a=att(q[:,:,-32:],k,mm[-32:])
        for pair in ([('hi','lo'),('pc','rnd')] if t in [2,3] else [('hi','lo')]):
            bv=[dirs[f'{tag}{src}'][:,:,:4] for tag in pair]
            lengths=[prefix_norm(k@b) for b in bv]
            target=torch.minimum(*lengths)
            for tag,b,length in zip(pair,bv,lengths):
                alpha=(target/length.clamp_min(1e-12))
                normerr=max(normerr,(alpha*length-target)[:,:,-32:].abs().max().item())
                dq=project(q,b)
                newq=q-alpha.repeat_interleave(2,dim=1)[...,None]*dq
                newq[:,:,:-32]=q[:,:,:-32]
                newa=att(newq[:,:,-32:],k,mm[-32:])
                tv=.5*(newa-a).abs().sum(-1).mean(1)
                p.forced=native_sdpa(newq,k,v,mm)
                if first:
                    # For the first scored query materialize the equivalent K change only on visible keys.
                    j=x.size(1)-32
                    rem=(k[:,:,:j+1]@b)@b.transpose(-1,-2)
                    km=k[:,:,:j+1]-alpha[:,:,j,None,None]*rem
                    w=att(q[:,:,j:j+1],km,mm[j:j+1,:j+1])
                    assert (newa[:,:,0:1,:j+1]-w).abs().max().item()<2e-5
                    check=(rem-rem.mean(2,keepdim=True)).square().sum((-1,-2)).sqrt()*alpha[:,:,j]
                    torch.testing.assert_close(check,target[:,:,j],rtol=.0001,atol=.0001)
                log=lp(p.rerun(('probe',t,t,'')))
                for name,value in [('q',qratio(q,dq)[:,-32:]),('tv',tv),('kl',(bp*(base-log)).sum(-1)),('delta',val(log)-ref),('scale',alpha[:,:,-32:].mean(1))]:
                    out[f'{t}_{tag}_{name}']=npy(value)
    assert normerr<1e-4,normerr
    out['err']=np.full(len(x),normerr)
    return out
@torch.no_grad()
def run():
    init();n,f=net()
    dirs={k:torch.tensor(a,device='cuda',dtype=torch.float32) for k,a in np.load(O/'maps.npz').items()}
    for tag in ['pilot','main','hold']:
        start=time.monotonic()
        ids=data(tag); dest=O/(tag+'_q.npz')
        assert not dest.exists()
        pieces=defaultdict(list)
        for i in range(0,len(ids),8):
            z=batch(n,f,ids[i:i+8],dirs,i==0)
            for key,value in z.items():pieces[key].append(value)
            if i%64==0:print(tag,i,'sec',round(time.monotonic()-start,2),'peak',torch.cuda.max_memory_allocated(),flush=True)
            assert torch.cuda.max_memory_allocated()<18*1024**3
        res={k:np.concatenate(z) for k,z in pieces.items()}
        assert all(np.isfinite(a).all() for a in res.values())
        raw=np.load(S/(tag+'_raw.npz'))
        assert np.array_equal(raw['y'],res['y'])
        err=np.abs(raw['ref']-res['ref']).mean()
        print('reference',tag,'mean error',err,'max matched error',res['err'].max(),flush=True)
        assert err<1e-4
        np.savez(dest,**res)
if __name__=='__main__':run()
