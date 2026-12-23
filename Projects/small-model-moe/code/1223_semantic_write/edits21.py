"""One reader, true suffix. Direction edits have no effect on unselected queries."""
from runner21 import *
from extract21 import maps
import inspect,textwrap,math
from probe import rep
from statcommon import panel,margin
def extend():
    code=textwrap.dedent(inspect.getsource(Replay.suffix))
    line='        y=(native_sdpa if t else softcap_sdpa)(q,kk,values,self.m[t])'
    assert code.count(line)==1
    code=code.replace(line,line+'''
        if t==start and self.edit is not None:
            row,delta=self.edit
            assert delta.shape==(len(x),8,256)
            y=y.clone()
            y.transpose(1,2)[torch.arange(len(x),device=x.device),row]+=delta''')
    ctx=dict(Replay.suffix.__globals__);exec(code,ctx)
    Replay.edited=ctx['suffix']
def matproj(z,u):return (z@u)@u.transpose(-1,-2)
def pct(x):return x.detach().cpu().numpy()
def soft(sc,mask):return sc.masked_fill(~mask,-torch.inf).softmax(-1)
def totalvar(p,q):return .5*(p-q).abs().sum(-1)
def norm(x):return x.norm(dim=-1)
def fit_tv(sc,ds,mask,a,goal):
    # e(alpha)=TV(softmax(s-alpha*d),a). Tail sets of d have monotone mass.
    lo=torch.zeros_like(goal);hi=torch.ones_like(goal)
    for i in range(24):
        mid=(lo+hi)*.5
        b=soft(sc-mid[...,None]*ds,mask)
        lt=totalvar(a,b)<goal
        lo=torch.where(lt,mid,lo);hi=torch.where(lt,hi,mid)
    alpha=(lo+hi)*.5
    b=soft(sc-alpha[...,None]*ds,mask)
    return b,alpha
def onlyrow(p,b,t,diff):
    p.edit=(b.end,diff)
    y=p.edited({t:p.mem[t]})
    p.edit=None
    return y
def prepare(p,b,t):
    q=p.q[t].transpose(1,2)[b.ii,b.end][:,:,None,:]
    K,F=p.mem[t]; V=rep(torch.cat([p.v[0],F],-1)); K=rep(K)
    stem=torch.arange(p.t,device='cuda')[None,None,:]<b.stem[:,None,None]
    mask=torch.arange(p.t,device='cuda')[None,None,:]<=b.end[:,None,None]
    sc=(q@K.transpose(-1,-2)).squeeze(-2)/math.sqrt(128)
    a=soft(sc,mask)
    return q,K,V,stem,mask,sc,a
def h2(p,b,t,basis,guard,extra):
    q,k,V,stem,mask,sc,a=prepare(p,b,t)
    ds={};alt={};part={}
    for tag in ('hi','lo','rnd','prj'):
        u=basis[f'{tag}{t}'].repeat_interleave(2,0)
        qp=matproj(q,u)
        d=(qp@k.transpose(-1,-2)).squeeze(-2)/math.sqrt(128)
        ds[tag]=d*stem
        alt[tag]=soft(sc-d*stem,mask)
        part[tag]=(qp.square().sum((-2,-1))/q.square().sum((-2,-1)).clamp_min(1e-12))
        if guard:
            score=(q@matproj(k,u).transpose(-1,-2)).squeeze(-2)/math.sqrt(128)
            assert (score-d).abs().max().item()<0.00005
    tv=torch.stack([totalvar(a,alt[k]) for k in ds])
    goal=tv.amin(0).clamp(max=.05)
    read=(a[:,:,None,:]@V).squeeze(-2)
    if guard:
        y=probe.native_sdpa(p.q[t],p.mem[t][0],torch.cat([p.v[0],p.mem[t][1]],-1),p.m[t])
        sd=norm(y.transpose(1,2)[b.ii,b.end]-read)/(norm(read)+1e-6)
        assert sd.max().item()<1e-4,sd.max().item()
        assert (onlyrow(p,b,t,torch.zeros_like(read))-p.true).abs().max().item()<1e-4
    pref=f't{t}_'
    yield 'metrics',{'baseline_mass':(a*stem).sum(-1),'target':goal,**{'q2_'+k:r for k,r in part.items()}}
    variants={}
    for idx,tag in enumerate(ds):
        z,alpha=fit_tv(sc,ds[tag],mask,a,goal)
        av=totalvar(a,z)
        assert (av-goal).abs().max().item()<3.e-5,(av-goal).abs().max().item()
        variants[tag]=(z,alpha)
        if extra:variants['off_'+tag]=(alt[tag],torch.ones_like(av))
    if extra:variants['keep_hi']=(soft(sc*(~stem)+ds['hi'],mask),torch.ones_like(goal))
    for tag,(z,alpha) in variants.items():
        assert (z.sum(-1)-1).abs().max().item()<2e-6 and (z*~mask).abs().max().item()==0
        d=((z-a)[:,:,None,:]@V).squeeze(-2)
        m={'tv':totalvar(a,z),'alpha':alpha,'delta_mass':((z-a)*stem).sum(-1),
           'dV':norm(d[...,:128]),'dF':norm(d[...,128:]),'read_rel':norm(d)/norm(read).clamp_min(1e-7)}
        yield pref+tag,onlyrow(p,b,t,d),m
def h3(p,b,basis,guard,extra):
    t=6
    k,f=p.mem[6]; q,kk,vv,st,mask,sc,a=prepare(p,b,t)
    m=st[:,:, :,None]
    def single(tag,k1,f1):
        h=p.suffix({6:(k1,f1)})
        a1=soft((q@rep(k1).transpose(-1,-2)).squeeze(-2)/math.sqrt(128),mask)
        df=rep(f1-f)
        ef=((a1-a)[:,:,None,:]@vv[...,128:]+a1[:,:,None,:]@df).squeeze(-2)
        return tag,h,dict(tv=totalvar(a,a1),delta_mass=((a1-a)*st).sum(-1),dF=norm(ef))
    for j in [4,5]:
        ko,fo=p.mem[j]
        for name,k1,f1 in [('K',ko,f),('F',k,fo),('KF',ko,fo)]:
            tag=f'{name}{j}'
            yield single(tag,k1,f1)
            if extra:
                ks,fs=torch.where(m,k1,k),torch.where(m,f1,f)
                yield single('stem_'+tag,ks,fs)
                if name=='KF':yield single('rest_'+tag,torch.where(m,k,k1),torch.where(m,f,f1))
                a1=soft((q@rep(ks).transpose(-1,-2)).squeeze(-2)/math.sqrt(128),mask)
                y=((a1-a)[:,:,None,:]@vv).squeeze(-2)
                y[...,128:]+=(a1[:,:,None,:]@rep(fs-f)).squeeze(-2)
                yield 'last_'+tag,onlyrow(p,b,6,y),dict(tv=totalvar(a,a1),dF=norm(y[...,128:]))
    k4,f4=p.mem[4];k5,f5=p.mem[5]
    yield single('K4F5',k4,f5)
    yield single('K5F4',k5,f4)
    for u in ['hi','lo','prj','rnd']:
        yield single('back_'+u,k4+matproj(k5-k4,basis[u+'5']),f5)
    d=p.g[5]*(p.v[5]-f4)
    yield single('val5',k5,f4+d)
    yield single('rew5',k5,f5-d)
    if guard:
        assert torch.max(torch.abs(f4+d+(f5-d-f4)-f5)).item()<1e-4
        assert (p.suffix({6:(k,f)})-p.true).abs().max().item()<1.e-4
def runpart(n,f,a,s,task,ty,t,extra=True):
    name=f'{ty}_{key(a,s)}_{t}_{task.d}_{task.mode}'
    dest=J/(name+'.npz')
    if dest.exists():
        print('exists',dest,flush=True);return
    ref=np.load(path(a,s,task.d,task.mode))
    meta=task.meta()
    for k,z in meta.items():assert np.array_equal(ref[k],z)
    base={};metrics={}
    with np.load(maps(a,s)) as planes:
        basis={k:torch.tensor(v,dtype=torch.float32,device='cuda') for k,v in planes.items() if k.startswith(('hi','lo','rnd','prj'))}
    print('start',name,'extra',extra,'nrows',len(task.r),flush=True)
    start=time.monotonic()
    for i,b in enumerate(task.batches()):
        p=Replay(n,b.x)
        if i==0:err=validate(n,f,a,b,f(n,b.x))
        def score(k,x):
            buf=base.setdefault(k,task.empty())
            np.add.at(buf,b.targets,b.score(n,x))
        def log(k,rr):
            for fld,val in rr.items():
                out=metrics.setdefault(k+'_'+fld,np.empty((len(task.r),8),np.float32))
                out[b.idx]=pct(val)
        score('ref',p.true)
        act=h2(p,b,t,basis,i==0,extra) if ty=='h2' else h3(p,b,basis,i==0,extra)
        for pack in act:
            if pack[0]=='metrics':
                log('ref',pack[1]);continue
            tag,v,m=pack
            score(tag,v);log(tag,m)
        del p,b,v,pack
        if i%5==0:print(name,'batch',i,'seconds',round(time.monotonic()-start,2),flush=True)
    for k in base:base[k]=base[k].reshape(-1,2)
    diff=np.abs(base['ref']-ref['lp']).max()
    assert diff<1.e-4,diff
    # Per-question readout measurements use the first scored candidate in each order.
    # Duplicate continuations for the same prefix get no extra statistical weight.
    maprow=np.empty((len(task.ex),2),np.int64)
    maprow[task.ptr[:,1],task.ptr[:,2]]=task.ptr[:,0]
    diagnostics={k:v[maprow[:,0]] for k,v in metrics.items()}
    discrepancies={k:np.abs(v[maprow[:,0]]-v[maprow[:,1]]).max() for k,v in metrics.items()}
    save(J/('aux_'+name+'.npz'),dict(**diagnostics,max_duplicate=max(discrepancies.values()),max_dup_tv=max(v for k,v in discrepancies.items() if k.endswith('tv'))))
    save(dest,dict(**meta,**base,err=err,max_ref=diff,extra=extra))
    print('complete',name,'secs',time.monotonic()-start,'nvariants',len(base),'GB',torch.cuda.max_memory_allocated()/1e9,'maxref',diff,flush=True)
@torch.no_grad()
def main(spec,versions='plain',stages='all',extra='yes'):
    init();extend()
    for a,s in points(spec):
        for d in ('hold','fit'):
            assert path(a,s,'questions',fold=d).is_file()
        n,f=load(a,s)
        for mode in versions.split(','):
            task=Tasks('questions',mode)
            if a=='base' and stages in ('all','A','A2'):
                for t in ([2] if stages=='A2' else [2,1]):runpart(n,f,a,s,task,'h2',t,extra=='yes')
            if a=='full' and stages in ('all','B'):
                runpart(n,f,a,s,task,'h3',6,extra=='yes')
            if a=='full' and stages in ('all','Q5'):
                runpart(n,f,a,s,task,'h2',5,extra=='yes')
        del n,f;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main(*sys.argv[1:])
