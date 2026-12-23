"""Remove QK contributions at identical row-wise attention TV in one reader at a time."""
from spectrum23 import *
from runner21 import save
from strength21 import install
from edits21 import totalvar,fit_tv
from format21 import dst
import gc
def directions(s):
    z=np.load(Z/f'full{s}.npz')
    def get(a,k):
        return torch.as_tensor(np.stack([z[f'{a}_{h}_{k}'] for h in range(4)]),device='cuda',dtype=torch.float32)
    res={}
    for a in STAGES:
        pr=get(a,'proj').transpose(0,1)
        print('rank',a,pr.diagonal(dim1=-2,dim2=-1).sum(-1).round().int().tolist())
        res[a]=get(a,'my'),pr
    return res
def apply(p,t,mem,delta):
    p.delta=delta
    r=p.editall({t:mem})
    del p.delta
    return r
def compute(p,a,ds,trg,allrow,check):
    b=a+1;k,f=p.mem[b]
    values=rep(torch.cat([p.v[0],f],-1))
    my,P=ds[a];pre=raw(p,b);center=pre-my[None,:,None,:]
    parts=rot(p,center.unsqueeze(0)@P[:,None,:,:,:])
    # shape group,batch,kvhead,pos,dim
    recon=(parts[:4].sum(0)+rot(p,my[None,:,None,:])-k).abs().max()
    assert recon<1.e-4
    for t in (b,b+1):
        q=p.q[t]; mask=p.m[t]
        base=p.true if t==b else p.suffix({t:(k,f)})
        yield f'{t}_ref',base,None
        sc=q@rep(k).transpose(-2,-1)/math.sqrt(128)
        prob=sc.masked_fill(~mask,-torch.inf).softmax(-1)
        eff=[(q@rep(part).transpose(-2,-1)/math.sqrt(128)).masked_fill(~trg,0) for part in parts]
        full=torch.stack([totalvar(prob,(sc-d).masked_fill(~mask,-torch.inf).softmax(-1)) for d in eff])
        goal=full.amin(0)
        if check:
            sham=apply(p,t,(k,f),torch.zeros_like(prob@values))
            err=(sham-base).abs().max()
            native=native_sdpa(q,k,torch.cat((p.v[0],f),-1),mask)
            readerr=(prob@values-native).abs().max()
            assert max(err,readerr)<1.e-4
            print('reader',t,'sham/read/recon',float(err),float(readerr),float(recon))
        valid=allrow.expand_as(goal)
        for j,tag in enumerate(GROUPS):
            alt,alpha=fit_tv(sc,eff[j],mask,prob,goal)
            diff=alt-prob;tv=totalvar(prob,alt)
            delta=diff@values
            dev=(tv-goal).abs().max()
            assert dev<3.e-5 and not (delta[~valid]!=0).any()
            if check:
                assert alt.masked_select(~mask).abs().max()==0 and (alt.sum(-1)-1).abs().max()<1.e-5
                assert ((alt@values)-(prob@values)-delta).abs().max()<1.e-4
            sel=valid
            cols=[full[j][sel],tv[sel],delta[...,:128].norm(dim=-1)[sel],delta[...,128:].norm(dim=-1)[sel],(goal[sel]>1.e-7).float(),alpha[sel]]
            diag=torch.stack([v.double().sum() for v in cols]+[sel.sum().double(),dev.double()]).cpu().numpy()
            yield f'{t}_{tag}',apply(p,t,(k,f),delta),diag
        del eff,full
def compare(s,mode,buf):
    if mode=='plain':ref=np.load(W/f'question{s}.npz')
    elif mode=='web':ref=np.load(W/f'depth{s}.npz')
    else:ref=np.load(dst(s,'fill','gate'))
    for a in STAGES:
        for t in (a+1,a+2):
            y=buf[f'{t}_ref']
            if mode=='fill' and t==a+2:continue
            key=('ref' if mode=='fill' else 'E') if t==a+1 else str(a)+'KFb'
            org=ref[key]
            assert y.shape==org.shape,(y.shape,org.shape)
            dif=np.abs(org-y);print('vs archive',s,mode,t,dif.max(),dif.mean(),flush=True)
            assert dif.max()<1e-4
def run(n,fn,s,mode,ds):
    dest=Z/f'read{s}_{mode}.npz'
    if dest.exists():
        compare(s,mode,np.load(dest));return
    begin=time.monotonic();qmode=mode!='web'
    buf={};diags=collections.defaultdict(list)
    if qmode:
        task=Variant(mode);loader=task.batches();seen=np.zeros(len(task.r),'i')
    else:loader=gpu(pages()).split(32)
    for i,b in enumerate(loader):
        if qmode:
            x=b.x;ends=b.end
            seen[b.idx]+=1
            r=torch.arange(x.shape[-1],device='cuda')[None,:]
            ln=gpu([len(task.r[v][0]) for v in b.idx])
            active=((r>=b.stem[:,None])&(r<ln[:,None]))[:,None,:]
            target=active[...,None]&(r<b.stem[:,None])[:,None,None,:]
        else:
            x=b[:,:-1];ends=gpu([95]*len(b))
            active=torch.ones(len(b),1,128,device='cuda',dtype=torch.bool)
            target=active[...,None]
        p=Replay(n,x)
        if i==0:guard(n,fn,p,ends)
        for a in STAGES:
            for name,h,diag in compute(p,a,ds,target,active,i==0):
                if qmode:
                    if name not in buf:buf[name]=task.empty()
                    np.add.at(buf[name],b.targets,b.score(n,h))
                else:
                    loss=-n.head(n.nf(h[:,-32:])).log_softmax(-1).gather(-1,b[:,-32:,None]).squeeze(-1)
                    buf.setdefault(name,[]).append(loss.cpu().numpy())
                if diag is not None:diags[name].append(diag)
                del h
        del p
        if i%4==0:print(mode,i,round(time.monotonic()-begin,2),torch.cuda.max_memory_allocated()/1.e9,flush=True)
    if qmode:
        assert np.all(seen==1)
        buf={k:v.reshape(-1,2) for k,v in buf.items()};buf.update(task.meta())
    else:buf={k:np.concatenate(v) for k,v in buf.items()}
    assert len(diags)==30
    buf.update({'diag_'+key:np.stack(x) for key,x in diags.items()})
    save(Z/f'check{s}_{mode}.npz',buf)
    compare(s,mode,buf)
    (Z/f'check{s}_{mode}.npz').rename(dest)
    print('COMPLETE',s,mode,time.monotonic()-begin,flush=True)
if __name__=='__main__':
    init();install()
    for s in (6000,3000):
        setup(122323);n,fn=load('full',s);ds=directions(s)
        for mode in ('web','plain','fill'):run(n,fn,s,mode,ds)
        del n,fn,ds;gc.collect();torch.cuda.empty_cache()
