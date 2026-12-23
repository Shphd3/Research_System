from core22 import *
from runner21 import save,readset,J
from slot21 import mixes
from stat22 import stats
from tasks import T
import gc
levels=(1,2,4,8,16,32)
def gate():
    out=[]
    items=readset('binding')
    binding=[r for r in items if r['task']=='bind']
    assert len(binding)==1024
    for i,row in enumerate(binding):
        for toggle in [8,4]:
            alt=binding[i^toggle]
            a,b=enc(row['stem']),enc(alt['stem'])
            assert sorted(a)==sorted(b) and a[-3:]==b[-3:] and row['a']==alt['b']
    for arm,step in [('base',61036),('full',6000),('full',3000)]:
        a=np.load(J/f'p0_{arm}_{step:06}_binding_plain_hold.npz')
        assert [r['task'] for r in items]==list(a['g'])
        m=(a['lp'][:,0]-a['lp'][:,1]).reshape(16,4,2,2,2,2,4)
        for i,k in enumerate(['copy','box','direct','bind']):
            d=m[...,i]>0
            for tag,z in [('single',d),('swap_owner',d.all(2)),('swap_color',d.all(3))]:
                if k==1 and tag=='swap_owner':continue
                out.append(dict(model=arm,step=step,task=k,gate=tag,nobs=z.size,hits=z.sum(),**stats(z.reshape(16,-1).mean(1))))
    csvout('depth_gate',out)
def raw(p,t):
    n=p.n
    if t==0:return n.kn0(n.attn0_wk(p.u[t]).view(len(p.x),p.t,4,128).transpose(1,2))
    j=(t-1)//3
    return n.kn_b[j](n.body_wk[j](p.u[t]).view(len(p.x),p.t,4,128).transpose(1,2))
def getset(n,f,arm,step):
    data=[enc(r['text']) for r in rows('base')]
    mats=collections.defaultdict(list)
    for i in range(0,len(data),128):
        a=data[i:i+128];l=max(map(len,a));l+=l%2
        x=gpu([z+[50256]*(l-len(z)) for z in a]);p=Replay(n,x)
        if not i:guard(n,f,p,gpu([len(z)//2 for z in a]))
        m=torch.arange(l,device='cuda')[None,:]<gpu(list(map(len,a)))[:,None]
        for t in (1,2,4,5,7,8):
            y=raw(p,t);assert (rot(p,y)-p.mem[t][0]).abs().max()<1e-4
            mats[t].append(y.transpose(1,2)[m])
        del p
    maps={};out=[]
    for a in (1,4,7):
        x,y=[torch.cat(mats[t]).transpose(0,1) for t in (a,a+1)]
        U,s=basis(x);V,w=basis(y)
        for k in levels:
            u,v=U[:,:,:k],V[:,:,:k]
            m,d,vt=torch.linalg.svd(u.transpose(1,2).double()@v.double())
            if k==8:
                left=u@m.float();right=v@vt.transpose(1,2).float()
                assert (left.transpose(1,2)@right-torch.diag_embed(d.float())).abs().max()<1e-4
                maps[a]=(u,left,right,torch.linalg.qr(torch.randn(4,128,8,device='cuda')).Q)
            for h in range(4):
                out.append(dict(step=step,stage=a,k=k,head=h,first=float(s[h,:k].sum()),second=float(w[h,:k].sum()),overlap=float(d[h].square().mean())))
    csvout('spectra'+str(step),out)
    torch.save(maps,W/f'depthmap{step}.pt')
    return maps
def semantic(p,arm):
    for i in p.v:
        x=raw(p,i)
        assert (rot(p,x)-p.mem[i][0]).abs().max()<1e-4
        yield 'K'+str(i),x.transpose(1,2).flatten(2)
        yield 'V'+str(i),p.v[i].transpose(1,2).flatten(2)
        yield 'F'+str(i),p.mem[i][1].transpose(1,2).flatten(2)
        yield 'X'+str(i),p.true if i==9 else p.snap[i+1][0]
        if i:yield 'N'+str(i),mixes(p,i)[0]['no0'].transpose(1,2).flatten(2)
def prepwords():
    ids=np.load(W/'pages.npy')[:,:128]
    c=np.bincount(ids[:256].flatten(),minlength=50257)
    vocab=[int(i) for i in np.argsort(-c,kind='stable') if T.decode([int(i)]).strip().isalpha()][:128]
    y=np.full(50257,-1);y[vocab]=np.arange(128)
    mask=np.arange(128)[None]>0;target=y[ids];prior=y[np.roll(ids,1,axis=1)]
    ds=[np.where(mask,v,-1) for v in (target,prior)]
    np.savez(W/'lex_ids.npz',vocab=vocab,now=ds[0],past=ds[1])
    return ds
def wordmetric(acts,ds,arm,step):
    out=[];values={}
    for g,y in zip(('token','prev'),ds):
        mask=y>=0
        iy=gpu(y[mask]);nt=mask[:256].sum();lens=gpu(mask[256:].sum(1))
        iid=gpu(np.repeat(np.arange(256),mask[256:].sum(1)))
        gold=F.one_hot(iy[:nt],128).float()
        for k,v in acts.items():
            xs=torch.cat(v);a=xs[torch.as_tensor(mask,device='cuda')]
            x=a[:nt];tx=a[nt:];x0=x.mean(0);x=x-x0
            M=x.T@x
            coef=torch.linalg.solve(M+.001*torch.trace(M)*torch.eye(len(M),device='cuda'),x.T@gold)
            pred=((tx-x0)@coef+gold.mean(0)).argmax(1)
            hit=(pred==iy[nt:]);correct=np.bincount(iid.cpu().numpy(),weights=hit.cpu().numpy(),minlength=256)
            per=correct/lens.cpu().numpy()
            assert np.isfinite(per).all()
            out.append(dict(arm=arm,step=step,task=g,object=k,nfit=nt,ntest=len(pred),micro=float(hit.float().mean()),**stats(per)))
            values[g+k]=per
            del xs
    csvout('identity'+str(step),out);save(W/f'identity{step}.npz',values)
def bindprobe(n,f,step):
    items=[r for r in readset('binding') if r['task']=='bind']
    vals=collections.defaultdict(list);target=[]
    for i in range(0,len(items),128):
        rows0=items[i:i+128]
        xx=[enc(z['stem']) for z in rows0];width=max(map(len,xx));width+=width%2
        b=gpu([x+[50256]*(width-len(x)) for x in xx]);p=Replay(n,b)
        ii=gpu(range(len(b)));jj=gpu([len(x)-1 for x in xx])
        for k,z in semantic(p,''):vals[k].append(z[ii,jj].cpu().numpy())
        for z in rows0:
            target.append(int(z['a']==items[z['fam']*16]['a']))
        del p
    # Binary correct box class within color pair. Four folds, unseen names and balanced boxes and question slots.
    y=np.array(target);folds=(np.arange(1024)//64)%4;out=[]
    assert y.reshape(64,16).sum(1).min()==8
    for k,v in vals.items():
        h=torch.as_tensor(np.concatenate(v),device='cuda');sc=np.zeros(1024)
        for j in range(4):
            te=folds==j;tr=~te;xx=h[tr];mu=xx.mean(0);xx=xx-mu
            m=xx.T@xx;w=torch.linalg.solve(m+.001*torch.trace(m)*torch.eye(len(m),device='cuda'),xx.T@gpu(2*y[tr]-1).float())
            sc[te]=((h[te]-mu)@w).cpu().numpy()
        out.append(dict(step=step,obj=k,**stats(((sc>0)==y).reshape(16,-1).mean(1))))
    csvout('relation'+str(step),out)
def changes(p,maps,rng,u):
    # All changed states are presented to one reader. Its own K, F and Q still exist.
    for a in (1,4,7):
        b,t=a+1,a+2;k,ff=p.mem[t];ka,fa=p.mem[a];kb,fb=p.mem[b]
        v,le,ri,r=maps[a];k0=raw(p,a);k1=raw(p,b);d=k1-k0
        par=pj(d,v);rand=pj(d,r)
        assert (rot(p,k0+par)+rot(p,k1-par)-ka-kb).abs().max()<1e-4
        l=par.norm(dim=-1,keepdim=True);s=rand.norm(dim=-1,keepdim=True);g=torch.minimum(l,s)
        for key22,z in [('X',k0@le),('Y',k1@ri),('W',d.square().sum(-1)),('P',par.square().sum(-1))]:
            u[str(a)+key22].append(z.cpu().numpy())
        va,vb=p.v[a],p.v[b];gate=p.g[b]
        only=fa+gate*(vb-fa);rw=fb-gate*(vb-fa);swap=fb+gate*(va-vb)
        assert (only+rw-fb-fa).abs().max()<1e-4
        for name,kk,f in [('A',ka,ff),('D',kb,ff),('B',rot(p,k0+par),ff),('C',rot(p,k1-par),ff),('R',rot(p,k0+rand),ff),
                ('BM',rot(p,k0+par*g/l.clamp_min(1e-9)),ff),('RM',rot(p,k0+rand*g/s.clamp_min(1e-9)),ff),
                ('Fa',k,fa),('Fb',k,fb),('KFa',ka,fa),('KFb',kb,fb),('insert',k,only),('rw',k,rw),('swap',k,swap),
                ('bIns',kb,only),('bSwap',kb,swap),('bRw',kb,rw),('bOld',kb,fa)]:
            yield t,str(a)+name,kk,f
def run(arm,step):
    setup(122322)
    n,f=load(arm,step);full=arm=='full'
    if full:maps=getset(n,f,arm,step)
    bindprobe(n,f,step)
    ds=prepwords();act=collections.defaultdict(list);z=collections.defaultdict(list);u=collections.defaultdict(list)
    starttime=time.monotonic()
    for i,b in enumerate(gpu(np.load(W/'pages.npy')).split(32)):
        p=Replay(n,b[:,:128]);y=b[:,-32:]
        if not i:guard(n,f,p,gpu([96]*len(b)))
        def rec(name,h):
            loss=-n.head(n.nf(h[:,-32:])).log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
            z[name].append(loss.cpu().numpy())
        rec('E',p.true)
        for name,arr in semantic(p,arm):act[name].append(arr.contiguous().clone())
        for t in sorted(n.ref_set):
            vv=mixes(p,t)[0]['no0']
            rec('no0_'+str(t),p.suffix({t:(p.mem[t][0],vv)}))
        if full:
            for t,name,kk,vv in changes(p,maps,None,u):rec(name,p.suffix({t:(kk,vv)}))
        del p
        if i%3==0:print('depth',arm,step,i,'sec',time.monotonic()-starttime,'gpu',torch.cuda.max_memory_allocated(),flush=True)
    save(W/f'depth{step}.npz',{k:np.concatenate(a) for k,a in z.items()})
    if u:save(W/f'coeff{step}.npz',{k:np.concatenate(a) for k,a in u.items()})
    wordmetric(act,ds,arm,step);print('finished',arm,step,time.monotonic()-starttime,flush=True)
if __name__=='__main__':
    gate();init()
    for step in map(int,sys.argv[1:]):
        run('base' if step==61036 else 'full',step);gc.collect();torch.cuda.empty_cache()
