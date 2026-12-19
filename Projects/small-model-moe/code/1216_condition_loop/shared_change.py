"""Read a semantic operation from common tables, apply it on a different rare table.
All calibration and targets use independent prefixes. No change to model weights.
"""
from common import *
from measure import OUT,store,verified,immutable
from data import table_keys
from readout import POS
import e13
import pandas as pd
LABELS=['original','reverse','alias','direct','delta','random']
CONDITIONS=['branch','item','joint']
BITS=[8,1,9]
TIMES=[1,3]
ARMS=['Both','Rec','Novel','J']
def sub(ev,seed,engineering):
    z=ev['rare']; n=len(z['x'])
    t=z['table'].reshape(-1,16)
    assert (t[:,0:1]==t).all()
    b=z['branch'][::16]//2
    if engineering:return np.arange(64)
    rng=np.random.default_rng(121631+seed)
    indices=np.concatenate([rng.choice(np.flatnonzero(b==p),16,replace=False) for p in range(4)])
    assert len(np.unique(t[indices,0]))==64
    return (indices[:,None]*16+np.arange(16)).reshape(-1)
def meanbank(m,panel,excluded):
    keys=table_keys({'x':panel['x'][::16]})
    keep=np.array([k not in excluded for k in keys])
    ix=keep.repeat(16)
    keepkeys=set(k for k,v in zip(keys,keep) if v)
    assert keep.sum()==len(keepkeys)
    b,i=[torch.tensor(panel[k][ix]).long() for k in ('branch','obj')]
    hlist=[]
    for batch in torch.tensor(panel['x'][ix]).long().split(128):
        _,hs=m(batch,True)
        hlist.append(torch.stack([hs[t][:,-1] for t in TIMES],1))
    state=torch.cat(hlist).double()
    count=torch.bincount(b*16+i,minlength=128)
    all_mu=torch.zeros(128,*state.shape[1:],dtype=state.dtype)
    all_mu.index_add_(0,b*16+i,state)
    mu=(all_mu/count[:,None,None].clamp(min=1)).reshape(8,16,len(TIMES),-1)
    mask=(count>0).view(8,16)
    assert (mask.sum(0)==6).all() and (mask.sum(1)==12).all()
    assert torch.equal(mask[::2],mask[1::2])
    return mu.sum(1).float()/12,mu.sum(0).float()/6,mask,keepkeys,int((~keep).sum())
def delta_roll(m,hs,loop,last):
    """Block-triangular causal attention. last is batch by alternative by width."""
    h=last
    for t in range(loop,4):
        mod=m.layers()[t]
        u=mod.ln_a(h)
        prefix=mod.ln_a(hs[t][:,:-1])
        q=mod.w_q(u)
        kv=mod.w_k(prefix);vv=mod.w_v(prefix)
        assert m.mask_at(t)[0,0,-1].all()
        s=torch.cat([q@kv.transpose(1,2),(q*mod.w_k(u)).sum(2,keepdim=True)],-1)/math.sqrt(h.shape[-1])
        if t==loop:record=s[:,:,POS]
        a=s.softmax(-1)
        u=h+mod.w_o(a[:,:,:-1]@vv+a[:,:,-1:]*mod.w_v(u))
        h=u+mod.w_2(F.gelu(mod.w_1(mod.ln_m(u))))
    return record,m.head(m.ln_o(h))
def reference(m,hs,loop,last):
    h=hs[loop].clone();h[:,-1]=last
    for t in range(loop,4):
        h=m.layers()[t](h,m.mask_at(t))
    return m.head(m.ln_o(h[:,-1]))
def closer(h,c,correct,other):
    return (h-c[correct,None]).square().sum(-1)<(h-c[other,None]).square().sum(-1)
def trial(m,d,hs,logits,loop,shift,probes,rg,detect):
    h=hs[loop][:,-1]
    b,i,y,r=[d[k] for k in ['branch','obj','y','target']]
    ix=torch.arange(len(b))
    assert ((b^1)==b[ix^8]).all() and torch.equal(i[ix^8],i)
    assert torch.equal(b[ix^1],b) and (i[ix^1]!=i).all()
    assert torch.equal(shift[2][:,i],shift[2][:,i[ix^1]]) and not shift[2][b,i].any()
    v=TIMES.index(loop)
    db=shift[0][b^1,v]-shift[0][b,v]
    di=shift[1][i[ix^1],v]-shift[1][i,v]
    rnd=F.normalize(torch.randn(len(b),16,h.shape[1],generator=rg),dim=-1)
    hs0=[];dn=[]
    for mask,diff in zip(BITS,[db,di,db+di]):
        rand=rnd*diff.norm(dim=-1)[:,None,None]
        assert torch.allclose(rand.norm(dim=-1),diff.norm(dim=-1)[:,None],rtol=1e-5,atol=1e-6)
        w=torch.stack([h,h-diff,h[ix^4],h[ix^mask],h+diff],dim=1)
        hs0.append(torch.cat([w,h[:,None]+rand],dim=1))
        dn.append(diff.norm(dim=-1))
    shapes=(len(h),len(BITS),21)
    wh=torch.cat(hs0,dim=1)
    scores,out=delta_roll(m,hs,loop,wh)
    assert torch.isfinite(out).all()
    vm=out.view(*shapes,-1);ys=vm.argmax(3)
    hits=scores.view(*shapes,-1).argmax(3)
    err=(vm[:,:,0]-logits[:,None]).abs().max().item()
    assert err<1e-4 and torch.equal(ys[:,0,0],logits.argmax(-1)),(err,float((ys[:,0,0]!=logits.argmax(-1)).sum()))
    slow=0
    if detect:
        for j in [4,21+4,42+4,42+3,42+8]:
            ref=reference(m,hs,loop,wh[:,j])
            slow=max(slow,(ref-out[:,j]).abs().max().item())
            assert slow<1e-4 and torch.equal(ref.argmax(1),out[:,j].argmax(1)),(slow,j)
    prob=wh.view(*shapes,-1)
    guess=[]
    for j,mask in enumerate(BITS):
        dst=ix^mask
        choose=prob[:,j]
        guess.append(torch.stack([closer(choose,probes[0][:,v],b[dst],b[dst^8]),
                                  closer(choose,probes[1][:,v],i[dst],i[dst^1]),
                                  closer(choose,probes[0][:,v],b,b[ix^8]),
                                  closer(choose,probes[1][:,v],i,i[ix^1])],-1))
    return (ys.numpy().astype('i2'),hits.numpy().astype('i1'),torch.stack(guess,1).numpy(),torch.stack(dn,1).numpy()),err,slow
def rows(arr,z,world,arm,step):
    ys,hits,dec,dn=arr
    ix=np.arange(len(ys));gold=z['y'];line=z['target']
    source=ys[:,0,0]
    result=[]
    for j,(field,mask) in enumerate(zip(CONDITIONS,BITS)):
        dst=ix^mask
        for k,label in enumerate(LABELS):
            l=slice(k,k+1 if k<5 else 21)
            p=ys[:,j,l];q=hits[:,j,l]
            assert p.shape[1]==(16 if k==5 else 1)
            bd=dec[:,j,l,0];id0=dec[:,j,l,1]
            result.append(dict(world=world,arm=arm,loop=step,field=field,kind=label,n=len(ys),
                    answer=(p==gold[dst,None]).mean(),selection=(q==line[dst,None]).mean(),
                    old=(p==gold[:,None]).mean(),diagonal=(p==gold[ix^9,None]).mean(),
                    branch=(p==gold[ix^8,None]).mean(),item=(p==gold[ix^1,None]).mean(),
                    original=(source==gold).mean(),both=((source==gold)&(source[dst]==gold[dst])).mean(),
                    decode_b=bd.mean(),decode_i=id0.mean(),decode_b_orig=dec[:,j,l,2].mean(),
                    decode_i_orig=dec[:,j,l,3].mean(),norm=dn[:,j].mean()))
    return result
@torch.no_grad()
def one(m,tr,ev,world,key,arm,dest,prior,eng):
    sel=sub(ev,world,eng)
    z={k:v[sel] for k,v in ev['rare'].items()}
    seen=set(table_keys(tr))
    test=set(table_keys({'x':z['x'][::16]}))
    assert seen.isdisjoint(test)
    c1=meanbank(m,ev['c1'],seen)
    c2=meanbank(m,ev['c2'],seen)
    assert c1[3].isdisjoint(c2[3]|test) and c2[3].isdisjoint(test)
    assert torch.equal(c1[2],c2[2])
    assert np.array_equal(prior['gold'][sel],z['y'])
    assert np.array_equal(prior['table'][sel],z['table'])
    trials={};r=[];errors=[];drift=[];gaps=[]
    for loop in TIMES:
        bat=[];rg=torch.Generator().manual_seed(121631+world*13+loop)
        for k in range(0,len(sel),64):
            d={tag:torch.as_tensor(col[k:k+64]).long() for tag,col in z.items()}
            logit,hs=m(d['x'],True)
            pred=logit.argmax(1).numpy()
            native=prior['pred'][sel[k:k+64]]
            change=np.flatnonzero(pred!=native)
            for j in change:
                if loop==1:
                    drift.append(int(sel[k+j]))
                    gaps.append(float(logit[j,pred[j]]-logit[j,native[j]]))
            mat,err,slow=trial(m,d,hs,logit,loop,c1,c2,rg,k==0)
            errors+=[err,slow]
            bat.append(mat)
        data=[np.concatenate(x) for x in zip(*bat)]
        r+=rows(data,z,world,arm,loop)
        for label,val in zip(('pred','winner','decoder','norm'),data):trials[f'{label}{loop}']=val
    path=dest/f'{world}_{arm}.npz'
    np.savez_compressed(path,**trials,indices=sel,gold=z['y'],table=z['table'],drift=drift,gaps=gaps,
        c1b=c1[0].numpy(),c1i=c1[1].numpy(),c2b=c2[0].numpy(),c2i=c2[1].numpy(),mask=c1[2].numpy())
    return r,dict(world=world,arm=arm,n=len(sel),cal1=len(c1[3]),cal2=len(c2[3]),cal1_removed=c1[4],cal2_removed=c2[4],
          max_err=max(errors),drift=len(drift),maximum_margin=max([0]+gaps),checkpoint=key,file=str(path),sha256=sha(path))

def stats(frame):
    metrics=[];out={}
    for arm in ARMS:
        a=frame[frame.arm==arm].set_index(['loop','field','kind','world']).sort_index()
        def cell(loop,ax,kind):return a.loc[(loop,ax,kind)]
        pos={}
        for ax in CONDITIONS:
            for step in TIMES:
                pos[ax,step]=cell(step,ax,'delta').answer-cell(step,ax,'random').answer
        fourth=pd.concat([cell(1,'joint','random').diagonal]+[cell(1,x,'delta').diagonal for x in ('branch','item')],axis=1).max(1)
        two=cell(1,'joint','delta').diagonal-fourth
        score={'branch':pos['branch',1],'item':pos['item',1],'joint':two,'timing':pos['joint',1]-pos['joint',3]}
        ok={}
        for i,(name,v) in enumerate(score.items()):
            field=name if i<3 else 'joint'
            t=cell(1,field,'delta');base=cell(1,field,'original')
            auth=(t.original>=.7)&(t.both>=.7)&(t.answer>=.7)&(cell(1,field,'direct').answer>=.7)
            decode=auth&(t.decode_b>=.8)&(t.decode_i>=.8)&(base.decode_b_orig>=.8)&(base.decode_i_orig>=.8)
            x=v.to_numpy()*100;n=len(x)
            lo,hi=np.quantile(np.random.default_rng(121631).choice(x,size=(20000,n)).mean(1),[.05/8,1-.05/8])
            hit=bool(n==12 and auth.sum()>=10 and x.mean()>=5 and lo>0 and (x>0).sum()>=10)
            ok[name]=hit
            metrics.append(dict(arm=arm,test=name,mean=x.mean(),pos=int((x>0).sum()),neg=int((x<0).sum()),n=n,
                         low=lo,high=hi,valid=int(auth.sum()),valid_and_decoded=int(decode.sum()),support=hit))
        out[arm]=dict(H31=ok['branch'],H32=ok['item'],H33=all(ok.values()))
    return metrics,out
def run(stage,at):
    torch.set_num_threads(2)
    smoke=stage=='smoke';base='dev' if smoke else stage
    if smoke:
        src=ROOT/'local-engineering/sm13a';dest=ROOT/f'local-engineering/shared-{at}';dest.mkdir()
        seeds=[82100]
    else:
        src=ROOT/'e13'/stage/at;cert=verified(src)
        manifest={p['path']:p['sha256'] for p in jload(ROOT/'registry'/(cert['outputs'][-2]+'.json'))['members']}
        dest=OUT/f'e13_shared_{stage}_{at}';dest.mkdir(exist_ok=True)
        seeds=[int(w.name) for w in sorted((src/stage).iterdir()) if w.is_dir()]
        assert len(seeds)==(4 if stage=='dev' else 12)
    t0=time.monotonic();facts=[];guards=[]
    for seed in seeds:
        raw=e13.raw(seed,base)
        groups={}
        for arm in ARMS:
            w=src/stage/str(seed)/arm
            m=e13.factory(seed,arm).eval()
            ck=w/('s8.pt' if smoke else 's8192.pt')
            key=sha(ck)
            if not smoke:assert key==manifest[str(ck)]
            state=torch.load(ck,map_location='cpu',weights_only=False)
            k=(arm=='Novel')
            if k not in groups:groups[k]=e13.inputs(raw,arm,seed)
            tr,ev,digest=groups[k]
            m.load_state_dict(state['model'])
            assert m.digest()==jload(w/'done.json')['final'] and state['input_sha']==digest
            with np.load(w/('rare_smoke.npz' if smoke else 'rare_8192.npz')) as ref:
                r,c=one(m,tr,ev,seed,key,arm,dest,ref,smoke)
            facts+=r;guards.append(c)
            print(seed,arm,'verified',c['max_err'],'drift',c['drift'],'time',round(time.monotonic()-t0,2),flush=True)
    store(dest,'restored',guards)
    data=store(dest,'shared',facts)
    d,checks=stats(data)
    print(store(dest,'effects',d).round(4).to_string(index=False))
    immutable(dest/'common.json',checks);print(checks)
if __name__=='__main__':run(*sys.argv[1:])
