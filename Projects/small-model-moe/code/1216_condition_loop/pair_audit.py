"""E06 local projected transfers. Frozen CPU-only analysis, never takes a training step."""
from common import *
from measure import OUT,load,verified,store,immutable,bootstrap
from e06data import load_world,plans
import tiny
tiny.HEADS=1
import pandas as pd
CATS=['self','same_diff','same_same','town','other_diff','other_same','old_same','old_other']
def snapshot(path,sums):
    assert sha(path)==sums[str(path)]
    return torch.load(path,map_location='cpu',weights_only=False)
def replay(m,ids,expect):
    with torch.no_grad():
        logits=m(ids[:,:-1])[:,11]
        pred=logits.argmax(-1)
        agree=pred.numpy()==expect[:,2]
        ce=F.cross_entropy(logits,ids[:,12],reduction='none')
        gap=float(np.abs(ce.numpy()-expect[:,0]).max())
        return dict(correct=int((pred==ids[:,12]).sum()),mismatch=int((~agree).sum()),max_ce=gap,
                    cells=np.flatnonzero(~agree).tolist(),replayed=pred.tolist() if not agree.all() else None)
def pieces(m,ids):
    store={}
    def inside(mod,x,y):
        store['write']=y;store['context']=x[0]
    def residual(mod,x):store['post']=x[0]
    a=m.layers[1].o.register_forward_hook(inside)
    b=m.layers[1].n2.register_forward_pre_hook(residual)
    out=m(ids[:,:-1])
    a.remove();b.remove()
    loss=F.cross_entropy(out[:,11],ids[:,12],reduction='none')
    gradient=torch.autograd.grad(loss.sum(),store['write'])[0]
    assert gradient[:,torch.arange(14)!=11].abs().max()==0
    return store['post'][:,11].detach(),store['context'][:,11].detach(),gradient[:,11].detach(),out[:,11].detach()
def read(m,x):
    b=m.layers[1]
    return m.head(m.norm(x+b.mid(b.n2(x))))
def cosine(a,b):
    return F.normalize(a,dim=-1)@F.normalize(b,dim=-1).T
def crosstab(m,src,dst,u,v,defaults):
    m=m.double().eval()
    xa,ca,ga,la=pieces(m,src)
    xb,cb,gb,lb=pieces(m,dst)
    n=len(src);size=len(dst)
    # Full model, only the source's physical O update at position 11.
    seen={}
    def intercept(mod,args,y):seen['input']=args[0];seen['out']=y
    h=m.layers[1].o.register_forward_hook(intercept)
    logits=m(src[:1,:-1]);h.remove()
    loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),src[:1,1:].ravel())
    g0=torch.autograd.grad(loss,seen['out'])[0][:,11]
    raw=g0.T@seen['input'].detach()[:,11]
    full=(raw-u@(u.T@raw))@v@v.T
    with torch.no_grad():
        z=ca@v;t=cb@v
        rg=ga-(ga@u)@u.T
        rb=gb-(gb@u)@u.T
        err1=float((rg[:1].T@z[:1]@v.T/14-full).abs().max())
        dot=z@t.T;outdot=rg@gb.T
        delta=-rg[:,None,:]*dot[:,:,None]/182.
        # all targets are frozen, no source transition is reused
        old=F.cross_entropy(lb,dst[:,12],reduction='none')
        vals=dict(inputcos=cosine(z,t),errorcos=cosine(rg,rb),inputdot=dot,errordot=outdot,
              target_default=lb.softmax(-1)[torch.arange(size),defaults][None].expand(n,-1),
              initial=old[None].expand(n,-1))
        tests=[]
        for eta,label in [(.16,'full'),(.016,'small')]:
            new=torch.cat([read(m,xb[None,:,:]+eta*inc) for inc in delta.split(7)],0)
            after=F.cross_entropy(new.reshape(n*size,-1),dst[None,:,12].expand(n,-1).reshape(-1),reduction='none').reshape(n,size)
            vals['benefit_'+label]=(old[None]-after)*1000
            vals['linear_'+label]=eta*dot*outdot*1000/182.
            vals['absdiff_'+label]=(vals['benefit_'+label]-vals['linear_'+label]).abs()
            # In a separate forward use the full physical delta for every query.
            def shift(mod,args,y):
                r=y.clone();r[:,11]-=(eta/13)*(args[0][:,11]@full.T);return r
            hk=m.layers[1].o.register_forward_hook(shift)
            ref=m(dst[:,:-1])[:,11]
            hk.remove()
            tests.append(float((new[0]-ref).abs().max()))
        err2=max(tests)
        check=float((read(m,xb)-lb).abs().max())
        assert max(err1,err2,check)<1.e-8
        rec={k:v.numpy().copy() for k,v in vals.items()}
        assert all(x.shape==(n,size) and np.isfinite(x).all() for x in rec.values())
        return rec,dict(grad_error=err1,forward_error=err2,recovery_error=check)
def tags(rare,reg,gold):
    i=rare[:,None];j=np.arange(192)[None]
    same=(i%16==j%16);town=i//16==j//16
    ans=gold[i]==gold[j]
    old=np.isin(j,reg)
    tests=[i==j,same&~ans&~old,same&ans&~old&(i!=j),town&~same&~old,
           ~town&~same&~ans&~old,~town&~same&ans&~old,old&same,old&~same]
    assert np.stack(tests).sum(0).min()==np.stack(tests).sum(0).max()==1
    return dict(zip(CATS,tests))
def prior(w,z):
    table=np.full(192,-1)
    bank=z['bank'].reshape(-1,15)
    truth=z['bank'][:,3,12]
    lookup={(int(x[2]),int(x[5])):i for i,x in enumerate(z['bank'][:,3])}
    assert len(lookup)==192
    for j in np.r_[z['warm'].ravel(),z['joint'][0].ravel()]:
        row=bank[j]
        table[lookup[int(row[2]),int(row[5])]]=row[12]
    alt=[]
    for town in range(12):
        tool_to_id={int(v):i for i,v in enumerate(z['default'])}
        diffs={int((tool_to_id[int(truth[k])]-k%16)%16) for k in w.rare if k//16==town}
        assert len(diffs)==1 and 0 not in diffs
        alt.append(diffs.pop())
    return dict(world=w.seed,n=int((table>=0).sum()),correct=int((table==truth).sum()),old=int((table==truth)[w.reg].sum()),exceptions=int((table==truth)[w.rare].sum()),towns=len(alt),shifts=' '.join(map(str,alt)))
def one(d,stage,sums,output):
    pp=d/'P3';world=int(d.name)
    w,z=load_world(world,stage,'cpu')
    f=np.load(pp/'measure.npz')
    mm=load(pp/'completed.json');name=mm['base'];idx=mm['arms'].index(name)
    # Pack sorted by cell ID for all source-target arrays.
    ids=z['joint'][0,:,0];ids=ids[np.argsort(ids//4)]
    keys=ids//4;assert np.array_equal(keys,np.sort(w.rare))
    src=w.bank[torch.as_tensor(ids).long()]
    dst=w.bank[torch.arange(192)*4+3]
    assert (ids%4<3).all()
    categories=tags(keys,w.reg,dst[:,12].numpy())
    default=torch.as_tensor(z['default'][np.arange(192)%16]).long()
    runs=[];alloc=[];audits=[]
    order=mm['rounds'];middle=order//2
    first=snapshot(pp/f'e{middle}.pt',sums)
    u=first['bases']['u'][0].double();v=first['bases']['v'][0].double()
    a=z['posterior'][:,keys]
    weight=(a@a.transpose(0,2,1))
    weight[:2]*=2
    assert np.allclose(np.diagonal(weight,axis1=1,axis2=2),1.)
    for t in (0,middle,order):
        m=tiny.LM().eval()
        if t==0:state=snapshot(d/'warm/warm.pt',sums)['model']
        else:
            pack=first if t==middle else snapshot(pp/f'e{order}.pt',sums)
            assert pack['names'][pack['base']]==name
            state={k:r[idx] for k,r in pack['model'].items()}
        m.load_state_dict(state,strict=True)
        meta=dict(world=world,stage=stage,epoch=t,arm=name)
        verify=replay(m,dst,f['history'][idx,t])
        vals,audit=crosstab(m,src,dst,u,v,default)
        audits.append(dict(meta,**verify,**audit))
        np.savez_compressed(output/f'{world}_step_{t}.npz',source=keys,source_sid=ids,targets=np.arange(192),gold=dst[:,12].numpy(),
            role=np.stack(list(categories.values())).argmax(0),labels=CATS,arm=plans,weight=weight,**vals)
        for label,mark in categories.items():
            val=dict(meta,kind=label,count=int(mark.sum()))
            for k,data in vals.items():val[k]=float(data[mark].mean()) if mark.any() else None
            for k in ['full','small']:
                y=vals['benefit_'+k][mark]
                val['positive_'+k]=float((y>0).mean()) if mark.any() else None
                val['negative_'+k]=float((y<0).mean()) if mark.any() else None
                val['median_'+k]=float(np.median(y)) if mark.any() else None
            runs.append(val)
        mask=~np.eye(42,dtype=bool)
        same=categories['same_diff'][:,keys]
        for j,lab in enumerate(plans):
            den=weight[j,mask]
            used=weight[j]
            if lab in ('RolePast','RoleOracle'):continue
            assert np.isin(den,[0.,1.]).all()
            raw=vals['benefit_full'][:,keys]
            alloc.append(dict(meta,route=lab,n=den.size,connected=int(den.sum()),shared_conflict=int(used[same].sum()),
                value=float((den*raw[mask]).mean()),conflict=float((used*same*raw).sum()/den.size),
                small=float((den*vals['benefit_small'][:,keys][mask]).mean())))
    return runs,alloc,audits,prior(w,z)
def batch(stage,at):
    torch.set_num_threads(2)
    tic=time.monotonic()
    if stage=='smoke':
        folder=ROOT/'local-engineering/sm06a/smoke'
        sums=load(ROOT/'registry/ckpt_cl_local_sm06a_20261216_v1.json')['members'];phase='dev'
    else:
        folder=ROOT/'e06'/stage/at/stage
        cert=verified(folder.parent)
        assert f'ckpt_cl_e06_{stage}_20261216_{at}' in cert['outputs']
        sums=load(ROOT/'registry'/f'ckpt_cl_e06_{stage}_20261216_{at}.json')['members'];phase=stage
    out=OUT/f'e06_pair_{stage}_{at}';out.mkdir(exist_ok=True,parents=True)
    raw=out/'pairs';raw.mkdir(exist_ok=True)
    checks={z['path']:z['sha256'] for z in sums}
    group=[];alloc=[];audit=[];upper=[]
    for w in sorted(folder.iterdir()):
        if not w.is_dir():continue
        a,b,c,x=one(w,phase,checks,raw)
        group.extend(a);alloc.extend(b);audit.extend(c);upper.append(x)
        print(w.name,'time',round(time.monotonic()-tic,2),'mismatch',sum(y['mismatch'] for y in c),'max direct error',max(y['forward_error'] for y in c),flush=True)
    d=store(out,'cross',group);p=store(out,'connected',alloc);store(out,'verification',audit);store(out,'lookup',upper)
    assert len(upper)==dict(smoke=1,dev=4,confirm=12)[stage]
    if stage=='smoke':return
    q=d[d.kind=='same_diff'].pivot(index='world',columns='epoch',values='benefit_full')
    h=p[p.epoch==64].pivot(index='world',columns='route',values='value')
    print(d[d.kind=='same_diff'].groupby('epoch')[['benefit_full','linear_full','benefit_small','inputcos','errorcos','target_default']].mean())
    flip=int(((q[0]>0)&(q[64]<0)).sum())
    payload=dict(reversed=flip,warm=bootstrap(q[0],121614),final=bootstrap(q[64],121614),
                 separate=bootstrap(h.Apart-h.Together,121614))
    payload['H19']=bool(len(q)==12 and payload['warm']['low']>0 and payload['final']['high']<0 and flip>=10)
    payload['H20']=bool(len(q)==12 and payload['separate']['low']>0 and payload['separate']['pos']>=10)
    immutable(out/'decisions.json',payload)
    print('Support',payload['H19'],payload['H20'],'n_flip',flip,'runtime',time.monotonic()-tic)
if __name__=='__main__':batch(*sys.argv[1:])
