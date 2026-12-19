"""E08. Equalize the local change at one source, then compare its effect on other sentences."""
from common import *
from pair_audit import snapshot, replay, pieces, read, tiny
from e08data import load_world, VERSIONS
from measure import OUT,load,verified,store,immutable
import pandas as pd

ARMS={'E':(0,0,False),'Random':(1,1,False),'Input':(0,1,False),'Match':(0,1,True),
      'Other':(1,0,False),'Match2':(0,2,True)}
def calc(path,rule,idx,checkpoints,smoke):
    seed=int(path.name)
    w,z=load_world(seed,'cpu')
    fold=path/rule
    load0=lambda p:snapshot(p,checkpoints) if not smoke else torch.load(p,map_location='cpu',weights_only=False)
    base=load0(path/'warm/warm.pt')
    pack=load0(fold/('e1.pt' if smoke else 'e32.pt'))
    assert pack['world']==seed and pack['variant']==rule
    q=pack['bases']
    model=tiny.LM().eval();model.load_state_dict(base['model'])
    bank=torch.as_tensor(z['bank'][idx].reshape(-1,15),dtype=torch.long)
    sid=z['joint'][0,:,0];sid=np.sort(sid);k=sid//4
    assert (sid%4<3).all() and np.array_equal(k,np.sort(w.rare))
    src=bank[sid];dst=bank[3::4]
    idxs=torch.arange(len(k))
    assert not (src==dst[k]).all(1).any()
    assert torch.equal(src[:,12],dst[k,12])
    arr=np.load(fold/'measure.npz')
    restored=replay(model,dst,arr['history'][0,0])
    assert restored['mismatch']==0 and restored['max_ce']<.001,restored
    model=model.double()
    xa,ca,ga,la=pieces(model,src);xb,cb,gb,lb=pieces(model,dst)
    cache={}
    def capture(h,x,y):cache.update(x=x[0],y=y)
    h=model.layers[1].o.register_forward_hook(capture)
    trace=model(src[:1,:-1]);h.remove()
    full=F.cross_entropy(trace.reshape(-1,trace.size(-1)),src[0,1:])
    dy=torch.autograd.grad(full,cache['y'])[0]
    assert torch.allclose(dy[0,11],ga[0]/14,atol=1e-10,rtol=0)
    rows=[];checks=[]
    with torch.no_grad():
        pre=F.cross_entropy(lb,dst[:,12],reduction='none')
        after0=F.cross_entropy(la,src[:,12],reduction='none')
        assert (read(model,xb)-lb).abs().max()<1e-8
        own=torch.as_tensor(k,dtype=torch.long)
        same=(own[:,None]//16==torch.arange(192)//16)
        old=same&torch.as_tensor(np.isin(np.arange(192),w.reg))[None]
        assert old.sum(1).min()>=12
        def old_mean(v):return (v*old).sum(1)/old.sum(1)
        high=(ca@q['v'][0].double()).square().sum(1)
        assert high.min()>1.e-12
        for arm,(u0,v0,use_match) in ARMS.items():
            u=q['u'][u0].double(); v=q['v'][v0].double()
            gramerr=max(float((p.T@p-torch.eye(8)).abs().max()) for p in [u,v])
            assert gramerr<1.e-4
            zsrc=ca@v
            energy=zsrc.square().sum(1)
            assert energy.min()>1e-12
            scale=high/energy if use_match else torch.ones_like(energy)
            err=ga-(ga@u)@u.T
            inc=-.22/182*err*scale[:,None]
            self_shift=inc*energy[:,None]
            if arm=='E':exact=self_shift.clone()
            match_error=float((self_shift-exact).abs().max())
            if use_match:assert match_error<1.e-7
            delta=inc[:,None,:]*(zsrc@(cb@v).T)[:,:,None]
            # Only positions sharing the same town receive the correction.
            delta*=same[:,:,None]
            pred=torch.cat([read(model,xb[None]+s) for s in delta.split(7)])
            orig=dy[:,11].T@cache['x'][:,11]
            physical=-.22/13*scale[0]*((orig-u@(u.T@orig))@v@v.T)
            def hook(h,x,y):
                res=y.clone()
                res[:,11]+=same[0,:,None]*(x[0][:,11]@physical.T)
                return res
            handle=model.layers[1].o.register_forward_hook(hook)
            alt=model(dst[:,:-1])[:,11];handle.remove()
            gap=float((pred[0]-alt).abs().max())
            assert gap<1.e-7
            actual=F.cross_entropy(pred.flatten(0,1),dst[None,:,12].expand(len(k),-1).reshape(-1),reduction='none').view(len(k),-1)
            gain=(pre[None]-actual)*1000
            assert gain[~same].abs().max()<1e-7
            new=pred.argmax(-1)
            changed=new!=lb.argmax(-1)[None]
            right=new==dst[:,12][None]
            fields=dict(source=1000*(after0-F.cross_entropy(read(model,xa+self_shift),src[:,12],reduction='none')),
                response=self_shift.norm(dim=1),energy=energy,scale=scale,
                step_norm=inc.norm(dim=1)*energy.sqrt(),held=gain[idxs,own],
                prior=pre[own],new=actual[idxs,own],correct=right[idxs,own].int(),
                old_signed=old_mean(gain),old_abs=old_mean(gain.abs()),
                old_flip=old_mean(changed.double()),old_right=old_mean(right.double()),
                equal_shift=(self_shift-exact).abs().max(1).values)
            meta=dict(world=seed,rule=rule,arm=arm)
            for j,cell in enumerate(k):
                row=dict(meta,cell=int(cell),form=int(sid[j]%4),n_old=int(old[j].sum()),
                         **{f:float(val[j]) for f,val in fields.items()})
                rows.append(row)
            checks.append(dict(meta,gram=gramerr,forward=gap,replay=restored['max_ce'],mismatch=restored['mismatch'],
                max_shift_error=match_error if use_match else None,min_energy=float(energy.min()),sample=len(k)))
    return rows,checks

def run(at):
    smoke=at=='smoke'
    root=ROOT/'local-engineering/sm08a' if smoke else ROOT/f'e08/confirm/{at}'
    result=ROOT/'local-engineering/equal08' if smoke else OUT/f'e08_equal_confirm_{at}'
    result.mkdir(exist_ok=True)
    manifest={}
    if not smoke:
        cert=verified(root)
        for key in cert['outputs']:
            if key.startswith('ckpt') and 'smoke' not in key:
                manifest.update({m['path']:m['sha256'] for m in load(ROOT/'registry'/(key+'.json'))['members']})
    items=[];checks=[]
    for wd in sorted((root/('smoke' if smoke else 'confirm')).iterdir()):
        if not wd.is_dir():continue
        for vi,rule in enumerate(VERSIONS):
            a,b=calc(wd,rule,vi,manifest,smoke)
            items+=a;checks+=b
        print('verified',wd.name,flush=True)
    assert len(items)==(1 if smoke else 12)*42*6*2
    d=store(result,'samples',items);v=store(result,'checks',checks)
    assert np.isfinite(d.select_dtypes(include='number')).all().all()
    stats=store(result,'worlds',d.groupby(['rule','world','arm']).mean(numeric_only=True).drop(columns=['cell','form']).reset_index())
    if smoke:
        print('engineering only',v.forward.max(),v.max_shift_error.max());return
    print(stats.groupby(['rule','arm'])[['source','held','old_signed','old_abs','scale','response']].mean().round(5).to_string())
    tests=[]
    for rule in VERSIONS:
        s=stats[stats.rule==rule].set_index(['world','arm']).sort_index()
        for name,field,sign in [('H51','held',1.),('H52','old_abs',-1.)]:
            a=s[field].unstack()
            x=sign*(a.E-a.Match).values
            assert len(x)==12
            lo,hi=np.quantile(np.random.default_rng(121651).choice(x,(20000,12)).mean(1),[.05/8,1-.05/8])
            ref=max(abs(a.E.mean()),abs(a.Match.mean()))
            enough=ref>1.e-6 and abs(x.mean())>=.1*ref
            pos=int((x>0).sum());neg=int((x<0).sum())
            yes=pos>=10 and lo>0 and enough and (field!='held' or a.E.mean()>0)
            no=neg>=10 and hi<0 and enough and (field!='held' or a.Match.mean()>0)
            tests.append(dict(rule=rule,test=name,E=a.E.mean(),Match=a.Match.mean(),mean=x.mean(),pos=pos,neg=neg,
                low=lo,high=hi,relative=x.mean()/ref if ref>0 else 0,forward=bool(yes),reverse=bool(no)))
    t=store(result,'tests',tests)
    immutable(result/'decisions.json',{test:{a:bool(g[a].all()) for a in ['forward','reverse']} for test,g in t.groupby('test')})
    print(t.round(5).to_string(index=False))
if __name__=='__main__':run(sys.argv[1])
