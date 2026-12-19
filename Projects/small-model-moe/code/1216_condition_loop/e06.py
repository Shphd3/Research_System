"""E06. Matched continuation streams across three families of conditional updates."""
from common import *
from e06data import load_world,seeds,names,plans,schedules,groups
from e06model import discover,Arms,KEY
from e05 import t,verify_loaded,state,warm
from acquisition.net import copies,clone,step
from acquisition.evidence import events

def replay(w,z,m,s,shared):
    x=Arms(w,m,z,s['bases'],shared)
    x.p=clone(s['model']);x.D=s['D'].detach().clone();x.b=s['bias'].detach().clone()
    for k in ('rates','prior','posterior','flag','default'):assert torch.equal(s[k],getattr(x,k))
    return x

@torch.no_grad()
def equal(a,b):
    assert a.shape==b.shape
    return float((a-b).abs().max())

def proof(w,z,m,proj,shared):
    p=Arms(w,m,z,proj,shared)
    ids=w.bank[t(z['joint'][0,:13,0],w)]
    with torch.no_grad():
        v=p.forward(ids[:,:-1],False)[0]
        err=equal(v,m(ids[:,:-1])[None].expand_as(v))
        rhs=ids.clone();rhs[:,12:]=ids.roll(1,0)[:,12:]
        suffix=equal(v[:,:,:12],p.forward(rhs[:,:-1],False)[0][:,:,:12])
        assert max(err,suffix)<1.e-4
        assert (p.prior[2:8,:,0]==1).all() and (p.posterior[2:8,w.rare_t,0]==0).all()
    sample=ids[:1]
    ref=copies(m,1)
    step(ref,sample[:,None],float(p.rates[0,p.base])/13.)
    _,a=p.step(sample,0,False,True)
    dense=max(equal(p.p[k][p.base],v[0]) for k,v in ref.items())
    # Disjoint gates give zero change. An identical gate recreates the dense change.
    with torch.no_grad():
        index=int(p.inv[sample[0,2],sample[0,5]])
        mat=torch.bmm(p.prior[:,index,None],p.D.flatten(2)).reshape(-1,96,8)
        mat=p.p[KEY][p.sl]+mat@p.v.transpose(1,2)
        same=equal(mat,p.p[KEY][p.base].expand_as(mat))
        assert max(dense,same)<1.e-4
    _,b=p.step(sample,1,False,True)
    ids=w.bank[t(z['joint'][0,1,1:14],w)]
    _,c=p.step(ids,1,True,True)
    return dict(logits_start=err,changed_suffix=suffix,single_model=dense,same_key=same,
        before=a,after=b,regular=c,first_round_no_flag=True,flip_one_bit=True)

def joint(w,z,m,dst,eng,shared):
    dst.mkdir()
    proj=discover(w,m,dst)
    if eng:write(dst/'proof.json',proof(w,z,m,proj,shared))
    p=Arms(w,m,z,proj,shared)
    steps,width=(2,4) if eng else (64,42)
    held=w.bank[torch.arange(192,device=w.device)*4+3]
    tr=w.bank[t(z['joint'][:steps,:width],w)]
    assert tr.shape==(steps,width,40,15)
    keys=p.inv[tr[:,:,:,2],tr[:,:,:,5]]
    assert p.flag[keys[:,:,0]].all() and not p.flag[keys[:,:,1:]].any()
    if not eng:assert torch.equal(keys[:,:,0].sort(1)[0],w.rare_t.sort()[0].expand(steps,-1))
    meta=dict(arms=names+['Suppress'],trained=names,seed=w.seed,base=shared,rounds=steps,width=width,
              groups=groups(z),flagged=int(p.flag.sum()),scale=float(proj['rms']),params=sum(v.numel() for v in m.parameters()))
    write(dst/'arms.json',meta)
    trace=[];hist=[p.evaluate(held,False)];tic=time.monotonic()
    for r in range(steps):
        for ex in tr[r]:
            trace.append(p.step(ex[:1],r,False)[0])
            for b in ex[1:].split(13):trace.append(p.step(b,r,True)[0])
        cur=p.evaluate(held,True)
        hist.append(cur)
        if (r+1)%4==0 or r==0 or eng:
            arr=torch.stack(trace[-4*width:])[:,0]
            assert torch.isfinite(arr).all() and torch.isfinite(cur).all()
            print('Online',w.seed,r+1,'step',len(trace),'tokens',len(trace)*140,
                  'ce',round(float(arr.mean()),6),'base old/rare',round(float(cur[p.base,w.reg_t,1].mean()),4),
                  round(float(cur[p.base,w.rare_t,1].mean()),4),'elapsed',round(time.monotonic()-tic,2),flush=True)
            np.savez_compressed(dst/'partial.npz',history=torch.stack(hist,1).cpu().numpy())
        if r+1 in (steps//2,steps):
            path=dst/f'e{r+1}.pt'
            snapshot=dict(model=p.p,D=p.D,bias=p.b,bases=proj,rates=p.rates,prior=p.prior,posterior=p.posterior,
                flag=p.flag,default=p.default,base=p.base,names=names,counts=p.counts)
            state(snapshot,path,w.seed,'P3',4*(r+1)*width,560*(r+1)*width,r+1,w.device)
            if eng and r+1==steps//2:
                loaded=verify_loaded(path,w,(r+1)*width)
                q=replay(w,z,m,loaded,shared);u=replay(w,z,m,snapshot,shared)
                a=q.step(tr[r+1,0,:1],r+1,False)[0]
                b=u.step(tr[r+1,0,:1],r+1,False)[0]
                assert torch.equal(a,b) and all(torch.equal(v,q.p[k]) for k,v in u.p.items())
                assert torch.equal(u.D,q.D) and torch.equal(u.b,q.b)
    off=p.evaluate(held,True,'off').cpu().numpy()
    default=p.evaluate(held,True,'default').cpu().numpy()
    train=torch.stack(trace,-1).cpu().numpy()
    path=torch.stack(hist,1).cpu().numpy()
    assert all(np.isfinite(x).all() for x in (off,default,train,path))
    assert np.array_equal(default[-1,:,2],path[p.base,-1,:,2])
    assert np.array_equal(default[names.index('TownBlind'),:,2],path[names.index('TownBlind'),-1,:,2])
    assert torch.all(p.counts.sum(1)==steps*width*40)
    meta.update(elapsed=time.monotonic()-tic,tokens=width*steps*560,updates=width*steps*4,final_lm_loss=train[0,:,-1].tolist(),
        calls=p.counts.cpu().tolist(),peak_bytes=torch.cuda.max_memory_allocated() if w.device=='cuda' else 0)
    np.savez_compressed(dst/'measure.npz',train_ce=train[0],train_lr=train[1],history=path,rare=w.rare,reg=w.reg,
        off=off,default_route=default,flag=z['flag'],default=z['default'])
    for i,name in enumerate(names):
        loc=dst/name;loc.mkdir()
        events(loc,[(182 if j%4 else 14,float(l),float(v)) for j,(v,l) in enumerate(zip(train[0,i],train[1,i]))],verify=eng)
    write(dst/'completed.json',meta)
    print('Online-complete',w.seed,len(names),'seconds',round(meta['elapsed'],2),'targets per arm',meta['tokens'],flush=True)

def run():
    stage=sys.argv[1];eng=stage=='smoke'
    rank=int(os.environ.get('GPU_ID',0))
    root=Path(os.environ['OUT']);device=setup()
    shared='D16'
    if eng:worlds=seeds['dev'][:1]
    elif stage=='dev':worlds=seeds[stage][1:][rank::4]
    else:
        gate=jload(Path(__file__).with_name('gate.json'))
        assert gate['ready']
        shared=gate['schedule'];worlds=seeds[stage][rank::4]
    for seed in worlds:
        dst=root/stage/str(seed)
        dst.mkdir(parents=True)
        w,z=load_world(seed,'dev' if eng else stage,device)
        if eng:
            rseed(seed);warm(w,dst/'short',smoke=True)
        m=warm(w,dst/'warm')
        stats=jload(dst/'warm/warm.json')['scores']
        print('START',seed,stats['unseen_old_acc'],stats['unseen_acc'],flush=True)
        assert stats['unseen_old_acc']>=.95 and stats['unseen_acc']<=.05
        joint(w,z,m,dst/'P3',eng,shared)
        write(dst/'done.json',dict(seed=seed,stage=stage))
    print('DONE',stage,rank,worlds,flush=True)
if __name__=='__main__':run()
