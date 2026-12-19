"""E09 change only the backward write to D at the token before the object."""
from common import *
from e09data import ALL,PLANS,load_world,SEEDS,VERSIONS
from e09model import Writes,KEY
from e05 import t,verify_loaded,state,warm
from e06model import discover
from e06 import equal
from acquisition.net import copies,step
from acquisition.evidence import events

def proof(w,z,m,proj,tr,mask):
    p=Writes(w,m,z,proj)
    ids=tr[0,0,:14]
    with torch.no_grad():
        f,_,_,g=p.forward(ids[:,:-1])
        assert equal(f,m(ids[:,:-1])[None].expand_as(f))<1e-4
        r=ids.clone();r[:,12:]=ids.roll(1,0)[:,12:]
        q,_,_,h=p.forward(r[:,:-1])
        assert equal(f[:,:,:12],q[:,:,:12])<1e-4 and torch.equal(g,h)
    dense=copies(m,1);step(dense,ids[:1,None],.22/13)
    p.step(ids[:1],False,mask[:,0,0,:1],True)
    diff=max(equal(p.p[k][0],dense[k][0]) for k in p.p)
    assert diff<1e-4
    k=p.keys[ids[0,2],ids[0,5]]
    d=torch.bmm(p.fixed[:3,k,None],p.D[:3].flatten(2)).view(3,96,8)
    eff=p.p[KEY][1:4]+d@p.v[:3].transpose(1,2)
    err=equal(eff,dense[KEY].expand_as(eff));assert err<1e-4
    s=Writes(w,m,z,proj)
    _,info=s.step(ids[1:],True,mask[:,0,0,1:14],True)
    shared=max(equal(x[1:4],x[13:16]) for x in s.p.values())
    assert shared<1.e-6 and s.D[12:15].norm()==0 and s.D[:3].norm()>0
    return dict(dense=diff,unchanged_shared=shared,effective=err,ordinary_update=float(s.D[:3].norm()),warm_update=float(s.D[12:15].norm()))
def one(w,z,m,proj,which,dst,eng):
    dst.mkdir()
    p=Writes(w,m,z,proj)
    n,width=(2,4) if eng else (64,42)
    ids=t(z['joint'][:n,:width],w)
    bank=t(z['bank'][which].reshape(-1,15),w)
    tr=bank[ids];held=bank[3::4]
    cut=torch.as_tensor(z['stop'][:,:n,:width],device=w.device)
    assert (ids%4!=3).all() and torch.equal(tr[:,:,:,:12],w.bank[ids][:,:,:,:12])
    if eng:write(dst/'proof.json',proof(w,z,m,proj,tr,cut))
    tic=time.monotonic();trace=[];audit=[]
    first,initial=p.evaluate(held)
    assert torch.equal(first[:,:,2],first[0:1,:,2].expand_as(first[:,:,2]))
    hist=[first]
    for r in range(n):
        checks=[]
        for j,b in enumerate(tr[r]):
            for s,lenb in ((0,1),(1,13),(14,13),(27,13)):
                spec,v=p.step(b[s:s+lenb],s>0,cut[:,r,j,s:s+lenb])
                checks.append(v);trace.append(spec)
        audit.append(torch.cat(checks,-1).cpu().numpy())
        cur,gates=p.evaluate(held);hist.append(cur)
        if (r+1)%4==0 or r==0 or eng:
            check=torch.stack(trace[-4*width:])[:,0]
            assert torch.isfinite(check).all() and torch.isfinite(cur).all()
            print('Writes',w.seed,VERSIONS[which],r+1,'step',len(trace),'tokens',(r+1)*560*width,
                    'ce',round(float(check.mean()),6),'elapsed',round(time.monotonic()-tic,1),flush=True)
            np.savez_compressed(dst/'partial.npz',history=torch.stack(hist,1).cpu().numpy())
        if r+1 in (n//2,n):
            path=dst/f'e{r+1}.pt'
            current=p.save();current['variant']=VERSIONS[which]
            state(current,path,w.seed,'P3',4*(r+1)*width,560*(r+1)*width,r+1,w.device)
            if eng and r+1==n//2:
                a=Writes.restore(w,z,m,verify_loaded(path,w,(r+1)*width))
                b=Writes.restore(w,z,m,current)
                e1=a.step(tr[r+1,0,:1],False,cut[:,r+1,0,:1])
                e2=b.step(tr[r+1,0,:1],False,cut[:,r+1,0,:1])
                assert all(torch.equal(i,j) for i,j in zip(e1,e2)) and all(torch.equal(a.p[k],b.p[k]) for k in b.p)
                assert torch.equal(a.D,b.D) and torch.equal(a.calls,b.calls)
    train=torch.stack(trace,-1).cpu().numpy();out=torch.stack(hist,1).cpu().numpy()
    assert torch.equal(p.calls.sum(1),torch.full_like(p.calls[:,0],width*n*40))
    record=np.stack(audit,2).reshape(3,len(PLANS),n,width,40)
    assert np.isfinite(record).all() and np.isfinite(train).all() and np.isfinite(out).all()
    np.savez_compressed(dst/'measure.npz',history=out,train_lr=train[1],train_ce=train[0],rare=w.rare,reg=w.reg,
            start=initial.cpu().numpy(),final=gates.cpu().numpy(),counts=p.calls.cpu().numpy(),
            stopped=record[0].astype(bool),prob=record[1],magnitude=record[2])
    elapsed=time.monotonic()-tic
    for idx,name in enumerate(ALL):
        loc=dst/name;loc.mkdir()
        events(loc,[(182 if j%4 else 14,float(l),float(v)) for j,(v,l) in enumerate(zip(train[0,idx],train[1,idx]))],verify=eng)
    meta=dict(world=w.seed,version=VERSIONS[which],arms=ALL,base='D22',rounds=n,width=width,
              params=sum(k.numel() for k in m.parameters()),elapsed=elapsed,targets_per_arm=width*n*560,
              tokens=width*n*560,updates=width*n*4,peak_bytes=torch.cuda.max_memory_allocated() if w.device=='cuda' else 0)
    write(dst/'completed.json',meta)
    print('Writes-complete',w.seed,VERSIONS[which],meta['tokens'],flush=True)
def main():
    stage=sys.argv[1];eng=stage=='smoke'
    rank=int(os.environ.get('GPU_ID',0))
    root=Path(os.environ['OUT']);device=setup()
    if not eng:
        cfg=jload(Path(__file__).with_name('gate.json'))
        assert cfg['ready'] and cfg['arms']==ALL and cfg['epochs']==64 and stage=='confirm'
    for seed in (SEEDS[:1] if eng else SEEDS[1:][rank::4]):
        loc=root/stage/str(seed);loc.mkdir(parents=True)
        w,z=load_world(seed,device)
        if eng:rseed(seed);warm(w,loc/'short',smoke=True)
        model=warm(w,loc/'warm')
        init=jload(loc/'warm/warm.json')['scores']
        assert init['unseen_old_acc']>=.95 and init['unseen_acc']<=.05
        proj=discover(w,model,loc)
        for idx,label in enumerate(VERSIONS):one(w,z,model,proj,idx,loc/label,eng)
        write(loc/'done.json',dict(seed=w.seed,stage=stage,versions=VERSIONS))
    print('DONE',stage,rank,flush=True)
if __name__=='__main__':main()
