"""Paired rule banks and controlled 12-way updates with no exception flag."""
from common import *
from e08data import ALL,PLANS,TRAINED,DENSE,load_world,SEEDS,VERSIONS
from e08model import Prefix,KEY
from e05 import t,verify_loaded,state,warm
from e06model import discover
from e06 import equal
from acquisition.net import copies,step
from acquisition.evidence import events
def proof(w,z,m,proj,train):
    p=Prefix(w,m,z,proj)
    ids=train[0,0,:14]
    with torch.no_grad():
        logits,_,_,gate=p.forward(ids[:,:-1])
        a=equal(logits,m(ids[:,:-1])[None].expand_as(logits))
        rhs=ids.clone();rhs[:,12:]=ids.roll(1,0)[:,12:]
        changed,_,_,g=p.forward(rhs[:,:-1])
        b=equal(changed[:,:,:12],logits[:,:,:12])
        assert max(a,b,equal(gate,g))<1e-4
    single=ids[:1]
    dense=copies(m,1)
    step(dense,single[:,None],.22/13)
    _,x=p.step(single,False,True)
    assert x['router_grad']==[0.,0.]
    with torch.no_grad():
        d=max(equal(dense[k][0],p.p[k][1]) for k in p.p)
        z_id=p.keys[single[0,2],single[0,5]]
        g0=p.fixed[:,z_id]
        select=torch.bmm(g0[:,None],p.D[:p.k].flatten(2)).reshape(-1,96,8)
        effective=p.p[KEY][p.sl][:p.k]+select@p.v[:p.k].transpose(1,2)
        e=equal(effective,dense[KEY].expand_as(effective))
        assert max(d,e)<1.e-4
    _,y=p.step(single,False,True)
    assert min(y['router_grad'])>0
    _,z0=p.step(ids[1:],True,True)
    return dict(equal0=a,suffix=b,plain=d,expert=e,first=x,second=y,multi=z0)
def one(w,z,m,proj,which,dst,eng):
    dst.mkdir()
    p=Prefix(w,m,z,proj)
    n,width=(2,4) if eng else (64,42)
    ids=t(z['joint'][:n,:width],w)
    bank=t(z['bank'][which].reshape(-1,15),w)
    tr=bank[ids];held=bank[3::4]
    assert (ids%4!=3).all()
    if not eng:assert torch.equal((ids[:,:,0]//4).sort(1)[0],w.rare_t.sort()[0].expand(n,-1))
    assert torch.equal(tr[:,:,:,:12],w.bank[ids][:,:,:,:12])
    if eng:write(dst/'proof.json',proof(w,z,m,proj,tr))
    tic=time.monotonic();trace=[]
    first,initial=p.evaluate(held)
    assert torch.equal(first[:, :,2],first[0:1,:,2].expand_as(first[:,:,2]))
    hist=[first]
    for r in range(n):
        for b in tr[r]:
            trace.append(p.step(b[:1],False)[0])
            for a in b[1:].split(13):trace.append(p.step(a,True)[0])
        cur,gates=p.evaluate(held)
        hist.append(cur)
        if (r+1)%4==0 or r==0 or eng:
            check=torch.stack(trace[-4*width:])[:,0]
            assert torch.isfinite(check).all() and torch.isfinite(cur).all()
            print('Prefix',w.seed,VERSIONS[which],r+1,'step',len(trace),'tokens',(r+1)*560*width,
                    'ce',round(float(check.mean()),6),'elapsed',round(time.monotonic()-tic,1),flush=True)
            np.savez_compressed(dst/'partial.npz',history=torch.stack(hist,1).cpu().numpy())
        if r+1 in (n//2,n):
            path=dst/f'e{r+1}.pt'
            current=p.save();current['variant']=VERSIONS[which]
            state(current,path,w.seed,'P3',4*(r+1)*width,560*(r+1)*width,r+1,w.device)
            if eng and r+1==n//2:
                a=Prefix.restore(w,z,m,verify_loaded(path,w,(r+1)*width))
                b=Prefix.restore(w,z,m,current)
                e1=a.step(tr[r+1,0,:1],False)[0];e2=b.step(tr[r+1,0,:1],False)[0]
                assert torch.equal(e1,e2) and all(torch.equal(a.p[k],b.p[k]) for k in b.p)
                assert all(torch.equal(getattr(a,k),getattr(b,k)) for k in ('D','Wc','Wf','calls'))
    off,_=p.evaluate(held,'off');shift,_=p.evaluate(held,'shift')
    train=torch.stack(trace,-1).cpu().numpy();out=torch.stack(hist,1).cpu().numpy()
    assert torch.allclose(p.calls.sum(1),torch.full_like(p.calls[:,0],width*n*40),atol=1.e-4,rtol=1.e-6)
    dg=torch.cat([(k-base).flatten(1).norm(dim=1) for k,base in zip([p.Wc,p.Wf],p.initial)]).detach().cpu().numpy()
    assert np.isfinite(dg).all() and np.isfinite(train).all() and np.isfinite(out).all()
    np.savez_compressed(dst/'measure.npz',history=out,train_lr=train[1],train_ce=train[0],rare=w.rare,reg=w.reg,
            start=initial.cpu().numpy(),final=gates.cpu().numpy(),counts=p.calls.cpu().numpy(),gate_change=dg,
            off=off.cpu().numpy(),shift=shift.cpu().numpy())
    elapsed=time.monotonic()-tic
    for idx,name in enumerate(ALL):
        loc=dst/name;loc.mkdir()
        events(loc,[(182 if j%4 else 14,float(l),float(v)) for j,(v,l) in enumerate(zip(train[0,idx],train[1,idx]))],verify=eng)
    meta=dict(world=w.seed,version=VERSIONS[which],arms=ALL,base='D22',rounds=n,width=width,
              params=sum(k.numel() for k in m.parameters()),elapsed=elapsed,targets_per_arm=width*n*560,
              tokens=width*n*560,updates=width*n*4,peak_bytes=torch.cuda.max_memory_allocated() if w.device=='cuda' else 0)
    write(dst/'completed.json',meta)
    print('Prefix-complete',w.seed,VERSIONS[which],meta['tokens'],flush=True)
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
