"""P2 follow-up. Three complete histories. Short pulses always branch from Spread, never replace it."""
from e05 import t,waiting,state,verify_loaded
from e07data import load_world,LABELS,SEEDS
from common import *
from acquisition.net import step,clone,evaluate,copies
from acquisition.evidence import events
from synthetic import warm
def replay(q,test,mask,counts):
    last=evaluate(q,test)
    wrong=((last[:,1:,1]<.5)&mask).sum(1)
    old_ce=(last[:,1:,0]*mask).sum(1)/counts
    return torch.cat([last[:,0],wrong[:,None],old_ce[:,None]],1)
def single(w,z,m,path,mode,eng):
    n=2 if eng else 42
    eta=.10
    path.mkdir()
    target=z['target'][:n]
    a=w.bank[t(z['rare_step'][:n],w)]
    allb=w.bank[t(z['replay'][:,:n],w)]
    b=allb[mode]
    assert a.shape==(n,256,15) and b.shape==(n,256,3,13,15)
    old=[w.reg[w.reg%16==e%16] for e in target]
    counts=t([len(x) for x in old],w)
    assert counts.min()>=1
    reg=t(np.stack([np.resize(x,12) for x in old]),w)
    mask=torch.arange(12,device=w.device)[None]<counts[:,None]
    valid=w.bank[t(4*target+3,w)][:,None]
    test=torch.cat([valid,w.bank[4*reg+3]],1)
    p=copies(m,n)
    it=4 if eng else 256
    at=([1,3] if eng else [1,16,32,64,128,255]) if mode==0 else []
    pulses=[];history=[];raw=[];probe_loss=[]
    tic=time.monotonic()
    for r in range(it):
        ll=[step(p,a[:,r:r+1],eta/13)]
        first=evaluate(p,valid)[:,0]
        if r+1 in at:
            one=[];losses=[]
            for variant in range(3):
                q=clone(p)
                partial=[step(q,allb[variant,:,r,j],eta) for j in range(3)]
                post=replay(q,test,mask,counts)
                partial.append(step(q,a[:,r+1:r+2],eta/13))
                reexposed=evaluate(q,valid)[:,0]
                one.append(torch.cat([post,reexposed],1))
                losses.append(torch.stack(partial,1))
            pulses.append(torch.stack(one,0))
            probe_loss.append(torch.stack(losses,0))
        for j in range(3):ll.append(step(p,b[:,r,j],eta))
        history.append(torch.cat([first,replay(p,test,mask,counts)],1))
        raw.extend(ll)
        if (r+1) in ({2,4} if eng else {64,128,256}):
            sn=path/f'e{r+1}.pt'
            state(dict(model=p,lr=eta,targets=target.tolist(),mode=LABELS[mode]),sn,w.seed,'P2',4*(r+1),560*(r+1),r+1,w.device)
            print('P2',w.seed,LABELS[mode],'step',4*(r+1),'tokens',560*(r+1),'CE',float(ll[-1].mean()),'time',round(time.monotonic()-tic,2),flush=True)
            if eng and r+1==2:
                q=verify_loaded(sn,w,2)['model']
                other=clone(p)
                for z0 in [q,other]:
                    step(z0,a[:,r+1:r+2],eta/13)
                    for j in range(3):step(z0,b[:,r+1,j],eta)
                assert all(torch.equal(v,other[k]) for k,v in q.items())
    allold=torch.cat([evaluate(p,v[None].expand(n,-1,-1)) for v in w.bank[4*w.reg_t+3].split(35)],1).cpu().numpy()
    h=torch.stack(history,1).cpu().numpy()
    loss=torch.stack(raw,1).cpu().numpy()
    data=dict(history=h,final_old=allold,train_ce=loss,target=target,counts=counts.cpu().numpy())
    if at:
        sp=torch.stack(pulses,0).cpu().numpy()
        lp=torch.stack(probe_loss,0).cpu().numpy()
        for j,t0 in enumerate(at):
            ref=np.column_stack([h[:,t0-1,4:],h[:,t0,:4]])
            assert np.max(abs(sp[j,0]-ref))<1e-4
            assert np.array_equal(sp[j,0][:,[1,2,4,7,8]],ref[:,[1,2,4,7,8]])
            assert np.allclose(lp[j,0],loss[:,4*t0-3:4*t0+1])
        data.update(probe=sp,probe_loss=lp,at=np.array(at))
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez_compressed(path/'observations.npz',**data)
    for i,e in enumerate(target):
        sub=path/str(e);sub.mkdir()
        events(sub,[(182 if j%4 else 14,eta if j%4 else eta/13,float(v)) for j,v in enumerate(loss[i])],verify=eng or i==0)
    ok=(h[:,:,5]==1)&(h[:,:,8]==0)
    write(path/'summary.json',dict(seed=w.seed,arm=LABELS[mode],eta=eta,elapsed=time.monotonic()-tic,n=n,epochs=it,steps=4*it,tokens=it*560,
        extra_tokens_per_target=560*len(at)*3,avg=float(waiting(ok).mean()),ever=float((waiting(ok)<=it).mean()),stable=float(ok[:,-3:].all(1).mean()),
        old=float(allold[:,:,1].mean()),final_lm_loss=float(loss[:,-1].mean())))
def run():
    stage=sys.argv[1];eng=stage=='smoke'
    rank=int(os.environ.get('GPU_ID',0))
    root=Path(os.environ['OUT']);device=setup()
    if not eng:
        gate=jload(Path(__file__).with_name('gate.json'))
        assert gate['ready'] and gate['fixed'] and gate['eta']==.10 and gate['epochs']==256 and stage=='confirm'
    worlds=SEEDS[:1] if eng else SEEDS[1:][rank::4]
    for seed in worlds:
        dst=root/stage/str(seed);dst.mkdir(parents=True)
        w,z=load_world(seed,device)
        if eng:rseed(seed);warm(w,dst/'short',smoke=True)
        m=warm(w,dst/'warm')
        x=jload(dst/'warm/warm.json')['scores']
        assert x['unseen_old_acc']>=.95 and x['unseen_acc']<=.05
        for i,arm in enumerate(LABELS):single(w,z,m,dst/arm,i,eng)
        write(dst/'done.json',dict(seed=seed,stage=stage))
    print('DONE',stage,rank,worlds,flush=True)
if __name__=='__main__':run()
