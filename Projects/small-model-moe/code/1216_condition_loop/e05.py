"""Same supervision in every comparison. P2 single-rule clones and P3 simultaneous learning."""
from common import *
from e05data import SEEDS,load,rates
from e05model import Compare,TYPES,KEY,SLOTS,project,calibration,gate_stats
from acquisition.net import evaluate,copies,clone,forward,step,test_equivalence,gradients
from acquisition.evidence import events
from acquisition.streams import check,paired
from synthetic import init,warm
from telemetry import store_rng
def t(a,w):return torch.as_tensor(a,device=w.device,dtype=torch.long)
def waiting(ok):
    streak=ok[...,2:]&ok[...,1:-1]&ok[...,:-2]
    return np.where(streak.any(-1),streak.argmax(-1)+3,ok.shape[-1]+1)
def state(obj,where,seed,stage,step,tokens,order,device):
    save_state(where,dict(**obj,world=seed,stage=stage,step=step,tokens=tokens,order=order,rng=store_rng(device),optimizer='SGD',momentum=0.,weight_decay=0.,opt_state={}))
def verify_loaded(where,w,b):
    snap=torch.load(where,map_location=w.device,weights_only=False)
    assert snap['tokens']==560*b and snap['step']==4*b and snap['world']==w.seed
    return snap
def single(w,z,m,path,eta,mode,eng):
    n=2 if eng else 42
    path.mkdir()
    target=z['target'][:n];a=w.bank[t(z['rare_step'][:n],w)]
    b=w.bank[t(z['replay'][mode,:n],w)]
    assert a.shape==(n,64,15) and b.shape==(n,64,3,13,15)
    old=[w.reg[w.reg%16==e%16] for e in target]
    counts=t([len(x) for x in old],w)
    assert counts.min()>=1
    reg=t(np.stack([np.resize(x,12) for x in old]),w)
    mask=torch.arange(12,device=w.device)[None]<counts[:,None]
    valid=w.bank[t(4*target+3,w)][:,None]
    test=torch.cat([valid,w.bank[4*reg+3]],1)
    p=copies(m,n);kept=[];history=[];raw=[]
    it=4 if eng else 64
    tic=time.monotonic()
    for r in range(it):
        ll=[step(p,a[:,r:r+1],eta/13)]
        first=evaluate(p,valid)[:,0]
        for j in range(3):ll.append(step(p,b[:,r,j],eta))
        last=evaluate(p,test)
        wrong=((last[:,1:,1]<.5)&mask).sum(1)
        old_ce=(last[:,1:,0]*mask).sum(1)/counts
        history.append(torch.cat([first,last[:,0],wrong[:,None],old_ce[:,None]],1))
        raw.extend(ll)
        if (r+1) in (it//2,it):
            sn=path/f'e{r+1}.pt'
            state(dict(model=p,lr=eta,targets=target.tolist()),sn,w.seed,'P2',4*(r+1),560*(r+1),r+1,w.device)
            if r+1==it//2 and eng:
                q=verify_loaded(sn,w,r+1)['model']
                p0=clone(p)
                for z0 in [q,p0]:
                    step(z0,a[:,r+1:r+2],eta/13)
                    for j in range(3):step(z0,b[:,r+1,j],eta)
                assert all(torch.equal(v,p0[k]) for k,v in q.items())
    allold=torch.cat([evaluate(p,v[None].expand(n,-1,-1)) for v in w.bank[4*w.reg_t+3].split(35)],1).cpu().numpy()
    hist=torch.stack(history,1).cpu().numpy()
    loss=torch.stack(raw,1).cpu().numpy()
    assert np.isfinite(loss).all() and np.isfinite(hist).all() and np.isfinite(allold).all()
    elapsed=time.monotonic()-tic
    np.savez_compressed(path/'observations.npz',target=target,counts=counts.cpu().numpy(),history=hist,final_old=allold,train_ce=loss)
    for i,e in enumerate(target):
        sub=path/str(e)
        sub.mkdir()
        events(sub,[(182 if j%4 else 14,eta if j%4 else eta/13,float(v)) for j,v in enumerate(loss[i])],verify=eng or i==0)
    ok=(hist[:,:,5]==1)&(hist[:,:,8]==0)
    tt=waiting(ok)
    summary=dict(seed=w.seed,mode=['Spread','First','Last'][mode],eta=eta,elapsed=elapsed,n=n,end=it,steps=4*it,tokens=it*560,avg=float(tt.mean()),ever=float((tt<=it).mean()),stable=float(ok[:,-3:].all(1).mean()),old=float(allold[:,:,1].mean()),p=float(np.exp(-hist[:,:,4]).mean()),final_lm_loss=float(loss[:,-1].mean()))
    write(path/'summary.json',summary)
    print('P2',w.seed,mode,eta,'steps',it*4,'per_copy_tokens',it*560,'ce',summary['final_lm_loss'],'wait',summary['avg'],'elapsed',round(time.monotonic()-tic,2),flush=True)
def proof(w,z,m,p):
    assert waiting(np.array([[0,1,1,1],[0,0,1,1]],bool)).tolist()==[4,5]
    check_bad=paired(w,int(w.rare[0]));check_bad['goal'][0]=4*check_bad['target']+3
    try:check(w,check_bad)
    except AssertionError:pass
    else:raise AssertionError("corrupted training template accepted")
    ids=w.bank[w.stream[0,:13]]
    err=test_equivalence(m,ids)
    # Zero additions and suffix invariance in all treatment replicas.
    with torch.no_grad():
        val=p.forward(ids[:,:-1])[0]
        start=float((val-m(ids[:,:-1])[None]).abs().max())
        assert start<1e-4
        other=ids.clone();other[:,12:]=ids[:,12:].roll(1,0)
        assert (p.forward(other[:,:-1])[0][:,:,:12]-val[:,:,:12]).abs().max()<1e-4
    z0=int(z['target'][0])
    sample=w.bank[4*z0:4*z0+1]
    before=clone(p.p)
    ref=copies(m,1)
    step(ref,sample[:,None],float(p.rates[p.base])/13)
    loss,details=p.step(sample,0,True)
    assert all((p.p[k][p.base]-val0[0]).abs().max()<1e-4 for k,val0 in ref.items())
    j=int(w.reg[w.reg%16==z0%16][0])
    for a in 'ok':
        key=KEY[a];s=p.ids[a].start
        den=p.p[key][p.base]-before[key][p.base]
        base=p.p[key][s]-before[key][s]
        door=p.lut[0,z0];bad=p.lut[0,j]
        assert (door*bad).sum()==0
        with torch.no_grad():
            src=door@p.D[a][0].flatten(1)
            dst=bad@p.D[a][0].flatten(1)
            same=float((base+src.view(96,96)-den).abs().max())
            block=float(dst.abs().max())
            h0=p.p[key][s+1]-before[key][s+1]
            half=float((h0-(den+base)*.5).abs().max())
            k0=p.p[key][s]-before[key][s]
            assert max(same,block,half)<1e-4
            details[a].update(same=same,opp=block,half=half,transfer=float(src.norm()))
    ids=w.bank[w.stream[2,:13]]
    _,extra=p.step(ids,1,True)
    return dict(start=start,dense_step=err,algebra=details,second=extra,anti_leak=True)
def joint(w,z,m,dst,eng,eta):
    dst.mkdir()
    proj=calibration(w,m,dst)
    p=Compare(w,m,z,proj,eta)
    if eng:
        checks=proof(w,z,m,p)
        write(dst/'proof.json',checks)
        p=Compare(w,m,z,proj,eta)
    steps=2 if eng else 64
    width=4 if eng else 42
    # Consistent evaluation coordinates for all models including the five learning rates.
    held=w.bank[torch.arange(192,device=w.device)*4+3]
    tr=w.bank[t(z['joint'][:steps,:width],w)]
    meta=dict(seed=w.seed,arms=p.names,base=eta,rounds=steps,width=width,gate_stats=gate_stats(w,z['gates']),params=sum(v.numel() for v in m.parameters()))
    write(dst/'arms.json',meta)
    trace=[];hist=[p.evaluate(held)];tic=time.monotonic()
    for r in range(steps):
        for ex in tr[r]:
            trace.append(p.step(ex[:1],0)[0])
            for b in ex[1:].split(13):trace.append(p.step(b,1)[0])
        cur=p.evaluate(held)
        hist.append(cur)
        if (r+1)%4==0 or r==0 or eng:
            arr=torch.stack(trace[-width*4:])
            assert torch.isfinite(arr).all() and torch.isfinite(cur).all(),(r+1,'nonfinite')
            print('P3',w.seed,r+1,'step',(r+1)*width*4,'tokens',(r+1)*width*560,'CE',float(arr.mean()),'old%,rare%',round(float(cur[p.base,w.reg_t,1].mean())*100,2),round(float(cur[p.base,w.rare_t,1].mean())*100,2),'elapsed',round(time.monotonic()-tic,2),flush=True)
            np.savez_compressed(dst/'partial.npz',history=torch.stack(hist,1).cpu().numpy())
        if (r+1) in (steps//2,steps):
            dest=dst/f'e{r+1}.pt'
            state(dict(model=p.p,D=p.D,bases=proj,rates=p.rates,names=p.names,gates=p.lut,base=p.base),dest,w.seed,'P3',4*(r+1)*width,560*(r+1)*width,r+1,w.device)
            if eng and r+1==steps//2:
                d=verify_loaded(dest,w,(r+1)*width)
                copy=Compare(w,m,z,d['bases'],eta);copy.p=d['model'];copy.D=d['D']
                assert torch.equal(d['gates'],copy.lut)
                q=Compare(w,m,z,proj,eta);q.p=clone(p.p);q.D=clone(p.D)
                assert torch.equal(copy.step(tr[r+1,0,:1],0)[0],q.step(tr[r+1,0,:1],0)[0])
                assert all(torch.equal(copy.p[k],v) for k,v in q.p.items()) and all(torch.equal(copy.D[k],v) for k,v in q.D.items())
    losses=torch.stack(trace,1).cpu().numpy()
    path=torch.stack(hist,1).cpu().numpy()
    assert np.isfinite(losses).all() and np.isfinite(path).all()
    meta.update(elapsed=time.monotonic()-tic,tokens=width*steps*560,updates=width*steps*4,final_lm_loss=losses[:,-1].tolist(),
        peak_bytes=torch.cuda.max_memory_allocated() if w.device=='cuda' else 0)
    meta['rho']={k:v.cpu().tolist() for k,v in p.rho.items()};meta['eff']={k:v.cpu().tolist() for k,v in p.eff.items()}
    meta['calls']=p.count.cpu().tolist()
    np.savez_compressed(dst/'measure.npz',train_ce=losses,history=path,rare=w.rare,reg=w.reg)
    for i,name in enumerate(p.names):
        loc=dst/name
        loc.mkdir()
        rate=float(p.rates[i])
        events(loc,[(182 if j%4 else 14,rate if j%4 else rate/13,float(v)) for j,v in enumerate(losses[i])],verify=eng)
    write(dst/'completed.json',meta)
    print('P3-complete',w.seed,len(p.names),'seconds',round(meta['elapsed'],2),'targets per arm',meta['tokens'],flush=True)
def run():
    stage=sys.argv[1];eng=stage=='smoke'
    rank=int(os.environ.get('GPU_ID',0))
    root=Path(os.environ['OUT'])
    device=setup()
    eta=.1
    if eng:worlds=SEEDS['dev'][:1]
    elif stage=='dev':worlds=SEEDS['dev'][1:][rank::4]
    else:
        gate=jload(Path(__file__).with_name('gate.json'))
        assert gate['ready']
        eta=gate['rate']
        worlds=SEEDS['confirm'][rank::4]
    for seed in worlds:
        dst=root/stage/str(seed)
        dst.mkdir(parents=True)
        w,z=load(seed,'dev' if eng else stage,device)
        if eng:
            rseed(seed)
            warm(w,dst/'short',smoke=True)
        m=warm(w,dst/'warm')
        stats=jload(dst/'warm/warm.json')['scores']
        print('START',seed,stats['unseen_old_acc'],stats['unseen_acc'],flush=True)
        assert stats['unseen_old_acc']>=.95 and stats['unseen_acc']<=.05
        for rate0 in ([.1] if eng else [.1,.06,.16]):
            for mode in range(3):
                single(w,z,m,dst/f'P2_{mode}_{rate0}',rate0,mode,eng)
        joint(w,z,m,dst/'P3',eng,eta)
        write(dst/'done.json',dict(seed=seed,stage=stage))
    print('DONE',stage,rank,worlds,flush=True)
if __name__=='__main__':run()
