"""A full factorial across tail doses 1 and 5. Compare the same four opt-in parameter partitions."""
from cards_fit import *
import cards_fit as short
def long_rule(spec):
    out={}
    for b in 'QKV':
        values=[];factor=[];separate=[]
        for name,q,v in spec:
            values.append(q if b!='V' else v)
            if name.startswith(('d1_','d5_')):
                n,split=name.split('_')
                factor.append(float(n[1:]))
                separate.append(b in split)
            else:
                factor.append(2.5 if name=='Vhalf' and b=='V' else 5. if name in ('Vhalf','weighted') else 1.)
                separate.append(name=='Vhalf')
        as_dev=lambda t:torch.as_tensor(t,device='cuda')[:,None,None]
        out[b]=(as_dev(values),as_dev(factor),as_dev(separate))
    return out
def audit(e,tr,spec,dst):
    dst.mkdir()
    p=start(e,spec)
    r=long_rule(spec)
    cnt=tr.stream(19301,2)
    t,l,_=advance(e,tr,p,r,cnt[0])
    save(dst/'first.pt',t,spec,19301,1)
    assert float((l-l[0]).abs().max())<1e-6
    # On step one the two branch changes sum to the update of a shared block with identical doses.
    checks=[]
    for b in 'QKV':
        for first in [0,4]:
            assert torch.equal(t[0][b][first],t[1][b][first])
            for j in range(first+1,first+4):
                if b in spec[j][0].split('_')[1]:z=t[0][b][j]+t[1][b][j]
                else:
                    assert torch.equal(t[0][b][j],t[1][b][j])
                    z=t[0][b][j]
                checks.append(float((z-t[0][b][first]).norm()/z.norm()))
        checks.append(float((t[1][b][7]-t[1][b][3]*5.).norm()/t[1][b][7].norm()))
    assert max(checks)<.00005,checks
    a,loss,_=advance(e,tr,t,r,cnt[1])
    state=torch.load(dst/'first.pt',weights_only=False,map_location='cuda')
    assert state['seed']==19301 and state['tokens']==8192 and state['step']==1
    c,loss2,_=advance(e,tr,state['parameters'],long_rule(state['settings']),tr.stream(state['seed'],2)[state['step']])
    err=max([float((c[k][b]-a[k][b]).abs().max()) for k in range(2) for b in 'QKV']+[float((loss-loss2).abs().max())])
    assert err<1.e-6
    for j in range(len(spec)):metrics(dst,torch.stack([l,loss2]).cpu().numpy(),j,spec,r)
    dump(dst/'check.json',dict(maxima=max(checks),reload=err,first=float(l[0].sum()),second=float(loss2[0].sum()),device=torch.cuda.get_device_name()))
def path(e,tr,ev,spec,key,n,out):
    out.mkdir()
    tick=time.time();p=start(e,spec);r=long_rule(spec)
    draws=tr.stream(key,n)
    fit=[];hold=[];loss=[];details=[]
    for t in range(n):
        logits=combine(e,ev,p)
        hold.append(ev.risk(logits));details.append(logits)
        p,l,z=advance(e,tr,p,r,draws[t])
        loss.append(l);fit.append(tr.risk(z))
        if (t+1)%600==0:
            assert torch.isfinite(l).all()
            note(key,t+1,'raw',float(l[0].sum()),'full',float(l[7].sum()),'secs',round(time.time()-tick,2))
            if t+1 in [600,3000]:save(out/f'step{t+1}.pt',p,spec,key,t+1)
    last=combine(e,ev,p)
    hold.append(ev.risk(last));details.append(last);fit.append(tr.risk(combine(e,tr,p)))
    vals=[torch.stack(x).cpu().numpy() for x in (fit,hold,loss,details)]
    assert all(np.isfinite(x).all() for x in vals)
    np.savez_compressed(out/'results.npz',fit=vals[0],hold=vals[1],train=vals[2],logit=vals[3],samples=draws.cpu().numpy())
    save(out/'final.pt',p,spec,key,n)
    if key:
        from local_records import stage
        for j in range(len(spec)):stage(out,lambda local:metrics(local,vals[2],j,spec,r))
    dump(out/'receipt.json',dict(n=n,spec=spec,seed=key,positions=n*BATCH if key else 0,batch=BATCH if key else 0,
       peak=torch.cuda.max_memory_allocated(),wall=time.time()-tick,sha=sha(out/'results.npz'),params=sha(out/'final.pt')))
    note(out.name,'done',n,len(spec),round(time.time()-tick,1))
def run_long(folder,checkonly):
    d=WORK/folder;d.mkdir()
    seed(19314);e=engine('cards1')
    tr,test=Panel(e,'train'),Panel(e,'test')
    original=WORK/'cardsFit1/selected.json'
    chosen=json.load(open(original))['chosen']
    assert chosen[5]==['all',.00256,.00256]
    spec=[('d'+str(n)+'_'+what,.00256,.00256) for n in (1,5) for what in ('shared','QK','V','QKV')]
    spec+=[('Vhalf',.00256,.00256)]+[tuple(x) for x in chosen[:3]]
    check(e,tr,d/'native')
    audit(e,tr,spec,d/'smoke')
    dump(d/'selected.json',dict(chosen=spec,source=sha(original),code=sha(Path(__file__)),impl=sha(Path(short.__file__)),device=torch.cuda.get_device_name()))
    if checkonly:return
    for key in [0]+list(range(19321,19329)):path(e,tr,test,spec,key,6000,d/str(key))
    dump(d/'done.json',dict(n=6000,labels=6000*BATCH,seeds=8,states=len(spec),population=1))
if __name__=='__main__':run_long(sys.argv[1],len(sys.argv)>2)
