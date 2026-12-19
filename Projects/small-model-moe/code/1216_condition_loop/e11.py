"""P0 learning curves and P1 condition-specific reads. Prefix only."""
from common import *
from e11data import raw,inputs,verify,SEEDS,ARMS,CODE
from readout import Model,all_scores,fourth_cache,last_logits,prefix_masks,pick
from acquisition.evidence import events
def stats(pred,y):
    match=pred==y
    out={'n':len(match),'acc':float(match.mean())}
    for bit,axis in [(8,'branch'),(1,'item'),(4,'alias')]:
        a=np.arange(len(y));b=a^bit
        out[axis]=float((match&match[b]).mean())
        out[axis+'_change']=float((pred!=pred[b]).mean())
    return out
def tensor(x,device):return torch.as_tensor(x,device=device,dtype=torch.long)
@torch.no_grad()
def evaluate(m,d,dev,output=None,paired=True):
    m.eval()
    x,y=tensor(d['x'],dev),tensor(d['y'],dev)
    vals=[];sc=[]
    for z in x.split(384):
        if output is None: logits=m(z)
        else:
            logits,states=m(z,True)
            sc.append(torch.stack(all_scores(m,states),1))
        vals.append(logits)
    logits=torch.cat(vals)
    p=logits.argmax(1)
    assert torch.isfinite(logits).all()
    out=stats(p.cpu().numpy(),d['y']) if paired else {'n':len(y),'acc':float((p==y).float().mean())}
    out.update(nll=float(F.cross_entropy(logits,y)))
    if output is not None:
        s=torch.cat(sc)
        a,b=s[:,2],s[:,3]
        bmask=x[:,2:33:8]==x[:,2:33:8].gather(1,tensor(d['target'],dev)[:,None])
        t=tensor(d['target'],dev)
        hit=b.argmax(1)==t
        # Single-field arms can have one, two or four distinct branches and/or repeated codes.
        # The G/F contest has meaning ONLY on crossed two-by-two tables with four distinct codes.
        unique=(x[:,CODE].sort(-1).values.diff(dim=1)!=0).all(-1)
        two=(bmask.sum(1)==2)
        assert unique.all() or (~unique).all()
        assert two.all() or (~two).all()
        if unique.all():
            out.update(evidence=float(hit.float().mean()))
        if unique.all() and two.all():
            mk=prefix_masks(x,a)
            mask=mk['G'];retain=mask.gather(1,t[:,None])[:,0]
            assert (mask.sum(1)==2).all()
            g=pick(mask,b)==t
            f=pick(mk['F'],b)==t
            out.update(G=float(g.float().mean()),F=float(f.float().mean()),
                ideal=float((pick(bmask,b)==t).float().mean()),kept=float(retain.float().mean()),saved=int((g&~f).sum()),lost=int((~g&f).sum()))
            assert torch.all(~g|retain)
        np.savez_compressed(output,pred=p.cpu().numpy().astype('i2'),score=s.cpu().numpy(),gold=d['y'].astype('i2'),
             ptrue=logits.softmax(-1).gather(1,y[:,None])[:,0].cpu().numpy(),target=d['target'],table=d['table'],
             branch=d['branch'],obj=d['obj'],logits=logits[:,55:].cpu().numpy(),records=x[:,CODE].cpu().numpy().astype('i2'),
             branchpos=x[:,2:33:8].cpu().numpy().astype('i2'),objpos=x[:,4:33:8].cpu().numpy().astype('i2'))
    return out
def sched(k):
    if k<=32: return k*.001/32
    z=(k-32)/992 if k<=1024 else (k-1025)/(8192-1025)
    return .0001+.00045*(1+math.cos(math.pi*z))
def optimizer(m):
    return torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=0,betas=(.9,.95),eps=1e-8,foreach=False)
def take(d,n):
    return {k:v[:n] for k,v in d.items()}

def step_once(m,opt,x,y,batch,lr):
    m.train()
    opt.param_groups[0]['lr']=lr
    opt.zero_grad(set_to_none=True)
    logits=m(x[batch])
    loss=F.cross_entropy(logits,y[batch])
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    opt.step()
    return torch.stack((loss.detach(),norm))

@torch.no_grad()
def controls(m,tr,ev,arm,dev):
    x=tensor(ev['rare']['x'][:64],dev)
    orig,hs=m(x,True)
    _,check=last_logits(m,fourth_cache(m,hs))
    error=float((orig-check[:,0]).abs().max())
    assert error<1e-4 and torch.equal(orig.argmax(1),check[:,0].argmax(1))
    bad=take(ev['rare'],64);bad['y']=bad['y'].copy();bad['y'][0]=0
    try: verify(bad,arm,True)
    except AssertionError: pass
    else: raise AssertionError('did not reject injected label')
    bad=take(ev['rare'],64);bad['x']=bad['x'].copy();bad['x'][0,2]=0
    try: verify(bad,arm,True)
    except AssertionError:pass
    else:raise AssertionError('did not reject corrupted record')
    msk=prefix_masks(x,torch.zeros(64,4,device=dev))
    assert msk['G'][:,0].all() and msk['F'][:,0:2].all()
    assert tr['y'][:64].size==64 and (tr['y'][:64]>=0).all()
    return error
def train(dst,material,seed,arm,dev,smoke=False,spec=None):
    """Optional spec changes only separately registered extension arms."""
    tr,ev,digest=inputs(material,arm,seed) if spec is None else spec.inputs(material,arm,seed)
    factory=(lambda:Model(seed,arm)) if spec is None else lambda:spec.factory(seed,arm)
    rate=sched if spec is None else spec.sched
    rseed(seed)
    dst.mkdir(parents=True)
    x,y=tensor(tr['x'],dev),tensor(tr['y'],dev)
    m=factory().to(dev)
    init=m.digest()
    opt=optimizer(m)
    n=len(x)
    assert n==65536 and x.shape==(n,45)
    epochs=[np.arange(n),*[np.random.default_rng([seed,637,j]).permutation(n) for j in range(1,8)]]
    indices=tensor(np.concatenate(epochs).reshape(-1,64),dev)
    end=8 if smoke else 8192 if spec is None else spec.end
    milestones=[4,8] if smoke else ([1024,4096,8192] if spec is None else spec.milestones)
    small={a:take(ev[a],min(512,len(ev[a]['x']))) for a in ['regular','rare']}
    fit=take(tr,2048)
    meta=dict(seed=seed,arm=arm,initial=init,digest=digest,config=m.cfg.to_dict(),parameters=sum(v.numel() for v in m.parameters()),device=dev,end=end,counts={k:len(v['x']) for k,v in ev.items()})
    write(dst/'run.json',meta)
    trace=[];vals=[];history=[];scores={}
    start=time.monotonic()
    log=(dst/'updates.csv').open('w')
    print('step,valid_tokens,ce,grad_norm,lr',file=log)
    for k in range(1,end+1):
        vals.append(step_once(m,opt,x,y,indices[k-1],rate(k)))
        if k==1 or k%256==0 or k in milestones:
            batch=torch.stack(vals).cpu().numpy()
            assert np.isfinite(batch).all()
            for j,(loss,norm) in enumerate(batch,k-len(vals)+1):
                trace.append((64,rate(j),float(loss)))
                print(j,64*j,float(loss),float(norm),rate(j),sep=',',file=log)
            vals.clear();log.flush()
            if k==1 or k in milestones or k%1024==0:
                print('FIT',seed,arm,k,k*64,round(float(batch[:,0].mean()),5),round(time.monotonic()-start,2),flush=True)
        if k in milestones:
            ckpt(dst/f's{k}.pt',m,opt,k,digest,dict(lr=rate(k),epoch_order_seed=seed,arm=arm,epoch_steps=1024))
        if not smoke and k%256==0:
            r=dict(step=k,tokens=k*64)
            for a,d in small.items():
                vals0=evaluate(m,d,dev)
                r.update({a+'_'+key:v for key,v in vals0.items()})
            history.append(r)
            csvfile(dst/'curve.csv',history)
        if not smoke and (k==1024 or k==end):
            score={a:evaluate(m,ev[a],dev,dst/f'{a}_{k}.npz') for a in ('regular','rare')}
            score['train']=evaluate(m,fit,dev,None,False)
            scores[k]=score
            write(dst/f'result_{k}.json',score)
            print('TEST',seed,arm,k,*[round(score[v]['acc'],5) for v in ('train','regular','rare')],flush=True)
    log.close()
    elapsed=time.monotonic()-start
    assert len(trace)==end
    events(dst,trace,verify=smoke)
    if smoke:
        copy=factory().to(dev)
        opt2=optimizer(copy)
        idx=restore(dst/'s4.pt',copy,opt2,digest)
        for j in range(idx+1,9):
            restored=float(step_once(copy,opt2,x,y,indices[j-1],rate(j))[0])
            assert restored==trace[j-1][2],(trace[j-1],restored)
        assert copy.digest()==m.digest()
        meta.update(resume=True)
        if spec is None:meta.update(replay_error=controls(m,tr,ev,arm,dev))
        if spec is None:
            for field in ('rare','regular'):
                small_result=evaluate(m,take(ev[field],64),dev,dst/(field+'_smoke.npz'))
                assert ('G' in small_result)==(arm in ['J','JD','D'])
                assert ('evidence' in small_result)==(arm not in ['B','I','BD'])
        else:meta.update(spec.controls(m,tr,ev,arm,dev))
    write(dst/'done.json',dict(**meta,final=m.digest(),elapsed=elapsed,tokens=end*64,last_ce=trace[-1][2],stats=scores))
    return init
def run(spec=None):
    stage=sys.argv[1];smoke=stage=='smoke'
    root=Path(os.environ['OUT'])
    rank=int(os.environ.get('GPU_ID','0'))
    dev=setup()
    seeds=SEEDS if spec is None else spec.seeds
    arms=ARMS if spec is None else spec.arms
    loader=raw if spec is None else spec.raw
    if smoke: worlds=seeds['dev'][:1]
    elif stage=='dev':worlds=seeds['dev'][1:][rank::4]
    else:
        worlds=seeds['confirm'][rank::4]
        arms=jload(Path(__file__).with_name('gate.json'))['arms']
    for seed in worlds:
        mat=loader(seed,'dev' if smoke else stage)
        initials={}
        for arm in arms:
            initials[arm]=train(root/stage/str(seed)/arm,mat,seed,arm,dev,smoke,spec)
        if spec is None: assert len({v for a,v in initials.items() if a!='D'})==1
    print('DONE',stage,rank,worlds,flush=True)
if __name__=='__main__':run()
