"""Finite Bernoulli labels on full native prompts. Compress a batch to counts of identical events."""
from cards_data import *
BATCH=8192;STEPS=600
RATES=(4.e-5,3.2e-4,.00256,.00512)
RULES={'unified':'','shared':'','weighted':'','QK':'QK','V':'V','all':'QKV','Vhalf':'QKV','noBoost':'QKV'}
class Panel:
    def __init__(self,e,name):
        self.ix=e.ids[name]
        self.groups=e.fields['group'][self.ix]
        self.nc=int((self.groups==0).sum());self.nt=len(self.ix)-self.nc
        self.ix0=self.ix[:self.nc];self.ix1=self.ix[self.nc:]
        assert (self.groups[:self.nc]==0).all()
        assert (self.groups[self.nc:].view(8,-1)==torch.arange(1,9,device='cuda')[:,None]).all()
        self.pair=[e.stow(v) for v in (self.ix0,self.ix1)]
        self.logit=e.true_logit[self.ix].double()
        self.q=self.logit.sigmoid()
        self.H=F.softplus(self.logit)-self.logit*self.q
        self.P=np.r_[.8,np.tile(.1/np.arange(1,5)/np.sum(1/np.arange(1,5)),2)]
    def stream(self,key,n):
        p=np.r_[np.ones(self.nc)*.8/self.nc,np.repeat(self.P[1:]/(self.nt//8),self.nt//8)]
        q=self.q.cpu().numpy()
        joint=np.stack((p*(1-q),p*q),1).reshape(-1)
        assert abs(float(joint.sum())-1)<1e-12
        if key==0:y=np.broadcast_to(joint,(n,len(joint))).copy()
        else:
            rng=np.random.default_rng(key)
            counts=rng.multinomial(BATCH,joint,size=n)
            assert (counts.sum(1)==BATCH).all()
            y=counts/BATCH
        return torch.tensor(y.reshape(n,len(q),2),device='cuda',dtype=torch.float32)
    def risk(self,logit):
        x=logit.detach().double()
        loss=(F.softplus(x)-x*self.q-self.H).clamp_min(0)
        return torch.cat((loss[:,:self.nc].mean(1,keepdim=True),loss[:,self.nc:].reshape(len(x),8,-1).mean(-1)),1)
def rule(spec):
    values={}
    for b in 'QKV':
        flags=[b in RULES[tag] for tag,q,v in spec]
        r=torch.tensor([q if b!='V' else v for tag,q,v in spec],device='cuda')[:,None,None]
        mul=[(5 if tag=='weighted' or (flags[j] and tag!='noBoost') else 1)*(.5 if tag=='Vhalf' and b=='V' else 1.) for j,(tag,q,v) in enumerate(spec)]
        values[b]=r,torch.tensor(mul,device='cuda')[:,None,None],torch.tensor(flags,device='cuda')[:,None,None]
    return values
def start(e,spec):
    return [e.zero(len(spec)),e.zero(len(spec))]
def combine(e,pan,p):
    return torch.cat([e.forward(h,b) for b,h in zip(p,pan.pair)],1)
def advance(e,tr,p,r,cnt):
    g=[];ls=[];zs=[]
    for i,pp in enumerate(p):
        par={k:v.detach().requires_grad_() for k,v in pp.items()}
        z=e.forward(tr.pair[i],par)
        w=cnt[:tr.nc] if i==0 else cnt[tr.nc:]
        vec=(F.softplus(z)*w.sum(1)-z*w[:,1]).sum(1)
        gs=torch.autograd.grad(vec.sum(),list(par.values()))
        g.append(dict(zip(pp,gs)));ls.append(vec.detach());zs.append(z.detach())
    result=[{},{}]
    for k in 'QKV':
        step,m,sep=r[k]
        dc=step*g[0][k];dt=step*m*g[1][k]
        common=p[0][k]-(dc+dt)
        result[0][k]=torch.where(sep,p[0][k]-dc,common)
        result[1][k]=torch.where(sep,p[1][k]-dt,common)
    return result,torch.stack(ls,-1),torch.cat(zs,1)
def save(path,p,spec,key,t):
    torch.save(dict(parameters=p,settings=spec,seed=key,step=t,tokens=t*BATCH if key else 0,
       batch=BATCH if key else 'expectation',optimizer='SGD, no momentum',source=sha(WORK/'cards1/verified.json'),group=7),path)
def metrics(root,losses,j,spec,r,first=0):
    tag,q,v=spec[j];lrV=float(r['V'][0][j]*r['V'][1][j]);lrQ=float(r['Q'][0][j]*r['Q'][1][j]);label=tag+'_'+str(q)+'_'+str(v)
    wr=SummaryWriter(str(root/'tensorboard'/label),max_queue=5000)
    for at,(public,tail) in enumerate(losses[:,j]):
        step=at+1+first;tok=step*BATCH;obj=public+tail*(5 if tag=='weighted' else 1)
        for k,y,i in [('tokens/train_lm_loss',public+tail,tok),('updates/train_lm_loss',public+tail,step),
          ('tokens/train_total_loss',obj,tok),('updates/learning_rate',q,step),('progress/tokens_seen',tok,step),
          ('progress/optimizer_step',step,tok),('progress/effective_tokens_per_update',BATCH,step),
          ('updates/lr_v_public',v,step),('updates/lr_v_tail',lrV,step),
          ('updates/lr_qk_tail',lrQ,step)]:wr.add_scalar(k,float(y),i)
        if tag=='weighted':
            for pref,iii in (('tokens',tok),('updates',step)):
                for suffix,factor in (('raw',1.),('weighted',4.)):wr.add_scalar(f'{pref}/loss_component/tail_extra_{suffix}',float(tail*factor),iii)
    wr.close()
    assert event_check(root,label,len(losses)+first,BATCH)
def check(e,tr,dst):
    dst.mkdir()
    spec=[(t,.00032,.00032) for t in RULES]
    p=start(e,spec);r=rule(spec);seq=tr.stream(19212,3)
    u,l,z=advance(e,tr,p,r,seq[0])
    assert float((z-z[:1]).abs().max())<.0001
    # Re-expand a complete sampled batch after computing an ordinary per-prompt two-logit CE.
    uv={b:y.requires_grad_() for b,y in e.zero(1).items()}
    score=e.forward(e.stow(tr.ix),uv)[0]
    occ=torch.arange(2*len(score),device='cuda').repeat_interleave((seq[0].flatten()*BATCH).round().long())
    assert len(occ)==BATCH
    loss=F.binary_cross_entropy_with_logits(score[occ//2],(occ%2).float())
    grad=torch.autograd.grad(loss,list(uv.values()))
    diff=[float((u[0][b][0]+.00032*y[0]).norm()/(.00032*y[0].norm())) for b,y in zip('QKV',grad)]
    assert max(diff)<.001 and abs(float(loss)-float(l[0].sum()))<1e-5
    assert torch.equal(u[0]['Q'][0],u[1]['Q'][0]) and torch.equal(u[0]['V'][3],u[1]['V'][3])
    assert not torch.equal(u[0]['Q'][3],u[1]['Q'][3])
    save(dst/'first.pt',u,spec,19212,1)
    t,x,y=advance(e,tr,u,r,seq[1])
    h=torch.load(dst/'first.pt',weights_only=False,map_location='cuda')
    a,b,c=advance(e,tr,h['parameters'],rule(h['settings']),tr.stream(h['seed'],3)[h['step']])
    err=max(float((a[i][k]-t[i][k]).abs().max()) for i in range(2) for k in 'QKV')
    assert err<1.e-6 and h['tokens']==BATCH
    metrics(dst,l[None].cpu().numpy(),0,spec,r)
    metrics(dst,b[None].cpu().numpy(),0,spec,r,1)
    dump(dst/'pass.json',dict(count=BATCH,loss=float(loss),grad=diff,restore=err,targets=2*BATCH,labels='next-token binary CE, red versus blue'))
def trial(e,tr,ev,dst,spec,key,n):
    dst.mkdir()
    tick=time.time();p=start(e,spec);r=rule(spec)
    draws=tr.stream(key,n);fit=[];hold=[];loss=[];details=[]
    for t in range(n):
        logits=combine(e,ev,p)
        hold.append(ev.risk(logits));details.append(logits)
        p,l,log=advance(e,tr,p,r,draws[t])
        loss.append(l);fit.append(tr.risk(log))
        if t in (99,299):save(dst/f'step{t+1}.pt',p,spec,key,t+1)
    final=combine(e,ev,p)
    hold.append(ev.risk(final));details.append(final)
    fit.append(tr.risk(combine(e,tr,p)))
    vals=[torch.stack(x).cpu().numpy() for x in (fit,hold,loss,details)]
    assert all(np.isfinite(x).all() for x in vals)
    np.savez_compressed(dst/'results.npz',fit=vals[0],hold=vals[1],train=vals[2],logit=vals[3],samples=draws.cpu().numpy())
    if key:
        from local_records import stage
        for j in range(len(spec)):stage(dst,lambda local: metrics(local,vals[2],j,spec,r))
    save(dst/'final.pt',p,spec,key,n)
    dump(dst/'receipt.json',dict(n=n,spec=spec,seed=key,positions=n*BATCH if key else 0,batch=BATCH if key else 0,peak=torch.cuda.max_memory_allocated(),
             wall=time.time()-tick,sha=sha(dst/'results.npz'),params=sha(dst/'final.pt')))
    note(dst.name,'done',n,len(spec),round(time.time()-tick,1))
    return vals[1]
def select(r):
    results=[];spec=[]
    for tag in ('unified','shared','weighted','QK','V','all'):
        a=[z for z in r if z['tag']==tag or tag=='unified' and z['tag']=='shared' and z['q']==z['v']]
        o=min(a,key=lambda z:(max(z['public']-.001,0),z['time'] if z['time']>=0 else 1e9,z['maxrisk'],z['q']+z['v']))
        results.append(o);spec.append((tag,o['q'],o['v']))
    for nm in ['Vhalf','noBoost']:spec.append((nm,o['q'],o['v']))
    return spec,results
def run(dst,testonly=False):
    d=WORK/dst;d.mkdir()
    seed(19214);e=engine('cards1')
    tr,dev,test=[Panel(e,k) for k in ('train','dev','test')]
    dump(d/'inputs.json',dict(src=sha(Path(__file__)),implementation=sha(Path(__file__).with_name('cards_data.py')),
         identity=sha(WORK/'cards1/features.pt'),device=torch.cuda.get_device_name(),ntrain=len(tr.ix),nval=len(dev.ix),nheld=len(test.ix)))
    check(e,tr,d/'smoke')
    if testonly:return
    grid=[]
    for task in ('shared','weighted','QK','V','all'):
        spec=[(task,q,v) for q,v in product(RATES,RATES)]
        for num in range(2):
            a=spec[num*8:num*8+8]
            results=trial(e,tr,dev,d/('dev_'+task+str(num)),a,19211,STEPS)
            for j,(tag,q,v) in enumerate(a):
                public=float(results[:,j,0].max());worst=results[:,j,1:].max(1)
                valid=np.where(np.convolve((worst<=.01).astype(int),np.ones(100),'valid')==100)[0]
                grid.append(dict(tag=tag,q=q,v=v,public=public,time=int(valid[0]) if len(valid) else -1,maxrisk=float(worst[-100:].mean())))
    fcsv(d/'search.csv',grid)
    spec,winners=select(grid);dump(d/'selected.json',dict(chosen=spec,details=winners))
    note('locked',spec)
    for key in [0]+list(range(19221,19229)):trial(e,tr,test,d/str(key),spec,key,STEPS)
    dump(d/'done.json',dict(n=STEPS,labels=STEPS*BATCH,seeds=8,states=len(spec),population=1))
if __name__=='__main__':run(sys.argv[1],len(sys.argv)>2)
