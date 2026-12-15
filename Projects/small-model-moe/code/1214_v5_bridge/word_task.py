"""E07. Surnames, professions and instruction are visible; the answer index never enters scores."""
from paired import *
from code_events import code_check,code_events
from word_features import loadgen
from collections import Counter
FAMILY=['train','dev','test','paraphrase'];TYPES=['common','ignore','joint'];N=256
WARM=[.001,.003,.008]
class Table:
    def __init__(self,rep,split):
        self.split=split
        bank=np.load(WORK/'field2/bank.npz')
        n=FAMILY.index(split);h=bank[rep]
        self.rid=bank['record'][n]-192*n;self.qid=bank['query'][n]-400*n
        assert self.rid.min()==0 and self.rid.max()==191 and self.qid.min()==0 and self.qid.max()==399
        self.x=torch.as_tensor(h[192*n:192*n+192],device='cuda')
        self.u=torch.as_tensor(h[768+400*n:768+400*n+400],device='cuda')
        self.rep=rep;self.n=n
    def panel(self,key,nc=1024,each=64):
        return draw(self,key,0,0,counts=(nc,each))
def draw(tab,key,t,n,prob=.05,counts=None,noz=False):
    # Each (key, t) addresses a self-contained stream. Reload never needs skipped draws.
    rng=np.random.default_rng([key,t])
    if counts is None:
        k=np.where(rng.random(n)<prob,rng.integers(1,3,n),0)
        w=1/np.arange(1,13);p=rng.choice(12,n,p=w/w.sum())
        s=rng.integers(0,4,n)
    else:
        nc,each=counts
        k=np.repeat([0,1,2],[nc,each*12,each*12])
        p=np.r_[rng.integers(0,12,nc),np.tile(np.repeat(np.arange(12),each),2)]
        n=len(k);s=np.arange(n)%4
    i1=k==1;i2=k==2;c=k==0
    a=rng.integers(0,3,(n,32));a+=a>=s[:,None]
    a[~i1,0]=s[~i1];a[i1,1:5]=s[i1,None];a[i2,1:4]=s[i2,None]
    b=rng.integers(0,11,(n,32));b+=b>=p[:,None]
    b[c]=rng.integers(0,12,(c.sum(),32));b[~c,0]=p[~c];b[i2,4:7]=p[i2,None]
    perm=rng.permuted(np.broadcast_to(np.arange(32),(n,32)),axis=1)
    a,b=[np.take_along_axis(d,perm,1) for d in (a,b)]
    y=(perm==0).argmax(1)
    rid=tab.rid[a,b,rng.integers(0,4,(n,32))]
    qid=tab.qid[k,s,p,rng.integers(0,4,n)]
    # Exact target positions checked against visible filters. No synthetic ID is exposed to Q, K or V.
    sel=(c[:,None]|(b==p[:,None]))&(i1[:,None]|(a==s[:,None]))
    assert np.all(sel.sum(1)==1) and np.array_equal(y,sel.argmax(1))
    assert np.all((a[~c]==s[~c,None]).sum(1)==4)
    assert np.all((b[i2]==p[i2,None]).sum(1)==4) and np.all((b[i1]==p[i1,None]).sum(1)==1)
    assert np.all((a[i1]==s[i1,None])[np.arange(i1.sum()),y[i1]]==0)
    # The hash uses the rendered query index and first candidate text, independent of the code.
    route=((qid*15731+rid[:,0]*31337+rid[:,-1]*1021+2371)%1009<50)
    arr=dict(rid=rid,qid=qid,y=y,k=k,p=p,sel=qid[:,None]*192+rid,route=route.astype(int))
    if counts:
        arr.update(s=s,rec_s=a,rec_p=b)
    tns={u:torch.as_tensor(v,device='cuda') for u,v in arr.items()}
    if not counts and not noz:
        g=torch.Generator(device='cuda');g.manual_seed((key<<28)+t)
        tns['z']=torch.randint(0,2,(n,32,32),device='cuda',generator=g,dtype=torch.float32).mul_(2).add_(-1)
    return tns
def init(n):
    gen=torch.Generator(device='cuda');gen.manual_seed(17101)
    return {b:torch.empty(1,96,64,device='cuda').uniform_(-1/np.sqrt(96),1/np.sqrt(96),generator=gen).repeat(n,1,1) for b in 'QK'}|{'V':torch.eye(32,device='cuda')[None].repeat(n,1,1)}
def score_matrix(tab,p,ablate=None):
    u=tab.u
    if ablate=='surname':u=u.clone();u[:,:32]=0.;u[:,64:]=0.
    if ablate=='role':u=u.clone();u[:,64:]=0.
    if ablate=='job':u=u.clone();u[:,32:64]=0.
    q=u@p['Q'];k=tab.x@p['K']
    return q@k.transpose(-1,-2)/8.
def scores(tab,b,p,ablate=None):
    sc=score_matrix(tab,p,ablate)
    return sc.flatten(1).index_select(1,b['sel'].flatten()).view(len(sc),-1,32)
def loss(a,v,b):
    z=b['z']
    code=z[torch.arange(len(z),device='cuda'),b['y']]
    r=torch.einsum('anc,ncd->and',a,z)
    return .5*(torch.bmm(r,v)-code).square().mean(-1)
def exact(a,v,b):
    j=a.gather(-1,b['y'][None,:,None].expand(len(a),-1,1)).squeeze(2)
    correct=a.argmax(2)==b['y']
    frob=v.square().sum((1,2))[:,None]/32
    tr=v.diagonal(dim1=1,dim2=2).mean(-1)[:,None]
    val=.5*(1.-2*tr*j+a.square().sum(-1)*frob)
    return torch.stack((val,correct.float(),j),2)
def inspect_groups(obs,nc,each):
    z=obs[:,:nc].mean(1,keepdim=True)
    if not each:return z
    return torch.cat([z,obs[:,nc:].reshape(len(obs),24,each,3).mean(2)],dim=1)
def clone(p):return {b:y.detach().clone() for b,y in p.items()}
def warm_step(tab,spec,par,opt,batch):
    x={b:y.detach().requires_grad_() for b,y in par.items()}
    a=scores(tab,batch,x).softmax(-1)
    l=loss(a,x['V'],batch).mean(1)
    g=torch.autograd.grad(l.sum(),list(x.values()))
    s=opt['t']+1;res={};new=dict(t=s,m={},v={})
    for (b,y),z in zip(par.items(),g):
        m=new['m'][b]=.9*opt['m'][b]+.1*z
        v=new['v'][b]=.999*opt['v'][b]+.001*z.square()
        res[b]=y*(1.-spec*.01)-spec*(m/(1-.9**s))/((v/(1-.999**s)).sqrt()+1e-8)
    return res,new,l.detach()
def adam(p):
    return dict(t=0,m={b:torch.zeros_like(x) for b,x in p.items()},v={b:torch.zeros_like(x) for b,x in p.items()})
def savewarm(path,rep,par,opt,lr,t,key):
    torch.save(dict(rep=rep,model=par,optimizer=opt,lr=lr,step=t,targets=t*N,seed=key,counter=t+1,batch=N,source=sha(WORK/'field2/bank.npz')),path)
def audit(tab,d):
    d.mkdir()
    b=draw(tab,113,1,512,.7)
    p=init(1);p={k:v.double().requires_grad_() for k,v in p.items()}
    u,x=tab.u,tab.x
    tab.u,tab.x=u.double(),x.double()
    z=b['z']=b['z'].double()
    A=scores(tab,b,p)
    qb=(tab.u[b['qid']]@p['Q'][0]);kb=tab.x[b['rid']]@p['K'][0]
    D=(qb[:,None,:]*kb).sum(-1)/8
    expected=loss(D[None].softmax(-1),p['V'],b)
    native=loss(A.softmax(-1),p['V'],b)
    v1=torch.autograd.grad(native.mean(),list(p.values()))
    v2=torch.autograd.grad(expected.sum()/len(z),list(p.values()))
    diffs=[float((a-c).norm()/c.norm()) for a,c in zip(v1,v2)]
    assert max(diffs)<1.e-8
    with torch.no_grad():
        a=A.softmax(-1)
        analytic=exact(a,p['V'],b)[0,:,0]
        lv=[]
        for i in range(256):
            z.random_(0,2).mul_(2).add_(-1)
            lv.append(loss(a,p['V'],b)[0])
        noisy=torch.stack(lv)
        mean_delta=[]
        for k in range(3):
            sel=b['k']==k
            assert sel.sum()>=100
            var=(noisy-analytic)[:,sel].mean(1)
            err=abs(var.mean().item());se=var.std().item()/16
            assert err<6*se+1e-7
            mean_delta.append([int(sel.sum()),err,se])
    tab.u,tab.x=u,x
    s=init(3);rates=torch.tensor(WARM,device='cuda')[:,None,None]
    y,r,l=warm_step(tab,rates,s,adam(s),draw(tab,117,1,N,0))
    savewarm(d/'warm.pt',tab.rep,y,r,WARM,1,117)
    z,o,h=warm_step(tab,rates,y,r,draw(tab,117,2,N,0))
    re=torch.load(d/'warm.pt',map_location='cuda',weights_only=False)
    zz,oo,hh=warm_step(tab,rates,re['model'],re['optimizer'],draw(tab,re['seed'],re['counter'],N,0))
    diff=max(float((z[b]-zz[b]).abs().max()) for b in 'QKV')
    assert diff<1.e-6 and re['targets']==N
    code_events(d,[l[0].item()],WARM[0],N,label='smoke')
    code_events(d,[hh[0].item()],WARM[0],N,label='smoke',start=1)
    assert code_check(d,'smoke',2,N)
    dump(d/'verify.json',dict(grad_relative=diffs,risk_by_kind=mean_delta,reloaded=diff,steps=2,effective_targets=2*N,units='one query = one complete code target, not a language token'))
def warmup(dst,rep):
    d=dst/rep;d.mkdir()
    tr=Table(rep,'train');dev=Table(rep,'dev')
    seed(17102)
    audit(tr,d/'smoke')
    tab=dev.panel(17103,nc=1024,each=64)
    rates=torch.tensor(WARM,device='cuda')[:,None,None]
    p=init(3);opt=adam(p)
    arr=[];metrics=[];key=17104;start=time.time();win=None
    for t in range(2501):
        if t%16==0 or t==2500:
            a=scores(dev,tab,p).softmax(-1)
            result=inspect_groups(exact(a,p['V'],tab),1024,64).cpu().numpy()
            for j,lr in enumerate(WARM):
                risk,acc,mass=result[j,0]
                extra=result[j,1:,0].max()
                metrics.append(dict(representation=rep,step=t,lr=lr,public=risk,correct=acc,mass=mass,ignore=result[j,1:13,0].mean(),
                    joint=result[j,13:,0].mean(),worst=extra))
                if risk<=.01 and acc>=.99 and extra>.01 and win is None:
                    win=dict(rep=rep,lr=lr,row=j,step=t,common=float(risk),top1=float(acc),max_tail=float(extra),
                              update_rule='AdamW beta 0.9,0.999 wd .01',targets=t*N)
                    savewarm(d/'accepted.pt',rep,p,opt,WARM,t,key)
                    np.save(d/'accepted.npy',result[j])
            if win or t==2500:break
        p,opt,z=warm_step(tr,rates,p,opt,draw(tr,key,t+1,N,0))
        arr.append(z)
    vals=torch.stack(arr).cpu().numpy()
    assert np.isfinite(vals).all()
    for j,lr in enumerate(WARM):
        code_events(d,vals[:,j],lr,N,label=str(lr))
        code_check(d,str(lr),t,N)
    np.save(d/'loss.npy',vals);fcsv(d/'logs.csv',metrics)
    if not win:savewarm(d/'final.pt',rep,p,opt,WARM,t,key)
    res=dict(rep=rep,accepted=win,steps=t,max_accuracy=float(max(r['correct'] for r in metrics)),
          min_risk=float(min(r['public'] for r in metrics)),seconds=time.time()-start,device=torch.cuda.get_device_name())
    dump(d/'end.json',res)
    note('warm result',res)
    return res
if __name__=='__main__':
    seed()
    d=WORK/sys.argv[1];d.mkdir()
    dump(d/'inputs.json',dict(code=sha(Path(__file__)),data=sha(WORK/'field2/bank.npz'),words=sha(WORK/'field2/texts.json'),selection='span>fixed>last'))
    if len(sys.argv)>2:audit(Table('span','train'),d/'audit')
    else:
        found=[warmup(d,rep) for rep in ('span','fixed','last')]
        dump(d/'result.json',dict(primary=next((z['rep'] for z in found if z['accepted']),None),all=found))
