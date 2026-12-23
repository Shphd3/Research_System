import torch,time,itertools,collections,sys,gc,os
import torch.nn.functional as F
from sources import *
from tasks import work
import probe,engine
from engine import setup,save,gpu
from probe import Replay
def init():
    assert torch.cuda.device_count()==1
    free,total=torch.cuda.mem_get_info()
    print('GPU',torch.cuda.get_device_name(),free,total,torch.__version__,flush=True)
    assert free>.70*total
    torch.cuda.set_per_process_memory_fraction(min(.45,18*1024**3/total))
    setup(1223)
    torch.set_num_threads(2);torch.set_grad_enabled(False)
def load(a,s):
    check(f'h21_{a}_{s}',ck(a,s))
    assert sha(ck(a,s).parent.parent/'src/v7_arch.py')==json.load(open(ck(a,s).parent/'config.json'))['source_sha256']['v7_arch.py']
    if a in ['nomix','unet2']:
        n,fn=engine.load(a,s)
        n.requires_grad_(False)
        def f(n,x):
            fn.__globals__['last']=torch.full((len(x),),x.shape[1]-1,dtype=torch.long,device=x.device)
            return fn(n,x)[7]
    else:
        probe.paths['read8_v7_base_061036' if s==61036 else f'wm_{a}_{s}']=ck(a,s)
        n,f=probe.load(a,s)
    assert not n.training and all(not p.requires_grad for p in n.parameters())
    import stable21;stable21.apply(n)
    return n,f
class Batch:
    def __init__(self,rows,requests,idx):
        self.idx=idx
        a=[rows[j] for j in idx]
        w=max(len(it[0]) for it in a)
        if w%2:w+=1
        assert w<=256
        m=np.full((len(a),w),50256,np.int32)
        for i,r in enumerate(a):m[i,:len(r[0])]=r[0]
        self.x=gpu(m);self.end=gpu([r[1] for r in a]);self.stem=gpu([r[2] for r in a])
        self.ii=torch.arange(len(idx),device='cuda')
        self.ei=np.array([r[3] for r in a],np.int32)
        q=np.asarray([(k,t,v,j) for k,i in enumerate(idx) for t,v,j in requests[i]],np.int64)
        self.k,self.t,self.v=map(gpu,q.T[:3]); self.targets=q[:,3]
        assert (self.t<=self.x.shape[1]-1).all()
    def score(self,n,h):
        y=h[self.k,self.t]
        logits=n.head(n.nf(y)).float()
        lp=logits.log_softmax(-1)
        return lp.gather(1,self.v[:,None]).squeeze(-1).cpu().numpy()
class Tasks:
    def __init__(self,d,m='plain',fold='hold'):
        self.ex,self.r,req,ptr=work(d,m,fold)
        self.req=collections.defaultdict(list)
        for i,t,v,j in req:self.req[i].append((t,v,j))
        self.ptr=np.array(ptr)
        self.d=d; self.mode=m;self.fold=fold
    def batches(self,limit=6300):
        length=np.array([len(z[0]) for z in self.r])
        ix=np.argsort(length,kind='stable')
        i=0
        while i<len(ix):
            j=min(len(ix),i+240)
            while length[ix[j-1]]*(j-i)>limit:j-=1
            yield Batch(self.r,self.req,ix[i:j])
            i=j
    def empty(self):return np.zeros(len(self.ex)*2,np.float64)
    def meta(self):
        return {'g':np.array([v[0] for v in self.ex]), 'fam':np.array([v[1] for v in self.ex]),'w':np.array([v[2] for v in self.ex]),'order':np.array([v[3] for v in self.ex])}
def validate(n,f,a,b,ref,test_pad=True):
    err=[0.,0.,0.]
    if a in ['base','l5','l8','full']:
        p=Replay(n,b.x)
        err[0]=(p.true-ref).abs().max().item()
        site=6
        h=p.suffix({site:p.mem[site]})
        err[1]=(h-p.true).abs().max().item()
        del p,h
        assert max(err)<1e-4,err
    if test_pad:
        # Right padding/suffix must not affect state at the question, same shape.
        altered=torch.where(torch.arange(b.x.size(1),device='cuda')[None,:]>b.end[:,None],(b.x+811)%50000,b.x)
        y=f(n,altered)
        dif=(y[b.ii,b.end]-ref[b.ii,b.end]).abs().max().item()
        err[2]=dif
        # routing ties can alter floating order slightly; never silently relax tolerance
        assert dif<1e-4,err
    print('identity,sham,future',err,flush=True)
    return err
def key(a,s):return f'{a}_{s:06}'
def path(a,s,d,m='plain',fold='hold'):
    return J/f'p0_{key(a,s)}_{d}_{m}_{fold}.npz'
def p0(n,f,a,s,d,m='plain',fold='hold'):
    start=time.monotonic()
    dest=path(a,s,d,m,fold)
    if dest.exists():
        with np.load(dest) as z:assert np.isfinite(z['lp']).all()
        print('exists',dest.name,flush=True);return
    task=Tasks(d,m,fold);buf=task.empty()
    n_batches=0
    for i,b in enumerate(task.batches()):
        h=f(n,b.x)
        if i==0:err=validate(n,f,a,b,h)
        np.add.at(buf,b.targets,b.score(n,h))
        n_batches+=1
        del h
    lp=buf.reshape(-1,2)
    assert np.isfinite(lp).all() and (lp<=1.e-6).all()
    save(dest,dict(lp=lp,errs=err,**task.meta()))
    print('saved',dest.name,'rows',len(lp),len(task.r),n_batches,'secs',round(time.monotonic()-start,2),'gpuGB',round(torch.cuda.max_memory_allocated()/1.e9,2),flush=True)
def points(spec):
    for a in spec.split(','):
        if ':' in a:
            arm,steps=a.split(':');yield from [(arm,int(s)) for s in steps.split('+')]
        else:
            for s in STE[a]:
                if ck(a,s).is_file():yield a,s
@torch.no_grad()
def run(spec,tasks):
    init()
    for a,s in points(spec):
        ds=[x.split(':') for x in tasks.split(',')]
        if all(path(a,s,*d).exists() for d in ds):continue
        start=time.monotonic()
        n,f=load(a,s)
        print('load seconds',time.monotonic()-start,flush=True)
        for item in ds:p0(n,f,a,s,*item)
        del n,f; gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
