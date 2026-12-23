from probe import *
from stats import boot,write,measure
from replay import norm
def trial(n,seq,first):
    x=seq[:,:128];y=seq[:,-32:]
    p=Replay(n,x);project=p.project
    lp=lambda h:n.head(n.nf(h[:,-32:])).log_softmax(-1)
    loss=lambda z:-z.gather(-1,y.unsqueeze(-1)).squeeze(-1)
    ref=lp(p.true);ref_loss=loss(ref);prob=ref.exp()
    def replay(t,delta):
        def mod(r,u,z):
            out=project(r,u,z)
            return out+delta if r==t else out
        p.project=mod
        try:return lp(p.suffix({t:p.mem[t]}))
        finally:p.project=project
    def add(tag,z):
        a['loss_'+tag]=loss(z)-ref_loss
        a['kl_'+tag]=(prob*(ref-z)).sum(-1)
    a={'ref':ref_loss,'y':y};D={}
    for t in (5,6):
        k,f=p.mem[t];fo=p.mem[t-1][1]
        def read(value):return native_sdpa(p.q[t],k,torch.cat((p.v[0],value),-1),p.m[t])
        raw=read(f);old=read(fo);base=project(t,p.u[t],raw)
        d=project(t,p.u[t],old)-base;D[t]=d
        a[f'write{t}']=rms(d[:,-32:]);a[f'read{t}']=rms((old-raw)[:,:,-32:,128:])
        a[f'base{t}']=rms(base[:,-32:])
        z=lp(p.suffix({t:(k,fo)}));add(f'raw{t}',z)
        if first:
            e=(loss(replay(t,d))-loss(z)).abs().mean().item()
            print('direct vs write',t,e,flush=True);assert e<1e-4
    scale=torch.minimum(norm(D[5]),norm(D[6]))
    for t in [5,6]:
        for origin in [5,6]:
            vec=D[origin]*(scale/norm(D[origin]).clamp_min(1e-12))
            a[f'err{t}{origin}']=(norm(vec)-scale).abs().flatten(1).amax(1)
            assert a[f'err{t}{origin}'].max()<2e-5
            add(f'{t}{origin}',replay(t,vec))
    return npdict(a)
def stats():
    raw=dict(np.load(O/'cross.npz'));x={k:v.reshape(len(v),-1).mean(1,dtype=float) for k,v in raw.items() if k!='y'};rows=[]
    for k in ['read','write','base']:x[k+'_diff']=x[k+'5']-x[k+'6']
    for k in ['loss_','kl_']:
        for a,b in [('raw5','raw6'),('55','66'),('55','56'),('65','66'),('55','65'),('56','66')]:
            x[k+a+'_vs_'+b]=x[k+a]-x[k+b]
        x[k+'interaction']=x[k+'55_vs_56']-x[k+'65_vs_66']
    measure(boot(512),x,'cross',rows);write('cross.csv',rows)
@torch.no_grad()
def run():
    setup(122305);fr,total=torch.cuda.mem_get_info();assert fr>total*.7
    torch.cuda.set_per_process_memory_fraction(min(.45,18*2**30/total))
    n,_=load('full',1000)
    trial(n,data('pilot'),True)
    seq=gpu(np.load(O/'spec.npz')['ids']);assert seq.shape==(512,129)
    dst=O/'cross.npz';assert not dst.exists()
    res=[trial(n,seq[i:i+64],i==0) for i in range(0,len(seq),64)]
    merge(dst,res);print('saved',hashed(dst),torch.cuda.max_memory_allocated()/2**30)
if __name__=='__main__':
    if len(sys.argv)<2:run()
    stats()
