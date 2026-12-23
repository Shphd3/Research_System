"""A confirmation on unreused articles. Every split uses the same ranked principal axes."""
import itertools,sys
from probe import *
from query import prefix_norm,project,att
pairs=[(a,tuple(i for i in range(8) if i not in a)) for a in itertools.combinations(range(8),4) if a[0]==0]
def evaluate(n,seq,B,pilot):
    p=Replay(n,seq[:,:-1]);q=p.q[9];k,f=p.mem[9];v=torch.cat((p.v[0],f),-1)
    mask=p.m[9];m=mask[-32:];raw=q[:,:,-32:];base=att(raw,k,m)
    y=seq[:,-32:]
    x,src=p.snap[9][:2]
    def loss(h):return -n.head(n.nf(h[:,-32:])).log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
    def calc(q):
        h=x+p.project(9,p.u[9],native_sdpa(q,k,v,mask))
        z=h+n.tokmix_alpha_ffn[9]*n.tok_mixer_ffn(9,src)
        return loss(h+n.ffn(n.n2[9](z),9,n.shared_stage_map[9]))
    ref=loss(p.true)
    assert torch.equal(ref,calc(q))
    def tv(t):return .5*(att(t,k,m)-base).abs().sum(-1)
    result={'ref':ref,'y':y};errs=[]
    for i,(a,b) in enumerate(pairs[:1] if pilot else pairs):
        dirs=[B[:,:,z] for z in [a,b]]
        lens=[prefix_norm(k@d)[:,:,-32:] for d in dirs]
        ds=[project(raw,d)*(torch.minimum(*lens)/w.clamp_min(1e-12)).repeat_interleave(2,1)[...,None] for d,w in zip(dirs,lens)]
        mv=[tv(raw-u) for u in ds]; target=torch.minimum(*mv)
        for j,(u,m0) in enumerate(zip(ds,mv)):
            left=torch.zeros_like(target);right=torch.ones_like(target)
            for _ in range(20):
                alpha=(left+right)*.5
                low=tv(raw-u*alpha[...,None])<target
                left=torch.where(low,alpha,left);right=torch.where(low,right,alpha)
            new=q.clone()
            new[:,:,-32:]=raw-u*torch.where(m0==target,torch.ones_like(target),(left+right)*.5)[...,None]
            errs.append((tv(new[:,:,-32:])-target).abs().flatten(1).max(1).values)
            result[f'd{i}_{j}']=calc(new)-ref
        result[f'tv{i}']=target.mean(1)
    result['err']=torch.stack(errs).amax(0)
    assert result['err'].max()<3e-5
    return npdict(result)
@torch.no_grad()
def main():
    setup(122305)
    free,total=torch.cuda.mem_get_info();assert free>total*.70
    torch.cuda.set_per_process_memory_fraction(min(.45,18*2**30/total))
    n,_=load('base',61036)
    maps=np.load(O.parent/'1223_k_overlap/maps.npz')
    b=torch.as_tensor(np.concatenate([maps['hi7'],maps['lo7']],-1),device='cuda',dtype=torch.float32)
    assert torch.allclose(b.transpose(-2,-1)@b,torch.eye(8,device='cuda')[None],atol=2e-6)
    assert len(pairs)==35
    pilot=evaluate(n,data('pilot'),b,True);old=np.load(O.parent/'1223_k_overlap/pilot_tv.npz')
    for i,tag in enumerate(['hi','lo']):
        d=np.max(np.abs(pilot[f'd0_{i}']-old[f'9_{tag}_delta']))
        print('pilot',tag,d,flush=True);assert d<1e-4
    if os.getenv('PILOT'):return
    z=gpu(np.load(O/'spec.npz')['ids']);assert z.shape==(512,129)
    target=O/'contrast.npz';assert not target.exists()
    pieces=[];now=time.monotonic()
    for i in range(0,len(z),32):
        pieces.append(evaluate(n,z[i:i+32],b,False))
        print(i,time.monotonic()-now,pieces[-1]['err'].max(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    merge(target,pieces)
if __name__=='__main__':main()
