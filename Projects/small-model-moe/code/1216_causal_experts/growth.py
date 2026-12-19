"""A child opens only after a prefix-dependent residual direction predicts later gradients.

No target or feature labeling at evaluation. A training-only projection pair is
fitted online. Its scores are evaluated *before* learning from the current batch.
New leaves copy weights and Adam moments; only their small, opposite gate
perturbations distinguish them at birth. No optimizer is involved in evaluation.
"""
import math,torch
import torch.nn.functional as F
from torch import nn

def normalize(x):
    return F.normalize(x,dim=-1,eps=1.e-8)

def init_growth(m,mode):
    m.growth_mode=mode
    if mode=='static':return
    if mode not in ('grow','replay','clock','flatgrow','flatreplay','autotop','topreplay'):
        raise ValueError(mode)
    assert m.intra_layers
    n=len(m.intra_layers)
    d=m.intra_routers[0].weight.size(-1)
    m.fair_live[:,2:]=False
    m.register_buffer('birth_step',torch.zeros((),dtype=torch.long))
    m.register_buffer('birth_dir',normalize(torch.stack([r.weight.detach().clone() for r in m.intra_routers])))
    m.register_buffer('birth_err',torch.zeros(n,4,m.dim))
    m.register_buffer('birth_stats',torch.zeros(n,4,5))  # n, normalized covariance, squared, positive, mass
    m.register_buffer('birth_events',torch.zeros(n,2,10)) # [L, child, event fields]
    m.register_buffer('birth_seq',torch.zeros(n,2,2,dtype=torch.long))
    m.register_buffer('birth_fixed',torch.zeros(n,2,2,dtype=torch.long))
    m.register_buffer('birth_config',torch.tensor([16,64,32],dtype=torch.long))
    m.fair_watch=True
    m.watch_until_full=True

def setup(m,steps,smoke,source=None):
    if not hasattr(m,'birth_step'):return
    # No Python counter shared across models. On restart derive everything from saved tensors.
    window,earliest,interval=(2,2,2) if smoke else (16,max(48,math.ceil(.06*steps/16)*16),max(32,math.ceil(.08*steps/16)*16))
    m.birth_config.copy_(m.birth_config.new_tensor([window,earliest,interval]))
    if m.growth_mode in ('replay','flatreplay','topreplay'):
        if source is None:raise ValueError('Replay requires actual reference split steps')
        ref=m.birth_fixed.new_tensor(source)
        assert ref.shape==m.birth_fixed.shape
        m.birth_fixed.copy_(ref)
    sync(m)

def sync(m):
    if not hasattr(m,'birth_step'):return
    m.fair_watch=not bool(m.fair_live.all())
    m.watch_until_full=m.fair_watch
    m.growth_index=int(m.birth_step)
    m.growth_schedule=m.birth_config.tolist()

def summary(m):
    if not hasattr(m,'birth_step'):return None
    keys=['step','parent','child','n_batches','avg_cov','se','positive','weight','tilt_norm','studentized']
    events=[[dict(zip(keys,a))for a in layer if a[0]>0] for layer in m.birth_events.tolist()]
    return dict(mode=m.growth_mode,window_earliest_interval=m.birth_config.tolist(),sequence=m.birth_seq.tolist(),
                live=m.fair_live.tolist(),events=events)

@torch.no_grad()
def measure(m,j,trace):
    """Per-leaf partial least squares with centered errors and a sequential test."""
    x=trace['key'].detach().float().flatten(0,1)
    mask=trace['mask'].detach().flatten(0,1).float()
    out=trace['out']
    if out.grad is None:raise RuntimeError('Missing downstream gradient')
    # Treat direction separately from magnitude; repeatable improvement, not one outlier.
    g=normalize(-out.grad.detach().float().flatten(0,1))
    w=mask*trace['gate'].detach().flatten(0,1).float()
    if m.growth_mode not in ('autotop','topreplay'):
        w[:,0]=0.
    mass=w.sum(0)
    w=w/mass.clamp_min(1.e-8)
    raw=x@m.birth_dir[j].T
    s=raw.tanh()
    s=s-(s*w).sum(0)
    z=g@normalize(m.birth_err[j]).T
    z=z-(z*w).sum(0)
    # Matched covariance. All directions here are from older batches.
    cov=(s*z*w).sum(0)
    denom=(((s*s*w).sum(0))*((z*z*w).sum(0))).sqrt().clamp_min(1.e-8)
    score=(cov/denom).clamp(-1,1)
    ok=(mass>=max(4.,.005*len(x)))&(m.birth_err[j].norm(dim=-1)>0)
    delta=torch.stack([torch.ones_like(score),score,score.square(),(score>0).float(),mass/len(x)],1)
    m.birth_stats[j].add_(delta*ok[:,None])
    # Fit future directions only after accumulating the current evaluation.
    vec=(w*s).T@g
    nxt=(w*z).T@x
    good=mass[:,None]>0
    dim=normalize(.88*m.birth_dir[j]+.12*normalize(nxt))
    err=.88*m.birth_err[j]+.12*normalize(vec)
    m.birth_dir[j].copy_(torch.where(good,dim,m.birth_dir[j]))
    m.birth_err[j].copy_(torch.where(good,err,m.birth_err[j]))

def loc(m,j,k):
    assert 0<=k<4
    block=m.blocks[m.intra_layers[j]].ffn if k<2 else m.intra_extra_ffns[j]
    half=block.hidden_dim//2
    return block,slice((k%2)*half,(k%2+1)*half)

@torch.no_grad()
def copy_slice(opt,src,sindex,dst,dindex):
    dst[dindex].copy_(src[sindex])
    if opt is None:return
    for key in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
        if key in opt.state.get(src,{}):
            if key not in opt.state.get(dst,{}):raise RuntimeError(f'Missing destination optimizer state {key}')
            opt.state[dst][key][dindex].copy_(opt.state[src][key][sindex])

@torch.no_grad()
def split(m,opt,j,src,dst,w,amount=.04):
    """The common expert and all unrelated siblings are untouched."""
    assert src!=dst and dst in [2,3]
    a,l=loc(m,j,src);b,r=loc(m,j,dst)
    for p in ['w_gate','w_up']:
        copy_slice(opt,getattr(a,p).weight,l,getattr(b,p).weight,r)
    copy_slice(opt,a.w_down.weight,(slice(None),l),b.w_down.weight,(slice(None),r))
    q=m.intra_routers[j].weight
    copy_slice(opt,q,src,q,dst)
    eps=amount*normalize(w.float())
    q[dst].add_(eps);q[src].sub_(eps)
    m.fair_live[j,dst]=True
    m.birth_dir[j,dst]=normalize(q[dst])
    m.birth_dir[j,src]=normalize(q[src])
    m.birth_err[j,dst].zero_();m.birth_err[j,src].zero_()
    return float(eps.norm())

@torch.no_grad()
def after_step(m,opt):
    if not getattr(m,'watch_until_full',False):return
    assert len(m.fair_trace)==len(m.intra_layers)
    m.birth_step.add_(1)
    m.growth_index+=1
    step=m.growth_index
    window,earliest,interval=m.growth_schedule
    for j,r in enumerate(m.fair_trace):
        measure(m,j,r)
    m.fair_trace=[]
    if step%window:return
    # Transfer a few scalars once per observation window, not per token or update.
    stats=m.birth_stats.cpu().tolist()
    current=m.fair_live.cpu().tolist()
    sequence=m.birth_seq.cpu().tolist()
    ref=m.birth_fixed.cpu().tolist()
    m.birth_stats.zero_()
    if step<earliest:return
    for j,live in enumerate(current):
        dst=sum(live)
        if dst==4:continue
        if dst>2 and step-sequence[j][0][0]<interval:continue
        candidates=[]
        precommitted=m.growth_mode in ('replay','flatreplay','topreplay')
        for src,(n,s,ss,hits,mass) in enumerate(stats[j]):
            if not live[src] or (not src and m.growth_mode not in ('autotop','topreplay')):continue
            mu=s/max(1,n)
            se=math.sqrt(max(0.,ss-s*mu)/(max(1,n-1)*max(n,1)))
            t=mu/max(se,1.e-5)
            fraction=mass/max(n,1)
            # Small deterministic exercise of state transitions in smoke only.
            ok=(window<=2 or (n>=.75*window and hits>=.75*n and t>=3. and mu>.005))
            if precommitted:ok=(ref[j][dst-2]==[step,src])
            if m.growth_mode=='clock':ok=(src==1)
            if ok:candidates.append((mu*math.sqrt(fraction),-src,[n,mu,se,hits,fraction,t]))
        if not candidates:continue
        _,neg,meta=max(candidates);src=-neg
        # Unused gate rows have never received a task gradient. A seeded
        # untrained direction is the random matched-schedule control.
        w=(m.intra_routers[j].weight[dst] if precommitted or m.growth_mode=='clock'
           else m.birth_dir[j,src]).detach().clone()
        amount=split(m,opt,j,src,dst,w)
        event=[step,src,dst,*meta[:-1],amount,meta[-1]]
        m.birth_events[j,dst-2]=m.birth_events.new_tensor(event)
        m.birth_seq[j,dst-2]=m.birth_seq.new_tensor([step,src])
    if bool(m.fair_live.all()):
        m.watch_until_full=False
        m.fair_watch=False

def paired_parent(arm):
    for a,b in [('replay','grow'),('flatreplay','flatgrow'),('topreplay','autotop')]:
        needle='fair_'+a+'_'
        if needle in arm:return arm.replace(needle,'fair_'+b+'_',1)
    return None
