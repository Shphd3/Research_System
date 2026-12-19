"""Test whether a conditional update direction predicts subsequent batches.

All gradient probes use the current loss and the preexisting prefix-conditioned gates.
The decision made after step t can open an update only at t+1. No labels enter inference.
"""
import torch
from torch.nn import functional as F

def install_fork(m):
    if not hasattr(m,'fork_live'):return m
    def reg(key,t):m.register_buffer('fork_'+key,t)
    reg('updates',torch.zeros((),dtype=torch.long))
    reg('when',m.fork_live.long())
    reg('period',torch.tensor(16,dtype=torch.long))
    reg('ema',torch.zeros_like(m.operator_a[1:]))
    reg('acc',torch.zeros(3,3)) # sum, sum of squares, count positive
    reg('checked',torch.zeros(3,dtype=torch.long))
    reg('max_t',torch.full((3,),-1.e6))
    reg('evidence',torch.zeros(3,4)) # accepted or most recent values
    return m

def shadow(gradient):
    from fork_operator import fork_gradient
    residual=fork_gradient(gradient).flatten(1)
    # Children must have a component not obtainable by the earlier split, either.
    ancestor=F.normalize(residual[:1],dim=-1,eps=1.e-12)
    other=residual[1:]-(residual[1:]*ancestor).sum(1,keepdim=True)*ancestor
    return F.normalize(torch.cat([residual[:1],other]),dim=-1,eps=1.e-12)

@torch.no_grad()
def constrained_step(m):
    """Called immediately after backward and before clipping and the AdamW step."""
    mode=m.fork_mode
    m.fork_updates.add_(1)
    if mode in ('immediate','equiv','frozen'):return
    grad=m.operator_a.grad
    if grad is None:raise RuntimeError('conditional matrix gradients are required')
    if mode=='root':
        grad[1:].zero_()
        return
    if mode not in ('auto','clock'):raise RuntimeError(mode)
    live=m.fork_live
    per=m.fork_period
    step=m.fork_updates
    # Eligibility is determined exclusively by the state at the start of this update.
    watch=(~live)&torch.cat([torch.ones_like(live[:1]),live[:1].expand(2)])
    if mode=='auto':
        direction=shadow(grad)
        ema=m.fork_ema.flatten(1)
        prev=F.normalize(ema,dim=-1,eps=1.e-12)
        score=(direction*prev).sum(1).clamp(-1,1)*watch
        ema.lerp_(direction*watch[:,None],.125)
        m.fork_acc.add_(torch.stack([score,score.square(),score.gt(0).float()],1))
        total,sq,pos=m.fork_acc.unbind(1)
        mean=total/per
        var=(sq-total.square()/per).clamp_min(0)/(per-1)
        std_error=torch.sqrt(var/per)
        t=(mean/std_error.clamp_min(1.e-7)).clamp(-1.e5,1.e5)
        evidence=torch.stack([mean,std_error,t,pos],1)
        accept=(t>2.)&(pos>=per*.625)&(mean>.001)
    else:
        # Same permissible birth boundaries. Act without checking whether gradients agree.
        accept=torch.ones_like(watch)
        evidence=torch.zeros_like(m.fork_evidence)
        t=torch.zeros_like(m.fork_max_t)
    check=step.remainder(per).eq(0)
    test=watch&check
    m.fork_evidence.copy_(torch.where(test[:,None],evidence,m.fork_evidence))
    m.fork_max_t.copy_(torch.where(test,torch.maximum(m.fork_max_t,t),m.fork_max_t))
    m.fork_checked.add_(test.long())
    m.fork_acc.masked_fill_(check,0.)
    # Dormant matrices see the arriving gradient, but it cannot train them on this batch.
    grad[1:].mul_(live[:,None,None])
    opened=test&accept
    m.fork_when.copy_(torch.where(opened,step+1,m.fork_when))
    live.logical_or_(opened)

def report_fork(m):
    dormant=~m.fork_live
    assert not torch.count_nonzero(m.operator_a[dormant.nonzero().flatten()+1])
    return dict(mode=m.fork_mode,updates=int(m.fork_updates),period=int(m.fork_period),
                first_possible_update=m.fork_when.tolist(),live=m.fork_live.tolist(),
                n_tests=m.fork_checked.tolist(),max_t=m.fork_max_t.tolist(),
                evidence=m.fork_evidence.tolist(),labels=['cosine','se','t','positive'],
                frobenius=m.operator_a.detach().norm(dim=(-1,-2)).tolist())

