"""Training-only alignment of functional updates from different documents.

The target token is confined to detached training signals. The deployed router is unchanged.
"""
import torch
from torch.nn import functional as F


def parse(arm):
    name,mode,signal,factor,rank,base=arm.split('_',5)
    if name!='matchup' or mode not in ('cross','self','state','error','shuffle'):
        raise ValueError(arm)
    if signal not in ('public','final') or not factor.isdecimal() or not rank.isdecimal():
        raise ValueError(arm)
    if int(factor)>10000 or not 4<=int(rank)<=256 or not base.startswith(('innov_','contrast_','fork_','aligned_')):
        raise ValueError(arm)
    return dict(mode=mode,signal=signal,coefficient=int(factor)/1000.,rank=int(rank),arm=base)


@torch.no_grad()
def signals(m,parts,x,y,info,k,ignore_zero):
    # Up to the factor 2, the negative CE derivative at the shared K x K transform is
    # c * posterior(explain via vocab | target) * u (U[y] - p_vocab U)^T.
    # Use a fixed upper-left block. No sampling or data-dependent projection fit.
    if k>m.salient_dim:raise ValueError('sketch exceeds transform dimension')
    with torch.autocast(device_type=x.device.type,enabled=False):
        U=m.salient_u[:,:k].float()
        p=parts[0].float().exp()
        err=F.embedding(y,U)-p@U
        _,post,_=m.target(parts,x,y,details=True)
        state=info['u'].detach()[...,:k].float()
        c=info['r'][...,1:].sum(-1).float()
        w=c*post[...,0].float()*state.norm(dim=-1)*err.norm(dim=-1)
        if ignore_zero:w=w.masked_fill(y==0,0.)
    return state,err,w


def components(m,x,y,cfg,ignore_zero=False):
    from update_alignment import alignment
    if x.size(0)<2:
        loss=-m.target(m.predict(x),x,y)
        return loss,loss.new_zeros(())
    common,final,info=m.traces(x)
    loss=-m.target(final,x,y)
    parts=common if cfg['signal']=='public' else final
    state,err,w=signals(m,parts,x,y,info,cfg['rank'],ignore_zero)
    r=info['r'][...,1:].float()
    q=r/r.sum(-1,keepdim=True).clamp_min(1.e-20)
    score=alignment(q,state,err,w,cfg['mode'])
    # Minimize minus agreement. Unbatched prediction or final partial batch falls back to CE.
    return loss,-score

