"""Ablate the spectrum across experts, never across examples, features or tokens.

The preconditioner acts on the gradients entering clipping/AdamW. This is not
an equality constraint on the final Adam update. All model outputs are unchanged.
"""
import torch


def parse(name):
    prefix,part,method,penalty,rest=name.split('_',4)
    if prefix!='spectrum' or part not in ('router','reader','both'):raise ValueError(name)
    if method not in ('boost','white','row','identity'):raise ValueError(name)
    if penalty not in ('3','30','300'):raise ValueError(name)
    if not rest.startswith(('innov_','contrast_','aligned_')):raise ValueError(name)
    return dict(part=part,method=method,ridge=int(penalty)*.001,base=rest)


def params(m,part):
    if part in ('reader','both'):
        yield m.operator_a,0
    if part in ('router','both'):
        yield m.query_q,1
        yield m.operator_both.weight,0


def attach(m,cfg):
    if getattr(m,'salient_experts',0)<2 or getattr(m,'operator_both',None) is None or hasattr(m,'fork_live'):
        raise ValueError('expected an unrestricted bank of dual-query transformations')
    assert all(p.shape[axis]==m.salient_experts for p,axis in params(m,cfg['part']))
    m.spectrum_cfg=cfg
    return m


@torch.no_grad()
def apply(m):
    from expert_spectrum import reshape_contrast
    cfg=m.spectrum_cfg
    for p,axis in params(m,cfg['part']):
        if p.grad is None:raise RuntimeError('missing gradient')
        new=reshape_contrast(p.grad,axis,mode=cfg['method'],ridge=cfg['ridge'],steps=6)
        p.grad.copy_(new)

