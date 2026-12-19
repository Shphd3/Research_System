"""Attach a query-conditioned gain without changing the backbone or its Adam state."""
import torch
from context_gain import ContextGain


def install(m,c,opt=None):
    cfg=dict(c['context_gain'])
    factor=cfg.pop('rate')
    assert m.role_gain is None and m.match_width==m.value_width==m.dim and m.site=='after'
    assert 0 < factor <= 8
    # Paired initialization for dense/sparse and Q/VO uses. No extra RNG steps
    # reach the trunk. The new group is appended after restoring the old Adam.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(c['seed']+19791)
        module=ContextGain(dim=m.dim,heads=m.read_heads,**cfg)
    device=m.pos_emb.device
    m.role_gain=module.to(device=device,dtype=m.pos_emb.dtype)
    if opt is not None:
        opt.add_param_group(dict(params=list(module.parameters()),scale=factor,
             lr=torch.tensor(c['lr']*factor,device=device),weight_decay=c['decay']))
        ids=[id(p) for g in opt.param_groups for p in g['params']]
        assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in m.parameters()}
    return module

