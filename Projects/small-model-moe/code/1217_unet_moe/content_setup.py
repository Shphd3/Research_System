"""Fit an unlabeled dictionary only using activations from past training prefixes."""
from universal import *
import torch
from torch.nn import functional as F

@torch.no_grad()
def initialize(f,contents,c,dst):
    cfg=f.coding
    x=contents[:3072].detach().contiguous()
    val=contents[3072:].detach().contiguous()
    assert len(val)==1024 and x.ndim==2 and x.size(1)==f.dim and x.isfinite().all()
    w=f.value.weight
    cen=x.mean(0) if cfg.get('center',True) else torch.zeros_like(x[0])
    f.center.copy_(cen)
    audit=dict(train=digest(x.cpu().numpy()),val=digest(val.cpu().numpy()),config=cfg)
    a=cfg['kind']
    if a=='sae':
        from read_dictionary import fit,stats
        assert cfg.get('center',True)
        with torch.enable_grad():
            trained,summary=fit(x,f.width,cfg['k'],c['seed']+12071,steps=cfg.get('steps',256))
        w.copy_(trained.encoder.weight);f.center.copy_(trained.center)
        audit.update(training=summary,validation=stats(trained,val))
        torch.save({k:v.detach().cpu() for k,v in trained.state_dict().items()},dst/'sae.pt')
    elif a=='pca':
        assert f.width<=f.dim
        u,s,b=torch.linalg.svd((x-cen).cpu().double(),full_matrices=False)
        w.copy_(b[:f.width])
    elif a=='sample':
        w.copy_(F.normalize(x[:len(w)]-cen,dim=-1))
    elif a=='orthogonal':
        bases=[]
        rng=np.random.default_rng([c['seed'],12071])
        while len(bases)*f.dim<f.width:
            q,r=np.linalg.qr(rng.standard_normal((f.dim,f.dim)))
            bases.append(q)
        w.copy_(torch.as_tensor(np.concatenate(bases)[:f.width]))
    else:assert a in ('learn','frozen')
    audit.update(weight=digest(w.cpu().numpy()),center=digest(f.center.cpu().numpy()))
    return audit

