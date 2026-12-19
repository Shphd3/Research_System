from transfer import create
from budget import visible
import torch,pytest

@pytest.mark.parametrize("arm",["exclusive+gridgate1","reassign+gridpast","adapt+both1"])
def test_budget(arm):
    torch.manual_seed(1111)
    m=create(arm,vocab=13,span=24,heads=4,dim=32,layers=2,rank=16)
    x=torch.randint(0,8,(4,19))
    x[0,:13]=torch.arange(13)
    y=torch.randint(0,13,x.shape)
    parts=m.predict(x)
    p=m.distribution(parts,x)
    assert torch.allclose(p.sum(-1),torch.ones_like(y,dtype=torch.float),atol=1.e-6)
    assert torch.allclose(p.gather(-1,y[...,None]).squeeze(-1),m.target(parts,x,y).exp(),atol=2e-6)
    for t in [1,7,12]:
        z=x[:,:t]
        assert torch.allclose(p[:,:t],m.distribution(m.predict(z),z),atol=1e-6)
    mask=visible(x,13)
    if m.mode=='reassign':
        base=m.predict(x,['memory'])[0].exp()
        assert torch.allclose(base[~mask],p[~mask],atol=1.e-6)
        assert torch.allclose((base*mask).sum(-1),(p*mask).sum(-1),atol=1.e-6)
    m(x,y).mean().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.parameters())
