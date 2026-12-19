import torch
import pytest
from risk import parse,components
from transfer import create

@pytest.mark.parametrize('arm',['risk_all_10_dense','risk_all_10_gridpast1','risk_all_20_lex_free_gridpast1','risk_public_5_gridpast1','risk_public_10_lex_free_gridpast1'])
def test_risk(arm):
    torch.manual_seed(9)
    m=create(arm,vocab=57,dim=32,rank=16,span=17,heads=4,layers=2)
    x=torch.randint(0,57,(2,17))
    y=torch.cat([x[:,1:],x[:,:1]],1)
    kind,lam,underlying=parse(arm)
    l,reg=components(m,x,y,kind)
    assert torch.equal(l,m(x,y))
    parts=m.predict(x)
    top=m.distribution(parts,x).gather(-1,y[...,None]).squeeze(-1)
    if kind=='all':
        assert torch.equal(reg,l.square()/8.)
    else:
        base=parts[0].gather(-1,y[...,None]).squeeze(-1)
        r=base.exp()*parts[1][...,0]/top
        assert torch.allclose(reg,r*base.square()/8.,atol=1.e-6)
        reg.mean().backward(retain_graph=True)
        assert m.route_head.weight.grad is None and m.offsets.grad is None
        assert m.lm_head.weight.grad is not None
    m.zero_grad(set_to_none=True)
    (l+lam*reg).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
