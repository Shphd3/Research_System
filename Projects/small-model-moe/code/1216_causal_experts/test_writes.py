import pytest
import torch
from transfer import create

@pytest.mark.parametrize("kind",['signal','surprise','select'])
@pytest.mark.parametrize("sub",['dense','gridpast1','gridpast'])
def test_write(kind,sub):
    torch.manual_seed(84)
    m=create(f'study_{kind}_4_16_{sub}',vocab=27,layers=2,heads=4,dim=32,rank=16,span=39)
    x=torch.randint(0,9,(4,39))
    y=torch.randint(0,27,(4,39))
    a,b,t=m.traces(x)
    for cut in (1,2,24):
        alt=x.clone()
        alt[:,cut:]=(alt[:,cut:]+7)%27
        dist=m.distribution(b,x)[:,:cut]
        assert torch.equal(m.distribution(m.predict(alt),alt)[:,:cut],dist)
        assert torch.allclose(m.distribution(m.predict(x[:,:cut]),x[:,:cut]),dist,atol=1e-6)
    v=m.study_u
    d=m.distribution(a,x)
    for i in (1,13,38):
        j=torch.arange(len(x));z=x[:,i]
        prob=a[0][:,i-1].exp()
        post=1. if a[1] is None else (prob[j,z]*a[1][:,i-1,0]/d[j,i-1,z])[:,None]
        excess=(prob*prob.log()).sum(-1,keepdim=True)-prob[j,z,None].log()
        thresh=torch.tensor([.3,1.1,1.9,2.7]) if kind=='select' else 1.5
        amp=torch.sigmoid(2*(excess-thresh)).expand(-1,4)
        delta=(v[z] if kind=='signal' else v[z]-prob@v)*post
        assert torch.allclose(delta*amp.repeat_interleave(4,1),t['D'][:,i],atol=1e-6)
        assert torch.allclose(m.traces(x,['unweighted'])[2]['D'][:,i],delta,atol=1e-6)
    m(x,y).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert torch.equal(a[0],m.predict(x,['study'])[0])
    assert torch.allclose(m.distribution(b,x).sum(-1),torch.ones_like(x).float())

