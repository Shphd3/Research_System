"""Independent parent, initialization, prefix and selective-training checks."""
import pytest
import torch
from transfer import create
from contrast_route import ContrastRoute


@pytest.mark.parametrize('kind,n',[('full',4),('factor',248)])
@pytest.mark.parametrize('phase',['locked','all','reset','simultaneous'])
def test_branch(kind,n,phase):
    shape=dict(vocab=116,dim=128,rank=64,heads=4,layers=2,span=35)
    old='contrast_sphere_100_25_exp_event_4_128_gridpast1'
    child=f'delta_{phase}_{kind}_innovation_tanh_{n}_8_100_'+old
    torch.manual_seed(148)
    m=ContrastRoute(old,**shape)
    torch.manual_seed(148)
    t=create('risk_all_10_'+child,**shape)
    x=torch.randint(1,116,(6,35))
    for name,v in m.state_dict().items():
        assert torch.equal(v,t.state_dict()[name])
    _,out,q=t.traces(x)
    with torch.no_grad():
        base=m.predict(x)
        torch.testing.assert_close(out[0],base[0],atol=2.e-6,rtol=1.e-6)
        for a,b in zip(t.predict(x,'nochild'),base):assert torch.equal(a,b)
    loss=-t.target(out,x,x.roll(-1,1)).mean()
    loss.backward()
    if phase!='reset':
        assert not q['change'].count_nonzero()
        target=t.extension.down if kind=='factor' else t.extension.bank
        assert target.grad.norm()>0
    if phase=='locked':
        assert all(p.grad is None for name,p in t.named_parameters() if not name.startswith('extension.'))
    else:assert t.operator_a.grad.norm()>0
    with torch.no_grad():
        torch.optim.SGD(t.parameters(),lr=0.01).step()
        if phase=='locked':
            for name,v in m.state_dict().items():assert torch.equal(v,t.state_dict()[name])
        for i in (1,10,27):
            torch.testing.assert_close(t.predict(x[:,:i])[0],t.predict(x)[0][:,:i],atol=2.e-5,rtol=2.e-5)

