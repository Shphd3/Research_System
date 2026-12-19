import pytest
import torch
from transfer import create

@pytest.mark.parametrize('base',['dense','gridpast1','one'])
@pytest.mark.parametrize('layers',[1,2])
def test_extra_layers_are_an_ordinary_deeper_transformer(base,layers):
    kw=dict(vocab=57,dim=32,heads=4,span=19,rank=16)
    torch.manual_seed(284)
    m=create('risk_all_10_depth_'+str(layers)+'_'+base,layers=2,**kw)
    torch.manual_seed(284)
    plain=create(base,layers=2,**kw)
    assert all(torch.equal(x,m.state_dict()[k]) for k,x in plain.state_dict().items())
    ref=create(base,layers=2+layers,**kw)
    sd={k if not k.startswith('extra_layers.') else k.replace('extra_layers.0.', 'blocks.2.').replace('extra_layers.1.', 'blocks.3.'):x for k,x in m.state_dict().items()}
    ref.load_state_dict(sd,strict=True)
    x=torch.randint(0,57,(8,19))
    p=m.predict(x);q=ref.predict(x)
    assert all(a is b or torch.equal(a,b) for a,b in zip(p,q))
    assert m.layers==len(ref.blocks)==len(m.blocks)+len(m.extra_layers)
    m(x[:,:-1],x[:,1:]).mean().backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())

