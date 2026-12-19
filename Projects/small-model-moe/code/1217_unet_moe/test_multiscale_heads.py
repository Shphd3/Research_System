"""Only middle-layer attention heads downsample. The fine skip remains per token."""
import pytest, torch
from engine import build, fingerprint
from budget import calculate

def args():
    return dict(vocab=42,dim=32,span=23,heads=4,depth=3,hidden=32,experts=4,balance="aux",
                engine="per_layer",lexical=True,first_window=8,rotary=True,rotary_layers="rrr",
                coupling="stack",match="fg",condition="g",last_phase="heads")

@pytest.mark.parametrize("count,step,pool",[(1,4,'mean'),(2,4,'mean'),(4,4,'mean'),(3,1,'mean'),(1,4,'last'),(0,4,'last')])
def test_scale(count,step,pool):
    a=args()
    new=dict(a,scales=dict(count=count,step=step,pool=pool))
    torch.manual_seed(210)
    m=build(a)
    torch.manual_seed(210)
    n=build(new)
    assert fingerprint(n)==fingerprint(m)
    x=torch.randint(0,a["vocab"],(2,23))
    old=m(x,trace=True);now=n(x,trace=True)
    assert torch.equal(old['fine'],now['fine'])
    assert torch.equal(old['context'],now['context'])==(step==1 or count==0)
    for t in [1,3,4,10,16,22]:
        short=n(x[:,:t],trace=True)
        for k in ('logits','context','k_input','weights'):
            torch.testing.assert_close(now[k][:,:t],short[k],rtol=1e-5,atol=2e-6)
    now['logits'].square().mean().backward()
    for p in n.layers[1].attn.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.norm()>0
    cfg=dict(seed=89,label='m',task='natural',lb=.01)
    p0,p1=[calculate({**cfg,'arch':arch}) for arch in (a,new)]
    assert p1['params']==p0['params']
    width=8*count
    l=23//step
    assert abs(p0["forward_full"]-p1["forward_full"]-2*width*(23**2-l**2)/23)<1e-6
    assert abs(p0["forward_selected"]-p1["forward_selected"]-width*(23*24-l*(l+1))/23)<1e-6

def test_no_invalid_pooling():
    for c in [dict(step=0,count=2,pool='last'),dict(step=4,count=9,pool='mean'),None,{}]:
        if c is None:continue
        with pytest.raises(ValueError):build(dict(args(),scales=c))

