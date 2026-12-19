"""Last-layer route controls. The common backbone is unchanged initially."""
import pytest, torch
from engine import build, fingerprint, canonical_q_fingerprint
from budget import calculate

def cfg():
    return dict(vocab=35,dim=32,span=16,heads=4,experts=4,depth=3,balance='aux',
                engine='per_layer',first_window=4,hidden=32,rotary=True,rotary_layers='rrn',
                lexical=True,match='mg')

@pytest.mark.parametrize("source", ['c','f','g'])
@pytest.mark.parametrize("mode,k", [('relation',0),('separate',16),('relation',16)])
def test_relation(source,mode,k):
    base=cfg()
    torch.manual_seed(193);m=build(base);rng=torch.get_rng_state()
    opt={**base,'relation':dict(source=source,feature=mode,k=k)}
    torch.manual_seed(193);a=build(opt)
    assert torch.equal(rng,torch.get_rng_state())
    assert canonical_q_fingerprint(a)==fingerprint(m)!=fingerprint(a)
    w=a.layers[-1].relation.weight
    groups=a.groups()
    ids=[id(p) for group in groups.values() for p in group]
    assert id(w) in [id(p) for p in groups['router']]
    assert len(ids)==len(set(ids)) and set(ids)==set(map(id,a.parameters()))
    xx=torch.randint(0,35,(3,16))
    before=m(xx,trace=True)
    init=a(xx,trace=True)
    for key in init: assert torch.equal(before[key],init[key])
    (init['logits'].square().mean()+.01*init['aux']).backward()
    assert w.grad is not None and 0 < w.grad.norm() < float('inf')
    with torch.no_grad():
        w.normal_(std=.5)
        after=a(xx,trace=True)
        for key in ['fine','context','q_input','k_input','values']:
            assert torch.equal(before[key],after[key])
        for key in ['weights','scores']:
            assert torch.equal(before[key][:,:,:-1],after[key][:,:,:-1])
            assert not torch.equal(before[key][:,:,-1],after[key][:,:,-1])
        assert not torch.equal(before['logits'],after['logits'])
        xx[:,7:]=(xx[:,7:]+2)%35
        changed=a(xx,trace=True)
        for key in ['logits','weights','scores','context','values']:
            assert torch.equal(changed[key][:,:7],after[key][:,:7])
    opts=dict(seed=193,label='control',task='natural',lb=.01)
    p,q=[calculate(dict(opts,arch=x)) for x in (base,opt)]
    for key in ['params','forward_selected','forward_full']:
        assert q[key]-p[key]==4*base['dim']*base['experts']

@pytest.mark.parametrize('params',[{},dict(source='m',k=0,feature='relation'),False])
def test_bad_relation(params):
    with pytest.raises(ValueError):
        build(dict(cfg(),relation=params))

