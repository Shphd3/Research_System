"""Counterexamples and controls for a single joint relative-position address."""
import pytest, torch
from engine import build, fingerprint, canonical_q_fingerprint
from budget import calculate
from phase_layout import MODES

def spec():
    return dict(vocab=35,dim=32,span=16,heads=4,experts=4,depth=3,balance='aux',
                engine='per_layer',first_window=4,hidden=32,rotary=True,rotary_layers='rrr',
                lexical=True,match='fg',coupling='stack',condition='g')

def make(**overrides):
    torch.manual_seed(702)
    return build({**spec(),**overrides})

@pytest.mark.parametrize('kind', MODES)
def test_phase_prefix(kind):
    baseline=make()
    m=make(last_phase=kind)
    xx=torch.randint(0,35,(4,16))
    before=baseline(xx,trace=True)
    out=m(xx,trace=True)
    assert fingerprint(m)==fingerprint(baseline)
    assert canonical_q_fingerprint(m)==fingerprint(make(coupling=None,condition=None,match='gg'))
    assert m.state_dict().keys()==baseline.state_dict().keys()
    for k in ['values','fine','q_input','k_input','context']:
        assert torch.equal(out[k],before[k])
    for k in ['weights','scores']:
        assert torch.equal(out[k][:,:,:-1],before[k][:,:,:-1])
    after=m(xx[:,:7],trace=True)
    for k in ['logits','scores']:
        torch.testing.assert_close(after[k],out[k][:,:7],atol=2e-6,rtol=2e-6)
    assert torch.equal(before['logits'],out['logits'])==(kind=='all')
    assert torch.equal(make(rotary_layers='rrn')(xx)['logits'],out['logits'])==(kind=='none')
    out['logits'].square().mean().backward()
    for p in m.layers[-1].attn.q_proj.parameters():
        assert p.grad.isfinite().all() and p.grad.norm()>0
    config=dict(seed=23,task='natural',label='control',lb=.01)
    assert calculate({**config,'arch':{**spec(),'last_phase':kind}})==calculate({**config,'arch':spec()})

def test_invalid_phase():
    with pytest.raises(ValueError):make(rotary_layers='rrn',last_phase='all')
    with pytest.raises(ValueError):make(rotary=False,rotary_layers=None,last_phase='heads')

