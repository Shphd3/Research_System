"""Rotary vs content-only final address, unchanged projection sizes."""
import torch
import pytest
import per_layer as impl
from test_cross_resolution import _build

@pytest.mark.parametrize("pattern",["rrn","rnn","nnn","rrr"])
def test_rotary_schedule(pattern,monkeypatch):
    a = _build(5432,balance='aux', rotary=True, match="gf", lexical=True, first_window=5)
    b = _build(5432,balance='aux', rotary=True, rotary_layers=pattern, match="gf", lexical=True, first_window=5)
    for k,v in a.state_dict().items():
        assert torch.equal(v,b.state_dict()[k])
    x = torch.arange(32).view(2,16)%19
    raw = a(x)["logits"]
    old = impl._apply_rotary
    calls=[]
    def check(x,c,s):
        calls.append(x.shape)
        return old(x,c,s)
    monkeypatch.setattr(impl,"_apply_rotary",check)
    got = b(x)["logits"]
    assert len(calls) == 2*pattern.count('r')
    assert all(v==(2,2,16,8) for v in calls)
    if pattern=="rrr":
        assert torch.equal(raw,got)
    else:
        assert not torch.allclose(raw,got)
    for t in [1,4,5,7,15]:
        torch.testing.assert_close(got[:,:t], b(x[:,:t])["logits"])
    got.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in b.parameters())

@pytest.mark.parametrize("bad",["rrn","rn","abc", [], False])
def test_bad_rotary_schedule(bad):
    with pytest.raises(ValueError):
        _build(1,balance='aux',rotary_layers=bad)
    if bad!="rrn":
        with pytest.raises(ValueError):
            _build(1,balance='aux',rotary=True,rotary_layers=bad)

