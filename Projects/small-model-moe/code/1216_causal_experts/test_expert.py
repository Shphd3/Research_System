import pytest
import torch
from expert import Predictor,ARMS

@pytest.mark.parametrize("arm",list(ARMS))
def test_probability_and_revealed_prefix(arm):
    torch.manual_seed(5721)
    m=Predictor(arm,vocab=43,dim=32,layers=2,heads=2,span=32,rank=24)
    x=torch.randint(0,8,(6,19));y=torch.randint(0,13,(6,19))
    y[0]=20
    x[:,3:5]=x[:,:2]
    parts=m.predict(x)
    probs=m.distribution(parts,x)
    assert torch.allclose(probs.sum(-1),torch.ones_like(x,dtype=torch.float32),atol=1e-6)
    logp,post,ind=m.target(parts,x,y,True)
    assert torch.allclose(probs.gather(-1,y[...,None]).squeeze(-1),logp.exp(),atol=1e-7)
    assert torch.equal(post[0,:,0],torch.ones_like(post[0,:,0]))
    # A truncated call forces all unseen right neighbours to be absent.
    for t in (1,3,5,8,12,18):
        short=x[:,:t]
        dist=m.distribution(m.predict(short),short)
        assert torch.allclose(dist,probs[:,:t],atol=1e-6)
    pos=torch.tensor([0,3,5,7,8,15])
    assert torch.allclose(m.distribution(parts,x,pos)[:,0],probs[torch.arange(len(pos)),pos])
    (-logp.mean()).backward()
    for n,p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),n
    if m.local:assert m.kernel.grad.abs().max()>0
    if m.feedback:assert m.gain.grad.abs().max()>0
    if m.parts:assert m.route_head.weight.grad.abs().max()>0

def test_matching_weights():
    states=[]
    for a in ['dense']+[k for k in ARMS if k!='dense']:
        torch.manual_seed(8)
        states.append(Predictor(a,vocab=43,dim=32,layers=2,heads=2,span=32,rank=24).state_dict())
    for k,v in states[0].items():
        assert all(torch.equal(v,state[k]) for state in states)
    for k in ('mem_q.weight','mem_k.weight'):
        assert all(torch.equal(states[1][k],s[k]) for s in states[1:])
