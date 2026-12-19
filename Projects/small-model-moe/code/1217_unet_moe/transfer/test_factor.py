"""Check the two gradient paths, independent sparse execution, and per-row causality."""
import os
os.environ['TF_PARENT']='ss_p3'
import pytest,torch
from correction_run import Factor,step,coefficient,st
from torch.nn import functional as F

@pytest.mark.parametrize('arm',['ser_dot_4','par_dot_4','unb_dot_4','aux_dot_4','pause_sum_2','pause_dot_4','cap_dot_4','t4_dot_4'])
def test_isolation(arm):
    torch.manual_seed(195)
    m=Factor(arm)
    assert m.budget()['total']==74752
    x=torch.randn(13,96)
    z=torch.arange(13)
    y=torch.arange(13)%16
    a=m(x,z)
    assert torch.allclose(a['weights'].sum(-1),torch.ones_like(y,dtype=torch.float))
    loss=F.cross_entropy(a['logits'],y)
    loss.backward()
    assert m.private.grad.norm()>0 and all(w.grad is None for w in m.bank.parameters())
    assert m.pred.weight.grad is None
    m.zero_grad(set_to_none=True)
    (F.cross_entropy(a['coarse'],y)+a['aux']).backward()
    assert m.private.grad is None
    assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in m.bank.parameters())
    opt=torch.optim.AdamW(m.parameters(),lr=torch.tensor(.003),betas=(.9,.95))
    t=step(m,opt,x,z,y,torch.tensor(.003),coefficient(arm))
    assert m.private.norm()>0 and m.private not in opt.state
    assert t.numel()==14 and torch.isfinite(t).all()
    m.eval()
    o=m(x,z)
    m.sparse_read=True
    for k in ['logits','coarse','weights']:
        torch.testing.assert_close(o[k],m(x,z)[k],rtol=1.e-5,atol=1.e-5)
        torch.testing.assert_close(o[k][:2],m(x[:2],z[:2])[k],rtol=1.e-5,atol=1.e-5)

def test_gates_only_change_transition_learning():
    torch.manual_seed(7711)
    s=Factor('ser_dot_4')
    g=Factor('pause_dot_4')
    g.load_state_dict(s.state_dict())
    x=torch.randn(10,96)
    z=torch.arange(10)
    with torch.no_grad():
        s.bank.refine.weight.zero_()
        g.bank.refine.weight.zero_()
    a,b=s(x,z),g(x,z)
    torch.testing.assert_close(a['coarse'],b['coarse'])
    for m,v in ((s,a),(g,b)):
        F.cross_entropy(v['coarse'],z).backward()
    assert g.bank.w1.grad[4:].abs().sum()==0 and s.bank.w1.grad[4:].abs().sum()>0
    torch.testing.assert_close(g.bank.w1.grad[:4],s.bank.w1.grad[:4])

