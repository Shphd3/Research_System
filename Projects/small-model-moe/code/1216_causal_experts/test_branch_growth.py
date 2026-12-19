"""Check for strictly prospective, conditional and restartable activation of new operators."""
import copy
import pytest
import torch
from branch_growth import install_fork,constrained_step,report_fork
from transfer import create
KW=dict(dim=32,layers=2,vocab=57,heads=4,span=17,rank=16)

def candidate(mode='auto'):
    torch.manual_seed(71)
    return create('fork_'+mode+'_sig_err_16_gridpast1',**KW)
def exercise(m,steps,variation):
    # Every row points in its own repeatable conditional direction.
    d=m.operator_a
    for i in range(steps):
        g=torch.zeros_like(d)
        g[:,0,0]=1
        val=1 if variation!='alternate' or i%2==0 else -1
        if variation not in ('common','later'):g[1,0,1]=val
        if variation!='common':g[2,0,2]=g[3,0,3]=val
        if variation=='nested':g[2].copy_(g[1])
        d.grad=g
        prev=m.fork_live.clone()
        constrained_step(m)
        assert d.grad[1:][~prev].count_nonzero()==0
        assert d.grad[1:][prev].count_nonzero() or not prev.any()
        with torch.no_grad():d.add_(d.grad,alpha=-.001)
@pytest.mark.parametrize('variation,expected',[
 ('steady',[17,33,33]),('alternate',[0,0,0]),('common',[0,0,0]),
 ('later',[0,0,0]),('nested',[17,0,33])])
def test_prospective(variation,expected):
    m=candidate()
    exercise(m,48,variation)
    assert report_fork(m)['first_possible_update']==expected
def test_unchanged_until_evidence():
    a=candidate()
    exercise(a,16,'steady')
    assert a.operator_a[1:].count_nonzero()==0
    x=torch.randint(0,57,(4,17))
    b=candidate()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        v=a.operator_a[0].clone()
        pred=a.predict(x)
        b.query_q.mul_(21.)
        torch.testing.assert_close(b.predict(x)[0],pred[0])
    a.eval()
    before=copy.deepcopy(a.state_dict())
    _=a.predict(x)
    assert all(torch.equal(v,a.state_dict()[k]) for k,v in before.items())
def test_resume():
    a=candidate()
    exercise(a,23,'steady')
    b=candidate()
    b.load_state_dict(a.state_dict())
    exercise(a,22,'steady')
    exercise(b,22,'steady')
    assert all(torch.equal(a.state_dict()[k],v) for k,v in b.state_dict().items())
    assert report_fork(b)==report_fork(a)
@pytest.mark.parametrize('mode,res',[('root',[0,0,0]),('clock',[17,33,33]),('immediate',[1]*3),('frozen',[1]*3),('equiv',[1]*3)])
def test_controls(mode,res):
    m=candidate(mode)
    exercise(m,37,'common')
    assert report_fork(m)['first_possible_update']==res

