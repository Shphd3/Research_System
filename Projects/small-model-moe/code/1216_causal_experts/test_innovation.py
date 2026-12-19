"""Verify causal availability, first-token convention and counterfactual nesting."""
import torch,pytest
from transfer import create
from innovation import Innovation
from operator_memory import OperatorMemory
from salient import _RMS_EPS
from torch.nn import functional as F
KW=dict(dim=64,vocab=73,rank=16,heads=4,layers=2,span=33)
def baseline():
    torch.manual_seed(998)
    return OperatorMemory('operator_gated_both_unit_4_16_gridpast1',**KW)
@pytest.mark.parametrize('gate',['exp','positive','sig','quadratic','rare','lift','inverse'])
@pytest.mark.parametrize('mode',['err','event','adaptive','free'])
def test_innovations(gate,mode):
    torch.manual_seed(998)
    m=create('innov_'+gate+'_'+mode+'_0_4_16_gridpast1',**KW)
    b=baseline()
    assert all(torch.equal(m.state_dict()[k],v) for k,v in b.state_dict().items())
    x=torch.randint(0,24,(4,18))
    lp,z,d=m.traces(x)
    with torch.no_grad():
        if gate in ('sig','exp','positive','quadratic'):
            torch.testing.assert_close(m.predict(x,disable='residual')[0],b.predict(x)[0])
        torch.testing.assert_close(m.predict(x,disable=('nosig','residual'))[0],b.predict(x,disable='nosig')[0])
        assert d['weight'][:,0].eq(1).all()
        torch.testing.assert_close(m.predict(x[:,:1])[0],z[0][:,:1])
        torch.testing.assert_close(m.predict(x[:,:7])[0],z[0][:,:7])
        m.query_write_a.fill_(.2)
        lp,z,d=m.traces(x)
        for i in (1,5,17):
            p=lp[0][:,i-1]
            e=(p.exp()*p).sum(-1)-p.gather(1,x[:,i,None]).flatten()
            a=2*(.8*e).sigmoid()
            w={'sig':a,'exp':(.4*e).clamp(-5,5).exp(),'positive':(.4*e.relu()).clamp_max(5).exp(),
               'quadratic':(1+.2*e).relu().square().clamp_max(80),'lift':a*(1+e.relu()),
               'rare':a*(1+e.relu().square()).clamp_max(80),'inverse':a*(1+(-e).relu())}[gate]
            torch.testing.assert_close(w*d['gamma'][:,i],d['weight'][:,i])
        obs=m.salient_u[x];vec=obs.clone()
        if mode!='event':
            amp=(-d['excess'][:,1:].relu()).exp()[...,None] if mode=='adaptive' else 1.
            vec[:,1:]-=amp*(lp[0][:,:-1].exp()@m.salient_u)
        s=(vec*d['weight'][...,None]).sum(1)
        torch.testing.assert_close(s*torch.rsqrt(s.square().mean(-1,keepdim=True)+_RMS_EPS),d['u'][:,-1])
    with torch.autocast('cpu',dtype=torch.bfloat16):loss=m(x,x.roll(-1,1)).mean()
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())
    assert m.query_write_a.grad is not None and m.operator_a.grad.norm()>0
def test_real_heads():
    for prefix in ('','risk_all_10_aligned_fair_top_plain_bal_','risk_all_10_aligned_grouped_4_top_plain_bal_soft_'):
        m=create(prefix+'innov_lift_free_0_4_16_gridpast1',**KW)
        assert isinstance(m,Innovation)
        x=torch.randint(0,64,(4,12))
        assert m(x,x.roll(-1,1)).isfinite().all()

