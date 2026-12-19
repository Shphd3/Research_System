import os
os.environ['TF_PARENT']='ss_p3'
import pytest,torch
from compact_run import cr,Compact,update_
from metric_write import Metric

@pytest.mark.parametrize("kind",['unb','aux','par','ser','cap','pause'])
def test_reload_and_effort(kind,monkeypatch):
    monkeypatch.setattr(cr,'normalized_step_',update_)
    torch.manual_seed(37)
    x=torch.randn(128,96)
    z=torch.arange(len(x))%20
    y=torch.arange(len(x))%16
    def update(m):
        opt=torch.optim.AdamW(m.parameters(),lr=torch.tensor(.003),betas=(.9,.95))
        vals=[cr.step(m,opt,x,z,y,torch.tensor(.003),0. if kind=='unb' else .01) for _ in range(3)]
        assert torch.stack(vals).isfinite().all()
        assert m.private.norm()>0
        m.eval()
        return m(x,z)
    torch.manual_seed(819)
    m=Metric(kind+'_u_5')
    a=update(m)
    torch.manual_seed(819)
    n=Compact(kind+'_su_5')
    b=update(n)
    assert m.budget()==n.budget()
    assert all(torch.equal(a[k],b[k]) for k in a)
    for s in ['du','cu','cuv','nu','wu','craw']:
        torch.manual_seed(819)
        n=Compact(kind+'_'+s+'_5')
        b=update(n)
        if s=='nu': assert torch.equal(a['weights'],b['weights'])
        assert n.budget()['total']==74752+{'wu':8192,'nu':-8192}.get(s,0)
        if kind=='cap' and s=='cu':
            assert n.budget()['linear_mac_if_sparse']==23808
        f=n(x,z)
        c=n(x[:3],z[:3])
        torch.testing.assert_close(f['logits'][:3],c['logits'],atol=2.e-5,rtol=1.e-5)

