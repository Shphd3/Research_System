"""For this optimizer the preconditioned update is intentionally not the Euclidean gradient."""
import os
os.environ['TF_PARENT']='ss_p3'
import pytest, torch
from metric_run import Metric,cr
from metric_write import Projection
import torch.nn.functional as F

def test_separate_write():
    torch.manual_seed(92)
    read=F.normalize(torch.randn(3,19),dim=1)
    write=torch.linalg.pinv(read).T
    B=torch.randn(19,7,requires_grad=True)
    partial=torch.randn(3,7)
    y=Projection.apply(read,write,B)
    g,=torch.autograd.grad(y,B,partial)
    torch.testing.assert_close(y,read@B)
    torch.testing.assert_close(g,write.T@partial)
    torch.testing.assert_close(read@(B-g)-read@B,-partial,atol=1e-5,rtol=1e-5)

@pytest.mark.parametrize("k",['unb','aux','par','cap','pause','t4','ser'])
def test_identical_read_and_backbone_different_update(k):
    torch.manual_seed(103)
    p=Metric(k+'_raw_5')
    q=Metric(k+'_uv_5')
    assert p.budget()['total']==q.budget()['total']==74752
    p.private.data.normal_()
    q.load_state_dict(p.state_dict())
    x=torch.randn(24,96)
    n=torch.arange(len(x))%20
    y=torch.arange(len(x))%16
    a=p(x,n)
    b=q(x,n)
    assert torch.equal(a['logits'],b['logits'])
    for o in [a,b]:
        (F.cross_entropy(o['logits'],y)+F.cross_entropy(o['coarse'],y)+o['aux']).backward()
    assert q.private.grad.isfinite().all() and not torch.allclose(q.private.grad,p.private.grad)
    for (key,r),(alt,s) in zip(p.named_parameters(),q.named_parameters()):
        if key=='private':continue
        assert key==alt and torch.equal(r.grad,s.grad)
    assert q.examples==len(x) and p.context.norm()==0
    for a in [q.context,q.evidence]:
        assert abs(a.trace().item()-.125)<1e-5
    q.eval()
    old={k:t.clone() for k,t in q.state_dict().items()}
    a=q(x,n)
    b=q(x[:5],n[:5])
    for label in ['logits','coarse','weights']:
        torch.testing.assert_close(a[label][:5],b[label],atol=1.e-5,rtol=1.e-5)
    assert all(torch.equal(old[k],v) for k,v in q.state_dict().items())
    q.context.fill_(float('nan'))
    q.evidence.fill_(float('nan'))
    assert torch.equal(a['logits'],q(x,n)['logits'])

