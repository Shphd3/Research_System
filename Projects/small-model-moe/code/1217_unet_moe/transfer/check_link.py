"""CPU checks for relay controls. Run as a separate process to avoid trainer globals."""
from s3_link_run import *
import numpy as np
from types import SimpleNamespace
def checks():
    init()
    torch.manual_seed(97)
    x=torch.randn(128,96)
    z=torch.arange(128)%20
    y=torch.arange(128)%16
    ref=r.Compact('cap_cuv_5')
    initial={k:v.clone() for k,v in ref.state_dict().items()}
    def trial(m):
        q=m(x,z)
        (torch.nn.functional.cross_entropy(q['logits'],y)+torch.nn.functional.cross_entropy(q['coarse'],y)+q['aux']).backward()
        assert torch.isfinite(m.bank.w1.grad).all()
        assert torch.isfinite(m.bank.w2.grad).all()
        torch.testing.assert_close(q['coarse'].exp().sum(-1),torch.ones(128),atol=1e-6,rtol=1e-6)
        return q
    base=trial(ref)
    for arm in ('linked','mean','stop','row','rowstop','who'):
        m=Link(arm+'_cuv_5')
        m.load_state_dict(initial)
        t=trial(m)
        assert torch.equal(t['weights'],base['weights'])
        assert m.budget()['total']==74752
        if arm in ('linked','stop'):assert torch.equal(t['logits'],base['logits'])
        if arm=='linked':
            for (_,u),(_,v) in zip(m.named_parameters(),ref.named_parameters()):
                torch.testing.assert_close(u.grad,v.grad)
        if arm=='stop':assert not torch.allclose(m.bank.router.weight.grad,ref.bank.router.weight.grad)
        obj=SimpleNamespace(test=[x,z],coarse_truth=(y.numpy()+3)%16)
        a=r.evaluate(m,obj,y.numpy())
        assert all(np.isfinite(v).all() for v in a.values())
        assert np.allclose(a['pred'],t['logits'].argmax(-1).numpy())
        if arm=='row':row=t['logits']
        if arm=='rowstop':assert torch.equal(t['logits'],row)
        print(arm,m.budget()['total'],m.budget()['linear_mac_if_sparse'])
if __name__=='__main__':checks()

