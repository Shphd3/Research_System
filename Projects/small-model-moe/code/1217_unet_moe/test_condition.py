from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from matrix import jobs,build,read
from budget import calculate
import torch

def test_pairing():
    s=Path(__file__).resolve().parent/'recipes'
    ref=list(jobs(read(s/'u15.json'),True))[0][1]
    c0=calculate(ref)
    torch.manual_seed(912);reference=build(ref['arch'])
    for _,c in list(jobs(read(s/'u31.json'),True))[::6]:
        r=calculate(c)
        for k in ('dense_train','selected_train','params','active_expert_params'):
            assert r[k]==c0[k],(c,k,r[k],c0[k])
        torch.manual_seed(912);m=build(c['arch'])
        disjoint=[p for g in m.groups().values() for p in g]
        assert len(disjoint)==len(set(disjoint)) and set(disjoint)==set(m.parameters())
        for key,v in reference.named_parameters():
            if key.startswith('expert_'):continue
            assert torch.equal(dict(m.named_parameters())[key],v),key
        x=torch.randint(0,m.vocab,(4,m.span))
        y=m(x,trace=True)
        z=x.clone();z[:,29:]=torch.randint(0,m.vocab,(4,m.span-29))
        a=m(z,trace=True)
        for key in ('logits','weights','coarse','fine','delta','read'):torch.testing.assert_close(y[key][:,:29],a[key][:,:29])
        assert torch.equal(y['logits'][:,-1],m(x,last=True)['logits']) or torch.allclose(y['logits'][:,-1],m(x,last=True)['logits'],atol=1.e-6)
        y['logits'][:,-1].square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0 for p in disjoint)

