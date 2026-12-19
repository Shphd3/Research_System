from pathlib import Path
import os,sys,copy,torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'synthetic_structure'))
from ss_model import Head
from role_rates import adapt_step,selected,split,rate_spec
import pytest

@pytest.mark.parametrize("k",['normal','gate','tail','both','all','id'])
def test_delta(k):
    torch.manual_seed(21)
    m=Head('flat')
    m.arm_name='flat__'+k
    ref=copy.deepcopy(m)
    def work(m,opt,*args):
        opt.zero_grad()
        sum((p**2).sum() for p in m.parameters()).backward()
        opt.step()
    a=torch.optim.AdamW(m.parameters(),lr=.003)
    weights=m.parameters()
    def slices(k):
        for n,p in m.named_parameters():
            if n in ('bank.w1','bank.w2'):
                yield {'params':[p[:4].data.requires_grad_(True)],'lr':.012 if k=='all' else .003}
                yield {'params':[p[4:].data.requires_grad_(True)],'lr':.012 if k in ('all','both','tail') else .003}
            else:
                qual=k=='all' or (n=='words.weight' and k in ('gate','id','both')) or (n.startswith('bank.') and k in ('gate','both'))
                yield {'params':[p.detach().clone().requires_grad_(True)],'lr':.012 if qual else .003}
    groups=list(slices(k))
    for g in groups:g['params']=[p.detach().clone().requires_grad_(True) for p in g['params']]
    b=torch.optim.AdamW(groups)
    for _ in range(3):
        adapt_step(work)(m,a,None,None,None,None,None)
        b.zero_grad()
        sum((p**2).sum() for g in groups for p in g['params']).backward()
        b.step()
        for g,h in zip(groups,slices(k),strict=True):
            torch.testing.assert_close(g['params'][0],h['params'][0],atol=3.e-6,rtol=1.e-5)
    assert split(m.arm_name)==['flat',k]

