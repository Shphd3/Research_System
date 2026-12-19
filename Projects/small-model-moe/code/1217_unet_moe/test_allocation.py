"""A group rate still applies when the leaf parameter gets its own optional rate."""
import torch
import pytest
from branch import allocate
from multiscale import MultiScale

def test_expert_group_and_leaf():
    m=MultiScale()
    for rates,expect in [({'experts':.5},[.5,.5]),({'experts':.5,'expert_w1':0.},[0.,.5])]:
        opts=torch.optim.AdamW(m.parameters(),lr=torch.tensor(.01))
        allocate(m,opts,dict(all=.1,token=2,**rates))
        r={id(p):g['scale'] for g in opts.param_groups for p in g['params']}
        assert set(r)=={id(p) for p in m.parameters()}
        assert [r[id(p)] for p in [m.expert_w1,m.expert_w2]]==expect
        assert r[id(m.tok_emb.weight)]==2 and r[id(m.dec_attn.v_proj.weight)]==.1
    with pytest.raises(AssertionError):
        allocate(m,opts,{'expert_w77':1.})

