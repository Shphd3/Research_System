import torch
import pytest
from transfer import create

def start(arm,seed=556):
    torch.manual_seed(seed)
    return create(arm,dim=128,layers=2,heads=4,rank=32,vocab=1024,span=35)

@pytest.mark.parametrize('base',['fair_top_plain_bal_', 'grouped_8_top_plain_aux_soft_'])
def test_aligned(base):
    m=start(base+'dense')
    x=torch.randint(0,1024,(8,32))
    old=m.eval().encode(x)
    for readout in ['dense','gridpast1','lean_error_direct_4_gridpast1','lean_free_map_4_gridpast1',
                    'study_post_4_128_gridpast1','feature_gatep_both_joint32_256_128_gridpast1']:
        alt=start('risk_all_10_aligned_'+base+readout).eval()
        assert torch.equal(old,alt.encode(x))
        for k,p in m.named_parameters():assert torch.equal(p,alt.get_parameter(k)),k
        if readout.startswith('lean_'):
            a=alt.predict(x,disable=('lean',))
            b=start('aligned_'+base+'gridpast1').eval().predict(x)
            for u,v in zip(a,b):assert torch.equal(u,v)


@pytest.mark.parametrize('n',[32,64,96,128])
def test_wider(n):
    from compensate import backbone
    base=start('aligned_fair_top_plain_raw_dense')
    big=start(f'aligned_fair_top_plain_raw_wider{n}')
    assert sum(p.numel() for p in big.parameters())-sum(p.numel() for p in base.parameters())==n*3*128
    from numpy import array_equal
    assert all(array_equal(t,dict(backbone(big))[key]) for key,t in backbone(base))
    assert all(torch.equal(big.state_dict()[k],v) for k,v in base.state_dict().items() if k not in big.common_axes)
    x=torch.randint(0,1024,(7,35))
    assert not torch.equal(base.encode(x),big.encode(x))
    loss=-big.target(big.predict(x),x,x.roll(-1,1)).mean()
    loss.backward()
    for key,(axis,width) in big.common_axes.items():
        assert big.get_parameter(key).grad.narrow(axis,width,n).abs().min()>0

