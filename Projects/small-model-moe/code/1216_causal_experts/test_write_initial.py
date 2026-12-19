"""Exact single-parameter initialization comparison for the S24 factorial."""
import pytest
import torch
from transfer import create

@pytest.mark.parametrize('suffix,key',[
 ('operator_gated_both_unit_4_16_gridpast1','query_write_a'),
 ('nonlinear_gated_both_unit_4_16_gridpast1','query_write_a'),
 ('average_gated_both_unit_4_16_gridpast1','query_write_a'),
 ('feature_gated_both_top32_64_16_gridpast1','feature_write_a'),
 ('aligned_grouped_4_top_plain_bal_soft_operator_gated_both_unit_4_16_gridpast1','query_write_a')])
def test_initial(suffix,key):
    def model(p):
        torch.manual_seed(42)
        m=create('risk_all_10_'+p+suffix,vocab=64,dim=64,layers=2,heads=4,span=24,rank=16)
        return m.state_dict(),torch.get_rng_state()
    x,a=model('')
    y,b=model('write20_')
    assert (a==b).all() and x.keys()==y.keys()
    assert [n for n in x if not torch.equal(x[n],y[n])]==[key]
    assert y[key].item()==pytest.approx(.2)
    assert x[key].item()==0.
    if 'feature_' in suffix:
        suffix=suffix.replace('gated','gatep')
        z,_=model('')
        assert all(torch.equal(z[k],y[k]) for k in y)

