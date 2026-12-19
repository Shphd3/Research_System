import copy
import torch
import pytest
from paired_width import joint_hashes,original_hashes
from transfer import create
from work_budget import main_cost


def make(arm,large=False):
    return dict(arm=arm,vocab=16384 if large else 8192,dim=512 if large else 256,
                layers=6 if large else 4,rank=256 if large else 128,span=256,heads=8 if large else 4)


@pytest.mark.parametrize('large',[False,True])
def test_top2(large):
    primary='risk_all_10_aligned_fair_top_plain_bal_assoc_select_both_center_8_128_gridpast1'
    ref=make(primary,large)
    ref_cost,_=main_cost(ref)
    torch.manual_seed(77)
    m=create(**ref)
    a=joint_hashes(m)
    for mode in ['bal','raw','aux']:
        baseline=make('risk_all_10_aligned_fair_top_plain_'+mode+'_pairedwidth',large)
        torch.manual_seed(77)
        b=create(**baseline)
        v=joint_hashes(b)
        assert a==dict(v,reallocated=False)
        for src,dst in zip(m.intra_routers,b.intra_routers):
            assert torch.equal(src.weight,dst.weight)
        assert b.parts==0 and b.fair_style=='top'
        n=544 if large else 112
        for src,dst in zip([m.blocks[1].ffn,m.intra_extra_ffns[0]],[b.blocks[1].ffn,b.intra_extra_ffns[0]]):
            for k in ['w_gate','w_up','w_down']:
                u=getattr(src,k).weight
                v=getattr(dst,k).weight
                axis=int(k=='w_down')
                for s,t in zip(u.chunk(2,axis),v.chunk(2,axis)):
                    assert torch.equal(s.narrow(axis,0,n),t)
        # One fully used scalar changing must be detected by the actual comparison.
        with torch.no_grad():
            b.blocks[1].ffn.w_down.weight[0,n].add_(1.)
        assert joint_hashes(b)['ordinary_sha256']!=a['ordinary_sha256']
        del b
        cost,_=main_cost(baseline)
        assert abs(cost['total']/ref_cost['total']-1)<.002
        assert abs(cost['active_train_mac']/ref_cost['active_train_mac']-1)<.003


def test_detection():
    d=dict(ordinary_sha256=1,additional_sha256=2,parallel_width=224,reallocated=True)
    p=dict(model=dict(arm='aligned_fair_top_plain_aux_pairedwidth'),
           trunk_sha256='tr',expert_sha256='ex',widened_trunk_sha256='wi',width_check=d)
    q=dict(model=dict(arm='aligned_fair_top_plain_aux_dense'),
           trunk_sha256='tr0',expert_sha256='ex0',width_check=dict(d,reallocated=False))
    assert original_hashes([q,p])=='tr0'
    for k in d:
        modified=copy.deepcopy(p);modified['width_check'][k]='BROKEN'
        with pytest.raises(AssertionError):original_hashes([q,modified])
    with pytest.raises(AssertionError):original_hashes([q,dict(q,trunk_sha256='broken'),p])
    with pytest.raises(AssertionError):original_hashes([q,p,dict(p,expert_sha256='broken')])

