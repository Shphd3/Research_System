"""Match 176-group evidence to standard Top-2 without injecting unused parameters."""
from test_paired_width import make
import pytest
import torch
from paired_width import is_control, joint_hashes
from work_budget import main_cost
from transfer import create


def test_geometry():
    recipe=make('risk_all_10_aligned_grouped_176_top_plain_bal_soft_assoc_select_both_center_8_128_gridpast1')
    torch.manual_seed(2824)
    candidate=create(**recipe)
    result=[]
    for control in ['pairedwidth176','wider1072','wider1552','pairedwidth','dense']:
        for mode in ['raw','bal','aux']:
            a='risk_all_10_aligned_fair_top_plain_'+mode+'_'+control
            assert is_control(a)==control.startswith('pairedwidth')
            model=make(a)
            torch.manual_seed(2824)
            m=create(**model)
            assert m.parts==0 and m.intra_layers==(1,3) and m.fair_style=='top'
            assert m.fair_balance==mode
            if control=='pairedwidth176':
                assert m.blocks[0].ffn.hidden_dim==2736
                assert m.blocks[1].ffn.hidden_dim==224
                assert joint_hashes(m)==dict(joint_hashes(candidate),reallocated=True)
                x=torch.randint(8192,(3,12))
                y=torch.randint(8192,(3,12))
                (-m.target(m.predict(x),x,y).mean()).backward()
                assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())
            cost,_=main_cost(model)
            result.append([control,mode,cost['total'],cost['active_train_mac'],cost['masked_train_mac']])
    ref,_=main_cost(recipe)
    print('176',ref['total'],ref['active_train_mac'],ref['masked_train_mac'])
    for control,mode,p,f,m in result:
        print(control,mode,p,f,m)
        if control=='pairedwidth176':
            assert abs(p/ref['total']-1)<.001
            assert abs(f/ref['active_train_mac']-1)<.001
        if control=='wider1072':
            assert abs(p/ref['total']-1)<.002
        if control=='wider1552':
            assert abs(f/ref['active_train_mac']-1)<.0005


@pytest.mark.parametrize('arm',[
    'risk_all_10_aligned_grouped_176_top_plain_bal_soft_pairedwidth176',
    'risk_all_10_aligned_fair_parallel_plain_raw_pairedwidth176',
    'risk_all_10_aligned_fair_top_both_aux_pairedwidth176'])
def test_bad_layout(arm):
    with pytest.raises(ValueError):create(**make(arm))


def test_other_dimensions_rejected():
    a=make('risk_all_10_aligned_fair_top_plain_raw_pairedwidth176',True)
    with pytest.raises(ValueError):create(**a)
