"""Stage boundaries, replay, fair cost, identical parent and gradient masking."""
import torch
import pytest
from work_budget import main_cost
from transfer import create

KW=dict(vocab=116,dim=128,layers=2,heads=4,span=35,rank=64)
BASE='risk_all_10_aligned_fair_top_plain_bal_'
HEAD='parallelmem_add_full_dynamic_10_8_contrast_sphere_100_25_exp_event_4_128_gridpast1'


def create_stage(style=None,hold=25,ramp=10):
    torch.manual_seed(2338)
    return create(arm=BASE+(f'staged_{style}_{hold}_{ramp}_' if style else '')+HEAD,**KW).eval()


@pytest.mark.parametrize('style',['event','context','neither','both','wash'])
@pytest.mark.parametrize('hold,ramp',[(25,10),(50,0),(75,25)])
def test_schedule(style,hold,ramp):
    model=create_stage(style,hold,ramp)
    plain=create_stage()
    for k,v in plain.state_dict().items():torch.testing.assert_close(model.state_dict()[k],v)
    x=torch.randint(1,116,(3,35))
    pub,ref,info=plain.traces(x)
    event=plain.predict(x,'removectx')
    prev=plain.predict(x,'removeevent')
    for fraction in (0.,hold/100.,(hold+ramp/2)/100.,1.):
        model.set_read_progress(fraction)
        _,rev,t=model.traces(x)
        if fraction<=hold/100. or fraction==1.:
            expected=(event if style=='wash' else ref) if fraction==1. else dict(
                context=prev,both=ref,wash=ref,neither=pub,event=event)[style]
            torch.testing.assert_close(rev,expected,atol=4.e-6,rtol=1.e-6)
        elif style!='both':
            assert abs(model.introduced.item()-.5)<1.e-6
        for k in ('u','r'):
            torch.testing.assert_close(t[k],info[k])
        torch.testing.assert_close(model.predict(x[:,:13])[0],rev[0][:,:13],atol=6.e-5,rtol=1.e-5)
        # Reload exactly as the first forward of a recovered checkpoint.
        new=create_stage(style,hold,ramp)
        new.load_state_dict(model.state_dict(),strict=True)
        torch.testing.assert_close(rev,new.predict(x),atol=0.,rtol=0.)
    model.set_read_progress(0.)
    (-model.predict(x)[0][...,4].mean()).backward()
    def live(p):
        return p.grad is not None and bool(p.grad.abs().max()>0.)
    assert live(model.operator_a)==(style not in ('context','neither'))
    assert live(model.shared_grouped.B)==(style not in ('event','neither'))
    for bad in [1.1,-.1,float('nan'),float('inf')]:
        with pytest.raises(ValueError):model.set_read_progress(bad)


def test_cost_equivalence():
    rows=[main_cost(dict(KW,arm=BASE+prefix+HEAD))[0] for prefix in ('','staged_event_25_10_','staged_context_25_10_')]
    for k in ('total','active','active_train_mac','masked_train_mac'):
        assert len({r[k] for r in rows})==1

