from copy import deepcopy

import numpy as np
import pytest
import torch

import e93_fallback as fallback
import e93_replace as replace
from test_e82_policy import config as policy_config


class PrefixModel(torch.nn.Module):
    def __init__(self, method):
        super().__init__()
        self.gate = fallback.QueryFallback(torch.empty(0), 1, method, 1)
        with torch.no_grad():
            self.gate.w.fill_(.25)
            self.gate.b.fill_(.3)

    def forward(self, x):
        assert not self.training and not torch.is_grad_enabled()
        z = x.float().cumsum(1).unsqueeze(-1)
        mass = x.float() / 2.
        a = self.gate(z, mass)
        return {'logits': a * x.new_tensor([1., 0., -1.])}


def test_calibration_uses_global_weighted_mean_and_causal_inputs():
    model = PrefixModel('ce')
    x = torch.tensor([[0, 1, 3], [1, 2, 2], [0, 0, 1]])
    result = replace.calibrate(model, model.gate, x, 2)
    p = (x.float().cumsum(1) * .25 + .3 + fallback.INITIAL_LOGIT).sigmoid().double()
    w = 1. - (x.double() / 2.).clamp(0., 1.)
    assert result['denominator'] == w.sum().item()
    assert result['numerator'] == pytest.approx((w * p).sum().item(), abs=1e-7)
    assert result['p_bar'] == pytest.approx((w * p).sum().item() / w.sum().item(), abs=1e-7)
    assert result['positions'] == x.numel() and model.training
    with replace.trainer.evaluating(model), replace.observe(model.gate) as records:
        replace.trainer.predict(model, x)
        replace.trainer.predict(model, x[:, :2])
        for full, prefix in zip(*records, strict=True):
            torch.testing.assert_close(full[:, :2], prefix, atol=0., rtol=0.)
    assert model.gate._record is None


def test_zero_weight_positions_and_undefined_calibration():
    model = PrefixModel('ce')
    with pytest.raises(AssertionError, match='No positive calibration weight'):
        replace.calibrate(model, model.gate, torch.full((2, 3), 2), 1)
    with replace.trainer.evaluating(model), replace.observe(model.gate, fixed=.9) as records:
        replace.trainer.predict(model, torch.tensor([[2, 3]]))
        (m, p, a), = records
        torch.testing.assert_close(p, torch.full_like(m, .9), atol=0., rtol=0.)
        torch.testing.assert_close(a, torch.ones_like(m), atol=0., rtol=0.)


@pytest.mark.parametrize('method', ('ce', 'constant'))
def test_replacement_and_restore_with_e91(method):
    model = PrefixModel(method)
    words = torch.tensor([[0, 1, 2, 0], [1, 0, 1, 2], [2, 1, 0, 1]])
    common = torch.tensor([True, False, False])
    before = deepcopy(model.state_dict())
    calibration = replace.calibrate(model, model.gate, words[:, :-1], 2)
    factual, sites, first, native = replace.evaluate(model, model.gate, words, common, 2)
    fixed, fixed_sites, fixed_first, gate = replace.evaluate(model, model.gate, words, common, 2,
                                                            fixed=calibration['p_bar_fp32'])
    replace.check_gate_pair(native, gate, first, fixed_first, calibration, method)
    with replace.trainer.evaluating(model):
        with pytest.raises(RuntimeError, match='fixture'):
            with replace.observe(model.gate, fixed=.9):
                replace.trainer.predict(model, words[:2, :-1])
                raise RuntimeError('fixture')
        restored = replace.trainer.predict(model, words[:2, :-1])
    torch.testing.assert_close(restored, first, atol=0., rtol=0.)
    replace.trainer.verify_tree(model.state_dict(), before)
    assert model.gate._record is None and not model.gate._forward_hooks
    for key in sites:
        np.testing.assert_array_equal(sites[key], fixed_sites[key])
    for panel in (factual, fixed):
        assert panel.shape == (3, 3, 5)
        replace.partition.verify_terms(panel)
    if method == 'constant':
        np.testing.assert_allclose(factual, fixed, atol=2 * replace.FP32_EPS, rtol=0.)
    else:
        assert np.any(native['a'] != gate['a']) and np.any(factual != fixed)


def test_design_requires_exact_sealed_comparison():
    cfg = dict(policy_config('policy_frequency'), test_rows=1024)
    start = cfg['test_start']
    anchor = dict(tag=replace.ANCHOR, cfg=cfg, refs={'base_fingerprint': 'parent'},
                  stream={'test': {'span': [start, start + 1024]}, 'train': {'sha256': 'training'}},
                  finish={'base_blocks_before': {'layer': 'initial'}})
    arms = [dict(deepcopy(anchor), tag=name, cfg=dict(cfg, q_fallback=method)) for name, method in replace.ARMS]
    replace.verify_design(anchor, arms)
    for patch in (dict(tag='other'), dict(cfg=dict(arms[0]['cfg'], lr=.01)),
                  dict(cfg=dict(arms[0]['cfg'], q_fallback='shuffle')),
                  dict(refs={'base_fingerprint': 'other'}),
                  dict(stream=dict(anchor['stream'], train={'sha256': 'other'})),
                  dict(finish={'base_blocks_before': {'layer': 'other'}})):
        with pytest.raises(AssertionError):
            replace.verify_design(anchor, [arms[0] | patch, *arms[1:]])
