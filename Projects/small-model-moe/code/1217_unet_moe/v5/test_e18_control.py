from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e1_model
import e1_report as report
import e1_train as train
from test_e1_model import X, base_model, one_thread
from test_e5_objective import config
from test_e6_rank import recipe


@pytest.mark.parametrize('source, scope, scale', [('input', 'tail', 2.), ('output', 'all', .5),
                                                 ('output', 'tail', 1.)])
def test_row_update_scales_loaded_adamw_step_only_during_mix(source, scope, scale):
    native_cfg = dict(config(), mix_credit='first_tail', mix_extra=.5)
    cfg = dict(native_cfg, row_source=source, row_scope=scope, row_scale=scale)
    train.validate_config(cfg)
    native = train.build_model(base_model(), native_cfg)
    changed = deepcopy(native)
    expected = torch.optim.AdamW(native.parameters(), lr=.003, weight_decay=.2, foreach=False)
    actual = torch.optim.AdamW(changed.parameters(), lr=.003, weight_decay=.2, foreach=False)
    for param in native.parameters():
        param.grad = torch.full_like(param, .02)
    expected.step()
    changed.load_state_dict(native.state_dict())
    actual.load_state_dict(deepcopy(expected.state_dict()))
    groups_array = np.arange(native.base.vocab) % 3
    groups = train.credit_groups(groups_array, X.device, cfg)
    torch.testing.assert_close(groups[0], torch.from_numpy(groups_array <= 1))
    selected = torch.from_numpy(groups_array > 1) if scope == 'tail' else slice(None)
    name = 'base.tok_emb.weight' if source == 'input' else 'base.lm_head.weight'
    before = native.state_dict()[name].clone()
    keep = torch.ones_like(X, dtype=torch.bool)
    y = X.roll(-1, 1)
    native_row = train.update(native, expected, None, X, y, keep, 1, native_cfg, [], groups=groups)
    row = train.update(changed, actual, None, X, y, keep, 1, cfg, [], groups=groups)
    assert row == native_row
    weights = native.state_dict()
    target = weights[name].clone()
    if scale != 1.:
        assert not torch.equal(target[selected], before[selected])
        target[selected] = before[selected] + scale * (target[selected] - before[selected])
    weights[name] = target
    train.verify_tree(changed.state_dict(), weights)
    train.verify_tree(actual.state_dict(), expected.state_dict())
    train.clock(actual, changed.parameters(), 2)

    native.load_state_dict(changed.state_dict())
    train.update(native, expected, None, X, y, keep, 2, native_cfg, [], groups=groups)
    train.update(changed, actual, None, X, y, keep, 2, cfg, [], groups=groups)
    train.verify_tree(changed.state_dict(), native.state_dict())
    train.verify_tree(actual.state_dict(), expected.state_dict())
    train.clock(actual, changed.parameters(), 3)


@pytest.mark.parametrize('mode', ('continuous', 'split'))
@pytest.mark.parametrize('side', ('query', 'key'))
@pytest.mark.parametrize('signal', ('prior_ffn', 'prior_read'))
def test_gate_reads_previous_output_and_keeps_native_start(mode, side, signal):
    plain = dict(recipe(mode), residual_rank=4, gain_side=side)
    cfg = dict(plain, gate_signal=signal)
    train.validate_config(dict(cfg, row_source='input', row_scope='tail', row_scale=2.,
                              mix_credit='first_tail', mix_extra=.5))
    baseline = train.build_model(base_model(), plain).eval()
    model = train.build_model(base_model(), cfg).eval()
    train.verify_tree(model.state_dict(), baseline.state_dict())
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        out = model(X, trace_choices=True)
        train.verify_tree(out, baseline(X, trace_choices=True))
        torch.testing.assert_close(out['logits'], model.base(X)['logits'], atol=0., rtol=0.)

    with torch.no_grad():
        for adapter in model.adapters:
            adapter.gate.bias[1] = .5
            adapter.gate.weight[1, 0] = .125
    linear, finish = F.linear, e1_model.finish
    reads, contributions, features, scores = {}, {}, {}, {}
    layers = list(model.base.layers)

    def record_linear(x, weight, bias=None):
        result = linear(x, weight, bias)
        for i, (layer, adapter) in enumerate(zip(layers, model.adapters, strict=True)):
            if weight is layer.attn.o_proj.weight:
                assert i not in reads
                reads[i] = result
            if weight is adapter.gate.weight:
                features[i], scores[i] = x, result
        return result

    def record_finish(layer, h, attention, **options):
        result = finish(layer, h, attention, **options)
        i = layers.index(layer)
        contributions[i] = result[0] - (h + reads[i])
        return result

    with (patch.object(F, 'linear', side_effect=record_linear),
          patch.object(e1_model, 'finish', side_effect=record_finish)):
        out = model(X)
    torch.testing.assert_close(features[0], model.base.layers[0].norm1(model.base.tok_emb(X)).detach(),
                               atol=0., rtol=0.)
    source = reads if signal == 'prior_read' else contributions
    for i in range(1, model.base.depth):
        previous = source[i - 1].detach().float()
        expected = previous / (previous.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        torch.testing.assert_close(features[i], expected, atol=5e-6, rtol=1e-5)
        assert features[i].dtype == torch.float32 and not features[i].requires_grad
    scores[1].sum().backward()
    assert model.adapters[1].gate.weight.grad.count_nonzero()
    assert all(param.grad is None for param in model.base.parameters())
    changed = X.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % model.base.vocab
    torch.testing.assert_close(model(changed)['logits'][:, :4], out['logits'][:, :4], atol=0., rtol=0.)


def test_control_config_restrictions_and_report_variables():
    cfg = dict(recipe('split'), residual_rank=4, gate_signal='prior_read')
    assert {*train.ROW_OPTIONS, 'gate_signal'} <= report.VARIABLE
    train.validate_config(cfg)
    for options in (dict(row_source='input'), dict(row_source='input', row_scope='tail', row_scale=0.),
                    dict(gate_signal='other'), dict(residual_rank=2), dict(gain_side='read_content'),
                    dict(gain_side='query', ffn_context='pair'), dict(mass_rule='free')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))
