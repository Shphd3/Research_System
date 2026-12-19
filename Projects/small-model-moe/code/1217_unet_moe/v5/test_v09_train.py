from unittest.mock import Mock

import numpy as np
import pytest
import torch

import v06_train as train
from test_nat_gain import backbone, tokens
from test_v06_train import spec, statistics
from test_v08_train import config, extended, sided
from v09 import V09


CONTROLLERS = {'role': 2, 'parity': 2, 'cross': 2, 'head': 2, 'full': 4}


def fused(**options):
    return extended('fused', **(dict(center=1., jitter=0., gate_std=.6) | options))


def split(tying='role', **options):
    return fused(**(dict(label=tying, family='split', tying=tying) | options))


def test_config_allows_mixed_arms_and_checks_v09_contract():
    train.validate_config(config([spec('shared'), fused(), sided(),
                                  *(split(tying, view='prefix+match+sae') for tying in CONTROLLERS)]))
    arm = split()
    invalid = [dict(arm, **fields) for fields in (
        dict(tying='other'), dict(mode='learned'), dict(site='input'), dict(credit='expected'),
        dict(center=0.), dict(jitter=.07), dict(p0=1.), dict(gate_std=-.1), dict(cut=0.),
        dict(lr={'gain': .01}), dict(lr={'gain': -.01, 'gate': .01}), dict(family='split gate'),
        dict(view='none'), dict(view='prefix+prefix'), dict(view='sae+random'), dict(side='q'),
    )]
    invalid.append({key: value for key, value in arm.items() if key != 'family'})
    for candidate in invalid:
        with pytest.raises(AssertionError):
            train.validate_config(config([candidate]))


@pytest.mark.parametrize('tying,count', CONTROLLERS.items())
def test_build_initial_evaluation_and_budget(tying, count):
    base, stats = backbone('gg'), statistics()
    arm_cfg = split(tying, p0=.4, gate_std=.3, lr={'gain': .01, 'gate': .02})
    before = torch.random.get_rng_state()
    arm, optimizer = train.build_arm(base, arm_cfg, stats, 7)
    ref, _ = train.build_arm(base, fused(p0=.4, gate_std=.3), stats, 7)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert type(arm) is V09 and arm.tying == tying and arm.controllers == count
    gain, gate = optimizer.param_groups
    assert (gain['name'], gate['name']) == ('gain', 'gate')
    assert (gain['lr'], gate['lr']) == (.01, .02)
    assert gain['params'][0] is arm.delta
    assert gate['params'][0] is arm.gate.weight and gate['params'][1] is arm.gate.bias
    torch.testing.assert_close(arm.gate.weight, ref.gate.weight.repeat(count, 1), atol=0, rtol=0)
    torch.testing.assert_close(arm.gate.bias, ref.gate.bias.repeat(count), atol=0, rtol=0)

    words = tokens()[:, :9]
    length = words.shape[1] - 1
    with torch.no_grad():
        x = words[:, :-1]
        current = train.predict(arm, x, 'prefix', None, stats, {})
        legacy = train.predict(ref, x, 'prefix', None, stats, {})
        torch.testing.assert_close(current['logits'], legacy['logits'], atol=0, rtol=0)
        torch.testing.assert_close(current['controller_probs'], legacy['log_gate'].exp().unsqueeze(-2).expand_as(
            current['controller_probs']))
        values = train.evaluate(lambda text: train.predict(arm, text, 'prefix', None, stats, {}), words, len(words))
    assert values['route_ce'].shape == (*x.shape, 1)
    for metric in train.METRICS:
        np.testing.assert_array_equal(values[metric], values['top1'])

    actual, old = (train.budget(model, length, None, view='prefix') for model in (arm, ref))
    added = (count - 1) * 4 * (6 + 1)
    assert actual['trainable'] == 6 * base.dim + count * 4 * (6 + 1)
    for key in ('total', 'trainable', 'nominal_active_all', 'nominal_active_top1_private', 'nominal_active_top1_public'):
        assert actual[key] - old[key] == added
    assert actual['top1_k_cache_elements_per_document'] == old['top1_k_cache_elements_per_document'] == length * base.dim
    for path in ('all', 'top1'):
        for kind in ('full', 'causal'):
            key = f'{path}_{kind}_mac_per'
            extra = (count - 1) * 4 * 6
            assert actual[f'{key}_query'] - old[f'{key}_query'] == extra
            assert actual[f'{key}_document'] - old[f'{key}_document'] == length * extra


def test_update_valid_position_trace_and_checkpoint_resume(tmp_path):
    base, stats = backbone('fg', 'stack', 'g'), statistics()
    arm_cfg = split('cross')
    arm, optimizer = train.build_arm(base, arm_cfg, stats, 7)
    ref, ref_opt = train.build_arm(base, fused(), stats, 7)
    words = tokens()[:, :9]
    x, y = words[:, :-1], words[:, 1:]
    valid = torch.arange(x.shape[1]).expand_as(x) % 3 != 0
    n = int(valid.sum())
    exposure = dict(inputs=x.numel(), answers=n, tails=0, tail_targets_present=x.numel() - n, tail_inputs=0)

    def forward(model, text):
        return train.predict(model, text, 'prefix', None, stats, {})

    def advance(model, opt):
        call = Mock(side_effect=lambda text: forward(model, text))
        update = train.train_step(model, opt, call, x, y, valid, arm_cfg['cut'])
        assert call.call_count == 1
        return update

    with torch.no_grad():
        expected = forward(arm, x)['controller_probs'][valid].mean(0)
    initial_delta = arm.delta.detach().clone()
    update = advance(arm, optimizer)
    assert not torch.equal(arm.delta, initial_delta)
    assert update['admitted'] == n and not update['skip_gain']
    torch.testing.assert_close(update['controller_prob_mean'], expected)
    row = train.trace_row(2, 1, exposure, exposure, update, .1, .2)
    legacy_row = train.trace_row(2, 1, exposure, exposure, advance(ref, ref_opt), .1, .2)
    diagnostics = {f'controller_prob_mean_{c}_{r}' for c in range(arm.controllers) for r in range(4)}
    assert row.keys() - legacy_row.keys() == diagnostics and legacy_row.keys() <= row.keys()
    assert [row[f'top1_load_{r}'] for r in range(4)] == [n, 0, 0, 0]
    assert row['prior_mass_0'] == row['resp_mass_0'] == n
    for c in range(arm.controllers):
        observed = [row[f'controller_prob_mean_{c}_{r}'] for r in range(4)]
        assert observed == pytest.approx(expected[c].tolist())
    trace_path = tmp_path / 'trace.csv'
    train.nt.write_csv(trace_path, [row])
    assert train.nr.csv_rows(trace_path)[0].keys() == row.keys()

    path = tmp_path / 'mix.pt'
    torch.save(train.checkpoint_state(arm, optimizer), path)
    saved = torch.load(path, weights_only=True)
    assert saved['weights'].keys() == {'delta', 'gate.weight', 'gate.bias'}
    restored, restored_opt = train.build_arm(base, arm_cfg, stats, 7)
    train.restore_checkpoint(restored, restored_opt, saved)
    train.group_clocks(restored_opt, dict(gain=1, gate=1))
    train.assert_checkpoint_equal(train.checkpoint_state(restored, restored_opt), saved)
    with torch.no_grad():
        torch.testing.assert_close(forward(restored, x), forward(arm, x), atol=0, rtol=0)
    previous_gate = arm.gate.weight.detach().clone()
    torch.testing.assert_close(advance(restored, restored_opt), advance(arm, optimizer), atol=0, rtol=0)
    assert not torch.equal(arm.gate.weight, previous_gate)
    train.assert_checkpoint_equal(train.checkpoint_state(restored, restored_opt), train.checkpoint_state(arm, optimizer))
    train.group_clocks(restored_opt, dict(gain=2, gate=2))
