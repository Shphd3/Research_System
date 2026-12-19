from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
import torch

import e1_report as report
import e1_train as train
import e4_profile as profile
import e66_velocity as velocity
from per_layer import PerLayer
from test_e5_objective import config


def arm_config(rule=None):
    cfg = dict(config(), corpus='dclm_e2e', train_start=train.E2E_RANGES['e2e_train'][0],
               test_start=train.E2E_RANGES['e2e_dev'][0], mix=2, eval_steps=[0, 2, 3],
               ffn_execution='selected', ffn_velocity='fresh')
    if rule is not None:
        cfg.update(mode='continuous', reuse_gate=rule)
    return cfg


@pytest.mark.parametrize('rule', (None, 'rec_match_half', 'soft_detach'))
def test_velocity_config(rule):
    cfg = arm_config(rule)
    for method in velocity.METHODS:
        train.validate_config(dict(cfg, ffn_velocity=method, qk_scale=.5, v_scale=2.))
    for options in (dict(ffn_velocity='other'), dict(corpus='dclm_extra'), dict(batch=8),
                    dict(ffn_execution=None), dict(mode='split'), dict(reuse_gate='feat_pair'),
                    dict(mix_credit='raw_tail', mix_extra=.1), dict(review_credit='within_common'),
                    dict(ffn_write='native'), dict(row_source='input', row_scope='all', row_scale=1.),
                    dict(router_credit='lm')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))


def optimizers(model):
    base = torch.optim.AdamW(model.base.parameters(), lr=torch.tensor(.003), betas=(.9, .95), foreach=False)
    for parameter in model.base.parameters():
        base.state[parameter].update(step=torch.tensor(float(train.PARENT_STEPS)),
                                     exp_avg=torch.zeros_like(parameter), exp_avg_sq=torch.full_like(parameter, .01))
    adapters = train.adapter_optimizer(model, .002)
    return base, adapters, [0] * model.base.depth if adapters is not None else []


def without_velocity(row):
    return {key: value for key, value in row.items() if not key.startswith('e66_')}


@pytest.mark.parametrize('rule', (None, 'rec_match_half', 'soft_detach'))
def test_real_e1_updates_and_review(rule):
    cfg = arm_config(rule)
    native_cfg = {key: value for key, value in cfg.items() if key != 'ffn_velocity'}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(66)
        base = PerLayer(vocab=16, dim=8, heads=2, span=256, experts=4, hidden=8, depth=2,
                        balance='aux', rotary=True)
    model = train.build_model(base, cfg)
    native = deepcopy(model)
    opt, adapters, clocks = optimizers(model)
    native_opt, native_adapters, native_clocks = optimizers(native)
    rng = torch.Generator().manual_seed(67)
    x = torch.randint(16, (8, 256), generator=rng).repeat_interleave(2, dim=0)
    y = (x.roll(-1, 1) + 1) % 16
    keep = torch.ones_like(x, dtype=torch.bool)
    vocab_groups = np.arange(16) % 3
    assert train.credit_groups(vocab_groups, x.device, native_cfg) is None
    groups = train.credit_groups(vocab_groups, x.device, cfg)
    assert groups[0].tolist() == (vocab_groups <= 1).tolist()

    def update(model, opt, adapters, clocks, step, cfg, mask, **kwargs):
        return train.update(model, opt, adapters, x, y, mask, step, cfg, clocks, **kwargs)

    for step in (1, 2):
        actual = update(model, opt, adapters, clocks, step, cfg, keep, groups=groups)
        expected = update(native, native_opt, native_adapters, native_clocks, step, native_cfg, keep)
        assert not hasattr(native, '_e66_previous_write')
        report.audit_velocity(actual, cfg, step, 'mix', base.depth)
        if step == 1:
            assert without_velocity(actual) == expected
            train.verify_tree(model.state_dict(), native.state_dict())
            train.verify_tree(opt.state_dict(), native_opt.state_dict())
            assert actual['e66_warmup'] == base.depth
        else:
            assert actual['e66_active'] == base.depth and actual['e66_sampled'] == actual['e66_matched'] == 512 * base.depth
            for key in ('ce', 'aux', 'objective'):
                assert actual[key] == expected[key]
            assert actual['base_grad_norm'] == pytest.approx(expected['base_grad_norm'], rel=1e-6)
            for (name, param), reference in zip(model.named_parameters(), native.parameters(), strict=True):
                if name.endswith('router.weight'):
                    assert not torch.equal(param.grad, reference.grad)
                else:
                    torch.testing.assert_close(param.grad, reference.grad, atol=1e-8, rtol=1e-6)
    assert not hasattr(model, '_e66_previous_write')
    train.check_clocks(model, opt, adapters, 2, clocks)
    native.load_state_dict(model.state_dict(), strict=True)
    native_opt.load_state_dict(deepcopy(opt.state_dict()))
    if adapters is not None:
        native_adapters.load_state_dict(deepcopy(adapters.state_dict()))
    review = groups[0][y]
    with patch.object(velocity, 'capture', side_effect=AssertionError('review capture')):
        actual = update(model, opt, adapters, clocks, 3, cfg, review)
    expected = update(native, native_opt, native_adapters, native_clocks, 3, native_cfg, review)
    assert without_velocity(actual) == expected and actual['e66_enabled'] == 0
    assert all(actual[key] is None for key in (*train.VELOCITY_COUNTS[1:], *train.VELOCITY_VALUES))
    report.audit_velocity(actual, cfg, 3, 'review', base.depth)
    train.verify_tree(model.state_dict(), native.state_dict())
    train.verify_tree(opt.state_dict(), native_opt.state_dict())
    train.check_clocks(model, opt, adapters, 3, clocks)


def test_velocity_trace_and_profile_charge_sampled_positions_even_without_pairs():
    cfg = arm_config()
    keys = (*train.VELOCITY_COUNTS, *train.VELOCITY_VALUES)
    warmup = dict.fromkeys(keys, 0) | dict(e66_enabled=1, e66_warmup=1)
    teacher = dict.fromkeys(keys, 0) | dict(e66_enabled=1, e66_sampled=512, e66_no_pairs=1)
    disabled = dict.fromkeys(keys, '') | dict(e66_enabled=0)
    trace = [dict(step=i, phase='mix' if i <= 2 else 'review', probe_layer='', probe_admitted='0',
                  inputs='4096', answers='4096' if i <= 2 else '2048', step_cuda_seconds='.25',
                  step_wall_seconds='.5', base_grad_norm=1., **fields)
             for i, fields in enumerate((warmup, teacher, disabled), 1)]
    for index, change in ((0, dict(e66_warmup=0)), (1, dict(e66_sampled=0)),
                          (1, dict(e66_active=1)), (1, dict(e66_matched=3)),
                          (1, dict(e66_agree_n=1)), (1, dict(e66_norm_error=.1)),
                          (1, dict(e66_cos=float('nan'))), (2, dict(e66_matched=0))):
        row = dict(trace[index], **change)
        with pytest.raises(AssertionError):
            report.audit_velocity(row, cfg, index + 1, row['phase'], 1)
    samples, steps = profile.sample_steps(trace, cfg, 1)
    assert samples == {(-1, False): 1, (-1, True): 2} and steps == {1, 2}
    extra = profile.velocity_matrix_flops(512, dict(experts=4, dim=8, hidden=8))
    assert extra == 557056
    profiles = {1: dict(matrix_attention_flops=100), 2: dict(matrix_attention_flops=100 + extra)}
    rows = list(profile.budget_rows('fixture', trace, samples, profiles))
    assert [row['representative_step'] for row in rows] == [1, 2, 1]
    assert [row['e66_sampled'] for row in rows] == [0, 512, None]
    total = list(profile.phase_rows('fixture', rows))[-1]
    assert total['answers'] == 10240 and total['flops_per_input'] == (300 + extra) / 12288
    actual = dict(teacher, base_grad_norm=1., ce=2., aux=1., objective=2.01)
    profile.check_velocity_replay(actual, trace[1], cfg, 2, 1)
    with pytest.raises(AssertionError):
        profile.check_velocity_replay(dict(actual, e66_no_pairs=0, e66_matched=2, e66_active=1), trace[1], cfg, 2, 1)
