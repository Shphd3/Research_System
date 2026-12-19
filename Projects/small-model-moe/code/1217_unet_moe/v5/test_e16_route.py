from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

import e1_report as report
import e1_train as train
import e4_profile as profile
import e16_nested as nested
from test_e4_path import X, base_model, one_thread
from test_e6_rank import recipe


MODES = ('continuous', 'split')


def config(mode, rule):
    return dict(recipe(mode), residual_rank=4, mass_rule=rule, mix=2, review=1, eval_steps=[0, 2, 3])


def optimizers(model, cfg):
    return (torch.optim.AdamW(model.base.parameters(), lr=cfg['lr']), train.adapter_optimizer(model, cfg['adapter_lr']))


def clocks(model):
    gates = [0] * model.base.depth
    return gates, gates.copy() if model.mode == 'split' else None


@pytest.mark.parametrize('mode', MODES)
def test_common_bf16_start_and_exact_first_update_across_rules(mode):
    base = base_model()
    legacy = train.build_model(deepcopy(base), dict(recipe(mode), residual_rank=4))
    first = None
    for rule in nested.NESTED_MODES:
        cfg = config(mode, rule)
        train.validate_config(cfg)
        model = train.build_model(deepcopy(base), cfg)
        train.verify_tree(model.state_dict(), legacy.state_dict())
        assert train.parameter_budget(model) == train.parameter_budget(legacy)
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            with patch.object(nested, 'nested_read', wraps=nested.nested_read) as read:
                out = model.eval()(X)
            assert [call.args[-1] for call in read.call_args_list] == [rule] * base.depth
            native = base(X)
            for key in ('logits', 'aux', 'loads'):
                torch.testing.assert_close(out[key], native[key], atol=0., rtol=0.)
        model.train()
        keep = torch.ones_like(X, dtype=torch.bool)
        with patch.object(nested, 'nested_read', wraps=nested.nested_read) as read:
            row = train.update(model, *optimizers(model, cfg), X, X.roll(-1, 1), keep, 1, cfg, *clocks(model))
        assert [call.args[-1] for call in read.call_args_list] == ['free'] * base.depth
        assert row['mass_bootstrap'] == 1 and row['trial_positions'] == 0
        for adapter in model.adapters:
            assert adapter.gate.weight.grad.count_nonzero()
        report.audit_mass_fields(row, cfg, 1, base.depth, X.numel())
        snapshot = (row, tuple(p.grad for p in model.parameters()), model.state_dict())
        if first is None:
            first = snapshot
        else:
            train.verify_tree(snapshot, first)


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('rule', nested.NESTED_MODES)
def test_two_updates_use_actual_groups_and_profile_two_cost_classes(mode, rule):
    cfg = config(mode, rule)
    model = train.build_model(base_model(), cfg)
    optimizer, adapters = optimizers(model, cfg)
    gates, banks = clocks(model)
    x = X[:1]
    labels, keep = x.roll(-1, 1), torch.ones_like(x, dtype=torch.bool)
    rows, measured = [], {}
    for step in (1, 2):
        if step == 2:
            # Use the real gate with a boundary that splits the first layer's prefix into two groups.
            with torch.no_grad():
                normalized = model.base.layers[0].norm1(model.base.tok_emb(x))
                direction = normalized[0, 0]
                ordered = (normalized[0] @ direction).sort().values
                assert ordered[2] < ordered[3]
                gate = model.adapters[0].gate
                gate.weight.zero_()
                gate.bias.copy_(torch.tensor([0., 0., -2., -2.]))
                gate.weight[1].copy_(direction)
                gate.bias[1] = -(ordered[2] + ordered[3]) / 2
        grouped, invoked = [], []

        def capture(adapter, args, output):
            features, = args
            gate = adapter.gate
            logits = F.linear(features.detach().float(), gate.weight.float(), gate.bias.float())
            grouped.append(logits.detach().argmax(-1) if mode == 'continuous' else output[3])

        def observe(q, k0, k1, v, groups, method):
            invoked.append((groups, method))
            return original(q, k0, k1, v, groups, method)

        original = nested.nested_read
        with ExitStack() as hooks:
            for adapter in model.adapters:
                hooks.enter_context(adapter.register_forward_hook(capture))
            hooks.enter_context(patch.object(nested, 'nested_read', side_effect=observe))
            actual, measurement = profile.profile_call(lambda: train.update(
                model, optimizer, adapters, x, labels, keep, step, cfg, gates, banks))
        assert len(invoked) == model.base.depth
        for layer, ((groups, used), expected) in enumerate(zip(invoked, grouped, strict=True)):
            # Split uses the very same winner tensor returned by the adapter.
            torch.testing.assert_close(groups, expected, atol=0., rtol=0.)
            assert not groups.requires_grad and used == ('free' if step == 1 else rule)
            assert [actual[k] for k in train.mass_group_columns(layer)] == torch.bincount(groups.flatten(), minlength=4).tolist()
        report.audit_mass_fields(actual, cfg, step, model.base.depth, x.numel())
        saved = dict(actual, step=step, inputs=x.numel(), answers=x.numel(), phase='mix', probe_layer='',
                     step_cuda_seconds=.25, step_wall_seconds=.5)
        rows.append({key: str(value) for key, value in saved.items()})
        measured[step] = profile.operator_summary(measurement)

    assert rows[1]['mass_l0_g0'] == rows[1]['mass_l0_g1'] == '3'
    adapter = model.adapters[0]
    assert adapter.gate.weight.grad.count_nonzero() and adapter.private.grad[0].count_nonzero()
    if mode == 'split':
        assert not adapter.private.grad[1:].any()
        assert banks[0] == 1 and gates[0] == 2
    else:
        assert gates == [2] * model.base.depth
    control = int(rows[1]['mass_l0_g0'])
    changed = dict(rows[1], mass_l0_g0=control + 1)
    with pytest.raises(AssertionError):
        report.audit_mass_fields(changed, cfg, 2, model.base.depth, x.numel())
    if mode == 'split':
        changed['mass_l0_g1'] = control - 1
        with pytest.raises(AssertionError):
            report.audit_mass_fields(changed, cfg, 2, model.base.depth, x.numel())
    rows.append(dict(rows[1], step='3', phase='review'))
    reps, sampled = profile.sample_steps(rows, cfg, model.base.depth)
    assert reps == {(-1, True): 1, (-1, False): 2} and sampled == {1, 2}
    profile.check_sample_classes(rows, reps, measured)
    budget = list(profile.budget_rows('fixture', rows, reps, measured))
    assert [row['representative_step'] for row in budget] == [1, 2, 2]
    assert [row['mass_bootstrap'] for row in budget] == [1, 0, 0]
    assert budget[-1]['cumulative_flops'] == budget[0]['update_flops'] + 2 * budget[1]['update_flops']


@pytest.mark.parametrize('mode', MODES)
def test_eval_is_causal_and_uses_configured_rule(mode):
    model = train.build_model(base_model(), config(mode, 'within')).eval()
    rng = torch.Generator().manual_seed(16)
    with torch.no_grad():
        for adapter in model.adapters:
            adapter.gate.weight.copy_(torch.randn(adapter.gate.weight.shape, generator=rng))
        changed = X.clone()
        changed[:, 4:] = (changed[:, 4:] + 3) % model.base.vocab
        out = model(X, trace_choices=True)
        later = model(changed, trace_choices=True)
        torch.testing.assert_close(out['logits'][:, :4], later['logits'][:, :4], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out['mass_groups'][..., :4], later['mass_groups'][..., :4], atol=0., rtol=0.)
    with pytest.raises(AssertionError):
        model(X, mass_bootstrap=True)


def test_mass_configuration_rejects_other_training_options():
    cfg = config('split', 'within')
    for key in ('path_only', 'path_grad', 'residual_rank'):
        with pytest.raises(AssertionError):
            train.validate_config({name: value for name, value in cfg.items() if name != key})
    for fields in (dict(mode='standard'), dict(mass_rule=None), dict(mass_rule='other'),
                   dict(residual_rank=2), dict(gain_side='query'), dict(qk_scale=1.2), dict(v_scale=.8),
                   dict(path_grad='selected'), dict(advantage_scale=1.), dict(write_method='first'),
                   dict(transfer_method='last', transfer_coefficient=.4), dict(task_method='aligned', task_coefficient=.4),
                   dict(exclude_query='major'), dict(ffn_context='pair'), dict(mix_credit='first_choice', mix_extra=.5)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **fields))
