from copy import deepcopy

import numpy as np
import pytest
import torch

import e1_report as report
import e1_train as train
import e4_profile as profile
import e10_write as write
from test_e4_path import base_model, one_thread
from test_e5_objective import config


WORDS = torch.tensor([[2, 3, 3, 3, 4, 2, 3, 0], [0, 4, 2, 4, 2, 1, 3, 0]])
GROUPS = np.array([0, 1] + [2] * 11)


def recipe(mode, method):
    cfg = dict(config(), mode=mode, gain_side='query', residual_rank=4, public=.25, offset=0., spread=.025,
               write_method=method)
    if mode == 'split':
        cfg.update(path_only=True, path_grad='ste')
    return cfg


def stepper(model, cfg):
    optimizer = torch.optim.AdamW(model.base.parameters(), lr=cfg['lr'])
    adapters = train.adapter_optimizer(model, cfg['adapter_lr'])
    gates = [0] * model.base.depth
    banks = [0] * model.base.depth if model.mode == 'split' else None
    groups = train.credit_groups(GROUPS, WORDS.device, cfg)

    def update(step, keep):
        return train.update(model, optimizer, adapters, WORDS[:, :-1], WORDS[:, 1:], keep,
                            step, cfg, gates, banks, groups=groups)

    return update, gates, banks


@pytest.mark.parametrize('mode', ('continuous', 'split'))
@pytest.mark.parametrize('method', ('first', 'random'))
def test_mix_swaps_only_private_gradients_and_review_uses_native_path(mode, method, tmp_path, monkeypatch):
    cfg = recipe(mode, method)
    train.validate_config(cfg)
    plain = dict(cfg)
    del plain['write_method']
    model = train.build_model(base_model(), cfg)
    with torch.no_grad():
        for adapter in model.adapters:
            adapter.gate.bias[1] = 2.
    reference = deepcopy(model)
    # Exercise gate isolation even when the joint adapter clip binds.
    for arm in (model, reference):
        for adapter in arm.adapters:
            adapter.gate.bias.register_hook(lambda grad: 1e5 * grad)
    update, gates, banks = stepper(model, cfg)
    native, native_gates, native_banks = stepper(reference, plain)
    x, y = WORDS[:, :-1], WORDS[:, 1:]
    keep = torch.ones_like(y, dtype=torch.bool)
    mixed = update(1, keep)
    control = native(1, keep)
    assert [mixed[key] for key in ('ce', 'aux', 'objective')] == [control[key] for key in ('ce', 'aux', 'objective')]
    assert mixed['write_loss'] > 0. and mixed['write_new_norm'] > 0.
    private_ids = {id(adapter.private) for adapter in model.adapters}
    for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
        if id(actual) not in private_ids:
            torch.testing.assert_close(actual.grad, expected.grad, atol=0., rtol=0.)
            torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
    assert any(not torch.equal(a.private.grad, b.private.grad) for a, b in zip(model.adapters, reference.adapters, strict=True))
    assert gates == native_gates and banks == native_banks
    args = (x.numpy(), y.numpy(), GROUPS)
    fields = report.audit_write(mixed, cfg, 'mix', *args)
    for override in (dict(write_count=0), dict(write_denominator=y.numel() - 1), dict(write_first=-1),
                     dict(write_tail=0), dict(write_cosine=1.1), dict(write_original_norm=-1.),
                     dict(write_new_norm=float('nan')), dict(write_new_norm=0., write_cosine=.5)):
        with pytest.raises(AssertionError):
            report.audit_write(dict(mixed, **override), cfg, 'mix', *args)

    def forbidden(*args, **kwargs):
        pytest.fail('review invoked gradient replacement')

    monkeypatch.setattr(write, 'write_gradients', forbidden)
    monkeypatch.setattr(write, 'replace_gradients', forbidden)
    keep = y <= 1
    # The review path must apply the native write to a private bank.
    with torch.no_grad():
        for adapter in model.adapters:
            adapter.gate.bias[1] = 6.
    before = [adapter.private.detach().clone() for adapter in model.adapters]
    reviewed = update(2, keep)
    review_fields = report.audit_write(reviewed, cfg, 'review', *args)
    assert review_fields == write.zero_fields()
    assert reviewed['objective'] == pytest.approx(reviewed['ce'] + train.BALANCE * reviewed['aux'])
    assert any(not torch.equal(adapter.private, previous) for adapter, previous in zip(model.adapters, before, strict=True))
    with pytest.raises(AssertionError):
        report.audit_write(dict(reviewed, write_loss=.05), cfg, 'review', *args)
    trace, tokens = [], 0
    with train.event_writer(tmp_path) as events:
        for step, row, audited, answers in ((1, mixed, fields, y.numel()), (2, reviewed, review_fields, int(keep.sum()))):
            tokens += answers
            train.log_update(events, dict(row, step=step, answers_total=tokens, answers=answers), cfg['lr'])
            trace.append(dict(step=step, tokens=tokens, answers=answers, ce=row['ce'], aux=row['aux'],
                              objective=row['objective'], **audited))
    arm = dict(root=tmp_path, cfg=cfg, finish=dict(events=dict(last_step=2, last_token=tokens)))
    report.audit_events(arm, trace)
    with pytest.raises(AssertionError):
        report.audit_events(arm, [dict(trace[0], write_loss=0.), trace[1]])


def test_public_initial_mix_runs_vjp_without_writing_private_banks():
    cfg = recipe('split', 'first')
    model = train.build_model(base_model(), cfg)
    update, gates, banks = stepper(model, cfg)
    before = [adapter.private.detach().clone() for adapter in model.adapters]
    row = update(1, torch.ones_like(WORDS[:, 1:], dtype=torch.bool))
    assert row['write_count'] > 0
    assert row['write_original_norm'] == row['write_new_norm'] == row['write_cosine'] == 0.
    assert gates == [1, 1, 1] and banks == [0, 0, 0]
    for adapter, previous in zip(model.adapters, before, strict=True):
        assert adapter.private.grad is None
        torch.testing.assert_close(adapter.private, previous, atol=0., rtol=0.)


def test_profile_counts_real_vjp_and_profiles_review_separately():
    cfg = dict(recipe('continuous', 'random'), mix=2, eval_steps=[0, 2, 3])
    update, _, _ = stepper(train.build_model(base_model(), cfg), cfg)
    y = WORDS[:, 1:]
    trace, measurements = [], {}
    for step, phase in enumerate(('mix', 'mix', 'review'), 1):
        keep = torch.ones_like(y, dtype=torch.bool) if phase == 'mix' else y <= 1
        actual, operators = profile.profile_call(lambda: update(step, keep))
        archived = {key: str(value) for key, value in actual.items()}
        archived.update(step=str(step), phase=phase, probe_layer='', inputs=str(y.numel()), answers=str(int(keep.sum())),
                        step_cuda_seconds='.25', step_wall_seconds='.5')
        profile.check_write_replay(profile.write_replay_record(actual, archived), archived)
        for override in (dict(write_count=100), dict(write_new_norm=100.), dict(objective=100.)):
            with pytest.raises(AssertionError):
                profile.check_write_replay(profile.write_replay_record(dict(actual, **override), archived), archived)
        trace.append(archived)
        measurements[step] = profile.operator_summary(operators)
    samples, steps = profile.sample_steps(trace, cfg, 3)
    assert samples == {(-1, True): 1, (-1, False): 3} and steps == {1, 2, 3}
    profile.check_sample_classes(trace, samples, measurements)
    rows = list(profile.budget_rows('e10', trace, samples, measurements))
    first, second, review = (row['update_flops'] for row in rows)
    assert first == second > review > 0
    assert rows[-1]['cumulative_flops'] == first + second + review


def test_write_recipe_rejects_other_paths_and_teachers():
    cfg = recipe('split', 'first')
    for options in (dict(write_method='all'), dict(gain_side='key'), dict(residual_rank=None),
                    dict(path_only=False), dict(path_grad='selected'), dict(review_credit='within_common'),
                    dict(transfer_method='last', transfer_coefficient=.4), dict(task_method='aligned', task_coefficient=.4)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))
