from copy import deepcopy

import numpy as np
import pytest
import torch

import e1_report as report
import e1_train as train
import e4_profile as profile
import e9_task
from test_e4_path import base_model, one_thread
from test_e5_objective import config


WORDS = torch.tensor([[2, 3, 3, 3, 4, 2, 3, 0], [0, 4, 2, 4, 2, 1, 3, 0]])
VOCAB_GROUPS = np.array([0, 1] + [2] * 11)


def recipe(mode, method):
    cfg = dict(config(), mode=mode, gain_side='query', residual_rank=4, public=.25, offset=0., spread=.025,
               task_method=method, task_coefficient=.4)
    if mode == 'split':
        cfg.update(path_only=True, path_grad='ste')
    return cfg


def optimizers(model, cfg):
    return (torch.optim.AdamW(model.base.parameters(), lr=cfg['lr']),
            train.adapter_optimizer(model, cfg['adapter_lr']))


@pytest.mark.parametrize('mode', ('continuous', 'split'))
@pytest.mark.parametrize('method', ('aligned', 'shuffle'))
def test_task_mix_and_review_on_full_model(mode, method, tmp_path, monkeypatch):
    cfg = recipe(mode, method)
    train.validate_config(cfg)
    plain = {key: value for key, value in cfg.items() if key not in train.TASK_OPTIONS}
    model = train.build_model(base_model(), cfg)
    reference = deepcopy(model)
    optimizer, adapters = optimizers(model, cfg)
    optimizer_ref, adapters_ref = optimizers(reference, cfg)
    gates = [0] * model.base.depth
    banks = [0] * model.base.depth if mode == 'split' else None
    x, y = WORDS[:, :-1], WORDS[:, 1:]
    groups = train.credit_groups(VOCAB_GROUPS, x.device, cfg)
    assert groups[0][y].sum() == 3
    keep = torch.ones_like(y, dtype=torch.bool)
    control = train.update(reference, optimizer_ref, adapters_ref, x, y, keep, 1, plain, list(gates),
                           None if banks is None else list(banks))
    mixed = train.update(model, optimizer, adapters, x, y, keep, 1, cfg, gates, banks, groups=groups)
    assert mixed['ce'] == control['ce'] and mixed['aux'] == control['aux']
    assert mixed['task_weighted'] > 0. and mixed['objective'] == pytest.approx(control['objective'] + mixed['task_weighted'])
    for actual, expected in zip(model.base.parameters(), reference.base.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, atol=0., rtol=0.)
        torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
    assert any(not torch.equal(a.gate.bias.grad, b.gate.bias.grad)
               for a, b in zip(model.adapters, reference.adapters, strict=True))
    assert gates == [1, 1, 1]
    if banks is not None:
        assert banks == [0, 0, 0]
    audit_args = (model.base.depth, x.numpy(), y.numpy(), VOCAB_GROUPS)
    task_mix = report.audit_task(mixed, cfg, 'mix', *audit_args)
    assert sum(task_mix[key] for key in e9_task.TASK_COUNT_FIELDS) == x.numel()
    for changed in (dict(task_count_0=0), dict(task_depth=2), dict(task_hit_0=100),
                    dict(task_null_hit_1=-1), dict(task_coefficient=.5), dict(task_weighted=0.)):
        with pytest.raises(AssertionError):
            report.audit_task(dict(mixed, **changed), cfg, 'mix', *audit_args)

    def forbidden(*args, **kwargs):
        pytest.fail('review must not capture or use task labels')

    for name in ('capture', 'task_labels', 'teach'):
        monkeypatch.setattr(e9_task, name, forbidden)
    keep = groups[0][y]
    reviewed = train.update(model, optimizer, adapters, x, y, keep, 2, cfg, gates, banks, groups=groups)
    task_review = report.audit_task(reviewed, cfg, 'review', *audit_args)
    assert task_review == e9_task.zero_fields(cfg['task_coefficient'])
    assert reviewed['objective'] == pytest.approx(reviewed['ce'] + train.BALANCE * reviewed['aux'])
    with pytest.raises(AssertionError):
        report.audit_task(dict(reviewed, task_null_hit_0=1), cfg, 'review', *audit_args)
    trace, tokens = [], 0
    with train.event_writer(tmp_path) as events:
        for step, row, fields, answers in ((1, mixed, task_mix, x.numel()), (2, reviewed, task_review, int(keep.sum()))):
            tokens += answers
            train.log_update(events, dict(row, step=step, answers_total=tokens, answers=answers), cfg['lr'])
            trace.append(dict(step=step, tokens=tokens, answers=answers, ce=row['ce'], aux=row['aux'],
                              objective=row['objective'], **fields))
    report.audit_events(dict(root=tmp_path, cfg=cfg, finish=dict(events=dict(last_step=2, last_token=tokens))), trace)


def test_task_profile_counts_real_gate_work_and_separates_review():
    cfg = dict(recipe('continuous', 'aligned'), mix=2, eval_steps=[0, 2, 3])
    model = train.build_model(base_model(), cfg)
    optimizer, adapters = optimizers(model, cfg)
    groups = train.credit_groups(VOCAB_GROUPS, WORDS.device, cfg)
    x, y = WORDS[:, :-1], WORDS[:, 1:]
    steps, trace, measurements = [0] * model.base.depth, [], {}
    for step, phase in enumerate(('mix', 'mix', 'review'), 1):
        keep = torch.ones_like(y, dtype=torch.bool) if phase == 'mix' else groups[0][y]
        actual, measured = profile.profile_call(lambda: train.update(model, optimizer, adapters, x, y, keep,
                                                                     step, cfg, steps, groups=groups))
        saved = {key: str(value) for key, value in actual.items()}
        saved.update(step=str(step), phase=phase, probe_layer='', inputs=str(x.numel()), answers=str(int(keep.sum())),
                     step_cuda_seconds='.25', step_wall_seconds='.5')
        profile.check_task_replay(profile.task_replay_record(actual, saved), saved)
        with pytest.raises(AssertionError):
            profile.check_task_replay(profile.task_replay_record(dict(actual, task_depth=9), saved), saved)
        trace.append(saved)
        measurements[step] = profile.operator_summary(measured)
    reps, sampled = profile.sample_steps(trace, cfg, model.base.depth)
    assert reps == {(-1, True): 1, (-1, False): 3} and sampled == {1, 2, 3}
    profile.check_sample_classes(trace, reps, measurements)
    rows = list(profile.budget_rows('e9', trace, reps, measurements))
    mix, repeat, review = (row['update_flops'] for row in rows)
    assert mix == repeat > review > 0 and rows[-1]['cumulative_flops'] == 2 * mix + review


def test_task_recipe_requires_both_options_and_query_residuals():
    cfg = recipe('split', 'aligned')
    for key in (*train.TASK_OPTIONS, 'residual_rank', 'path_only', 'gain_side'):
        with pytest.raises(AssertionError):
            train.validate_config({name: value for name, value in cfg.items() if name != key})
    for options in (dict(task_method='last'), dict(task_coefficient=True), dict(task_coefficient=float('inf')),
                    dict(task_coefficient=0.), dict(gain_side='key'), dict(review_credit='within_common'),
                    dict(transfer_method='last', transfer_coefficient=.4)):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))
