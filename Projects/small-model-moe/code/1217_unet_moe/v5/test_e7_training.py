from copy import deepcopy

import pytest
import torch

import e1_report as report
import e1_train as train
from per_layer import PerLayer
from test_e5_objective import config


X = torch.tensor([[1, 2, 3, 4], [4, 1, 0, 3]])


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def recipe(method):
    return dict(config(), mode='split', gain_side='key', residual_rank=4, path_only=True,
                path_grad='ste', spread=.025, offset=0., public=.25,
                transfer_method=method, transfer_coefficient=.4)


@pytest.mark.parametrize('method', ('last', 'current', 'shuffle'))
def test_transfer_update_and_events_cover_two_rotations(method, tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        base = PerLayer(vocab=13, dim=8, heads=2, span=8, experts=3, hidden=12,
                        depth=2, balance='aux', rotary=True)
    cfg = dict(recipe(method), mix=3, review=1, eval_steps=[0, 3, 4])
    train.validate_config(cfg)
    model = train.build_model(base, cfg)
    optimizer = torch.optim.AdamW(base.parameters(), lr=cfg['lr'])
    adapters = train.adapter_optimizer(model, cfg['adapter_lr'])
    gates, banks = [0, 0], [0, 0]
    labels, keep = X.roll(-1, 1), torch.ones_like(X, dtype=torch.bool)
    trace = []
    with train.event_writer(tmp_path) as events:
        for step, expected_layer in enumerate((0, 1, 0, 1), 1):
            prior = list(banks)
            if step == 2:
                with torch.no_grad():
                    for adapter in model.adapters:
                        adapter.gate.bias[1] = 2.
            if step == 3:
                reference = deepcopy(model)
                base_ref = torch.optim.AdamW(reference.base.parameters(), lr=cfg['lr'])
                base_ref.load_state_dict(deepcopy(optimizer.state_dict()))
                adapters_ref = train.adapter_optimizer(reference, cfg['adapter_lr'])
                adapters_ref.load_state_dict(deepcopy(adapters.state_dict()))
                plain = {key: value for key, value in cfg.items() if key not in train.TRANSFER_OPTIONS}
                control = train.update(reference, base_ref, adapters_ref, X, labels, keep, step, plain,
                                       list(gates), list(banks))
            row = train.update(model, optimizer, adapters, X, labels, keep, step, cfg, gates, banks)
            assert row['transfer_layer'] == expected_layer
            assert row['transfer_clock'] == prior[expected_layer]
            assert row['transfer_supervised'] == (X.numel() if step >= 3 else 0)
            assert row['transfer_raw'] > 0. if step >= 3 else row['transfer_raw'] == 0.
            assert row['objective'] == pytest.approx(row['ce'] + train.BALANCE * row['aux'] + row['transfer_weighted'])
            audited = report.audit_transfer(row, cfg, step, prior, X.numel())
            if step == 3:
                assert row['ce'] == control['ce'] and row['aux'] == control['aux']
                for actual, expected in zip(model.base.parameters(), reference.base.parameters(), strict=True):
                    torch.testing.assert_close(actual.grad, expected.grad, atol=0., rtol=0.)
                    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
                assert not torch.equal(model.adapters[0].gate.bias.grad, reference.adapters[0].gate.bias.grad)
            tokens = step * X.numel()
            train.log_update(events, dict(row, step=step, answers_total=tokens, answers=X.numel()), cfg['lr'])
            trace.append(dict(step=step, tokens=tokens, answers=X.numel(), ce=row['ce'], aux=row['aux'],
                              objective=row['objective'], **audited))
    assert banks == [3, 3]
    report.audit_events(dict(root=tmp_path, cfg=cfg, finish=dict(events=dict(last_step=4, last_token=4 * X.numel()))),
                        trace)


def test_transfer_options_must_match_the_key_path():
    cfg = recipe('last')
    train.validate_config(cfg)
    for key in (*train.TRANSFER_OPTIONS, 'residual_rank', 'path_only'):
        with pytest.raises(AssertionError):
            train.validate_config({name: value for name, value in cfg.items() if name != key})
    for options in (dict(review_credit='within_common'), dict(transfer_method='probe'),
                    dict(transfer_coefficient=float('inf')), dict(transfer_coefficient=0.),
                    dict(transfer_coefficient=True), dict(mode='continuous')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **options))


def test_transfer_audit_checks_prewrite_clock_and_zero_coverage():
    cfg = recipe('last')
    row = dict(transfer_raw=1., transfer_coefficient=.4, transfer_weighted=.4, transfer_layer=1,
               transfer_eligible=6, transfer_supervised=6, transfer_clock=2, transfer_acc=.5,
               transfer_null_acc=.3, transfer_gain=-.1, transfer_cur_gain=.2, transfer_oracle=.9,
               transfer_agree=.5, transfer_supervised_fraction=.75, factual_l1_eligible=6)
    report.audit_transfer(row, cfg, 4, [1, 2], 8)
    for options in (dict(transfer_layer=0), dict(transfer_clock=3), dict(transfer_eligible=7),
                    dict(transfer_supervised=0), dict(transfer_supervised_fraction=1.),
                    dict(transfer_weighted=.3), dict(transfer_acc=1.1), dict(transfer_gain=float('nan'))):
        with pytest.raises(AssertionError):
            report.audit_transfer(dict(row, **options), cfg, 4, [1, 2], 8)
    zero = dict(row, **dict.fromkeys(train.TRANSFER_DIAGNOSTICS, 0.))
    zero.update(transfer_raw=0., transfer_weighted=0., transfer_supervised=0, transfer_supervised_fraction=0.)
    report.audit_transfer(dict(zero, transfer_clock=0), cfg, 4, [1, 0], 8)
    protected = dict(zero, factual_l1_eligible=0, transfer_eligible=0)
    report.audit_transfer(protected, cfg, 4, [1, 2], 8)
    with pytest.raises(AssertionError):
        report.audit_transfer(dict(protected, transfer_gain=.1), cfg, 4, [1, 2], 8)
