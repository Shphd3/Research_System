from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

import e1_report as report
import e1_train as train
from e1_model import E1, GAIN_SIDES
from per_layer import PerLayer


X = torch.tensor([[1, 2, 3, 4, 5, 6], [4, 1, 3, 2, 6, 5]])


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def base_model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        return PerLayer(vocab=13, dim=8, heads=2, span=8, experts=3, hidden=12,
                        depth=3, balance='aux', rotary=True)


@pytest.mark.parametrize('mode', ('continuous', 'split'))
@pytest.mark.parametrize('side', GAIN_SIDES)
def test_initial_native_nll_and_nonidentity_prefix_causality(mode, side):
    model = E1(base_model(), mode, gain_side=side).eval()
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        native = model.base(X)
        live = model(X)
        torch.testing.assert_close(live['logits'], native['logits'], atol=0., rtol=0.)
        keep = torch.ones_like(X, dtype=torch.bool)
        torch.testing.assert_close(train.masked_ce(live['logits'], X, keep),
                                   train.masked_ce(native['logits'], X, keep), atol=0., rtol=0.)
    with torch.no_grad():
        for adapter in model.adapters:
            if mode == 'split':
                adapter.gate.bias[1] = 3.
            else:
                adapter.A.fill_(.2)
        changed = X.clone()
        changed[:, 4:] = (changed[:, 4:] + 4) % 13
        full = model(X, trace_choices=True)
        suffix = model(changed, trace_choices=True)
        assert not torch.equal(full['logits'], model.base(X)['logits'])
        torch.testing.assert_close(full['logits'][:, :4], suffix['logits'][:, :4], atol=0., rtol=0.)
        if mode == 'split':
            torch.testing.assert_close(full['route_choices'][..., :4], suffix['route_choices'][..., :4])


@pytest.mark.parametrize('side', GAIN_SIDES)
def test_only_source_sides_reach_later_queries_in_the_same_layer(side):
    model = E1(base_model(), 'split', gain_side=side).eval()
    adapter = model.adapters[-1]
    original_select = adapter.select

    def change_source(normalized):
        delta, probs = original_select(normalized)
        delta[:, 1] = torch.arange(model.base.dim) / 4.
        return delta, probs

    with torch.no_grad():
        reference = model(X)['logits']
        with patch.object(adapter, 'select', side_effect=change_source):
            actual = model(X)['logits']
    torch.testing.assert_close(actual[:, :1], reference[:, :1], atol=0., rtol=0.)
    assert (not torch.equal(actual[:, 2:], reference[:, 2:])) == (side != 'query')


@pytest.mark.parametrize('side', GAIN_SIDES)
def test_path_only_gradients_clocks_and_skip_protection(side):
    model = E1(base_model(), 'split', gain_side=side)
    with torch.no_grad():
        for adapter in model.adapters:
            adapter.gate.bias[1] = 3.
    optimizer = torch.optim.AdamW(model.base.parameters(), lr=.001)
    adapters = train.adapter_optimizer(model, .003)
    gates, banks = [0] * 3, [0] * 3
    cfg = dict(path_only=True, path_grad='ste', cut=.95)
    labels, keep = X.roll(-1, 1), torch.ones_like(X, dtype=torch.bool)
    with patch.object(model, '_trials', side_effect=AssertionError('unexpected probe')):
        row = train.update(model, optimizer, adapters, X, labels, keep, 1, cfg, gates, banks)
        assert row['probe_raw'] is row['probe_layer'] is row['probe_offset'] is None
        assert row['probe_admitted_fraction'] is None
        assert all(row[key] == 0 for key in train.PROBE_COUNTS)
        assert row['objective'] == pytest.approx(row['ce'] + train.BALANCE * row['aux'])
        assert gates == banks == [1, 1, 1]
        for layer, adapter in enumerate(model.adapters):
            assert row[f'factual_l{layer}_eligible_private'] == X.numel()
            assert row[f'k_l{layer}_route1_top1'] == 1.
            assert adapter.gate.bias.grad.abs().max() > 0.
            assert adapter.private.grad[0].abs().max() > 0.
            assert not adapter.private.grad[1:].any()
        before = deepcopy(model.adapters.state_dict())
        row = train.update(model, optimizer, adapters, X, labels, keep, 2, dict(cfg, cut=.001), gates, banks)
    assert row['adapter_grad_norm'] is None and gates == banks == [1, 1, 1]
    train.verify_tree(model.adapters.state_dict(), before)
    for adapter in model.adapters:
        train.clock(adapters, adapter.parameters(), 1)
    train.clock(optimizer, model.base.parameters(), 2)


def test_routing_logs_use_log_gate_when_exp_merges_two_routes():
    model = E1(base_model(), 'split')
    bins = torch.arange(256, dtype=torch.int32) + torch.tensor(-.8).view(torch.int32)
    scores = bins.view(torch.float32)
    same = (scores[1:].exp() == scores[:-1].exp()).nonzero()[0, 0]
    higher, lower = scores[same:same + 2]
    assert higher > lower and higher.exp() == lower.exp()
    log_gate = torch.stack((lower, higher, lower.new_tensor(-3.), lower.new_tensor(-3.)))
    with patch.object(model.adapters[0], 'log_gate', return_value=log_gate.expand(*X.shape, -1)):
        out = model(X, path_grad='ste', trace_choices=True)
    assert out['route_probs'][0].argmax(-1).eq(0).all()
    assert out['route_choices'][0].eq(1).all()
    assert train.routing_columns(out)['k_l0_route1_top1'] == 1.


def test_legacy_count_reconciliation_has_narrow_scope():
    top = (.5, .3, .2, 0.)
    assert report.audit_private_count(top, 10, 6, .95, legacy=True) == (6, 1)
    assert report.audit_private_count(top, 10, 5, .95, legacy=False) == (5, 0)
    for count, cut, legacy in ((6, .95, False), (7, .95, True), (4, .95, True), (6, .5, True)):
        with pytest.raises(AssertionError):
            report.audit_private_count(top, 10, count, cut, legacy=legacy)


def test_routing_csv_keeps_shortfall_on_step_and_phase_rows(tmp_path):
    arm = dict(tag='fixture', cfg=dict(lm='fixture', mode='split'))
    common = dict(layer=0, inputs=16, private_top1_share=.5, private_prior_mass=.4,
                  probe_supervised=0, probe_admitted=0)
    routing = [dict(common, step=1, phase='mix', legacy_top1_private_shortfall=1),
               dict(common, step=2, phase='mix', legacy_top1_private_shortfall=1),
               dict(common, step=3, phase='review', legacy_top1_private_shortfall=0)]
    path = tmp_path / 'routing.csv'
    report.nr.write_csv(path, list(report.routing_table(arm, routing)))
    rows = report.nr.csv_rows(path)
    assert [(row['phase'], row['step'], row['legacy_top1_private_shortfall']) for row in rows] == [
        ('mix', '1', '1'), ('mix', '2', '1'), ('review', '3', '0'), ('mix', '', '2'), ('review', '', '0')]
    assert all(row['suppressed_fraction'] == '' for row in rows)


def test_gain_config_and_model_probe_restrictions():
    cfg = dict(lm='fixture', corpus='dclm_extra', train_start=train.sae.EXTRA_TRAIN[0],
               test_start=train.sae.EXTRA_DEV[0], test_rows=1, batch=16, mix=1, review=1, eval_steps=[0, 1, 2],
               mode='split', seed=1, lr=.001, adapter_lr=.001, spread=.25, offset=-.25, public=.55, cut=.95, stride=4)
    train.validate_config(cfg)
    for side in GAIN_SIDES:
        train.validate_config(dict(cfg, mode='continuous', gain_side=side))
        options = dict(cfg, gain_side=side, path_only=True, path_grad='ste')
        train.validate_config(options)
        assert train.build_model(base_model(), options).gain_side == side
    for invalid in (dict(gain_side='key'), dict(gain_side='both'), dict(path_only=True),
                    dict(path_only=False, path_grad='ste'), dict(path_only=True, path_grad='selected'),
                    dict(path_only=True, path_grad='ste', advantage_scale=1.),
                    dict(mode='continuous', path_only=True, path_grad='ste'),
                    dict(mode='standard', gain_side='query')):
        with pytest.raises(AssertionError):
            train.validate_config(dict(cfg, **invalid))
    model = E1(base_model(), 'split', gain_side='key')
    with pytest.raises(AssertionError, match='queries only'):
        model(X, probe_layer=0, positions=torch.tensor([2]))
