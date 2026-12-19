from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import e1_train as train
from e1_model import E1
from per_layer import PerLayer


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_probe_cycles_cover_layers_and_offsets_in_order():
    expected = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2), (0, 0)]
    for step, pair in enumerate(expected, 1):
        layer, offset, positions = train.probe_selection(step, 3, 8, 3, 'cpu')
        assert (layer, offset) == pair
        assert positions.tolist() == list(range(offset, 8, 3))


def test_review_exposure_and_ce_use_only_valid_targets(monkeypatch):
    monkeypatch.setattr(train.data, 'SPAN', 2)
    rows = np.array([[0, 2, 1], [2, 1, 2]], dtype=np.uint16)
    groups = np.array([0, 1, 2])
    cfg = dict(batch=1, mix=1, review=1)
    mix, review = train.data.updates(rows, groups, cfg)
    assert mix[-1] == dict(inputs=2, answers=2, tails=1, tail_targets_present=1, tail_inputs=1)
    assert review[-1] == dict(inputs=2, answers=1, tails=0, tail_targets_present=1, tail_inputs=1)
    _, x, y, keep, _ = review
    np.testing.assert_array_equal(x, [[2, 1]])
    np.testing.assert_array_equal(keep, [[True, False]])
    logits = torch.tensor([[[0., 2., -1.], [0., 4., -8.]]], requires_grad=True)
    ce = train.masked_ce(logits, torch.tensor(y.astype(np.int64)), torch.tensor(keep))
    torch.testing.assert_close(ce, F.cross_entropy(logits[:, 0], torch.tensor([1])))
    ce.backward()
    assert not logits.grad[:, 1].any()


def fixture(mode):
    torch.manual_seed(31)
    base = PerLayer(vocab=11, dim=8, heads=2, span=8, experts=3, hidden=12,
                    depth=3, balance='aux', rotary=True)
    model = E1(base, mode)
    optimizer = torch.optim.AdamW(base.parameters(), lr=.001)
    return model, optimizer, train.adapter_optimizer(model, .003)


@pytest.mark.parametrize('scales', ({}, {'qk_scale': 2.}, {'v_scale': .5}, {'qk_scale': 2., 'v_scale': .5}))
def test_projection_groups_keep_native_moments_and_roundtrip(scales, tmp_path):
    def native_optimizer(base):
        groups = [dict(params=[p for p in base.parameters() if (p.ndim >= 2) == decay],
                       lr=torch.tensor(.001), weight_decay=.1 if decay else 0.) for decay in (False, True)]
        return torch.optim.AdamW(groups, betas=(.9, .95), foreach=False)

    def tick(base, optimizer):
        for i, param in enumerate(base.parameters(), 1):
            param.grad = torch.full_like(param, i / 100.)
        optimizer.step()

    model, _, _ = fixture('standard')
    base = model.base
    optimizer = native_optimizer(base)
    tick(base, optimizer)
    old_groups = tuple(optimizer.param_groups)
    before = {id(p): (group, {key: value.clone() for key, value in optimizer.state[p].items()})
              for group in old_groups for p in group['params']}
    cfg = dict(lr=.001, **scales)
    actual = train.set_projection_rates(base, optimizer, cfg)
    if not scales:
        assert not actual
        assert len(optimizer.param_groups) == len(old_groups)
        assert all(new is old for new, old in zip(optimizer.param_groups, old_groups, strict=True))
    else:
        assert actual == {name: torch.tensor(rate).item() for name, rate in train.projection_targets(cfg).items()}
    names = {id(p): name for name, p in base.named_parameters()}
    assert sorted(id(p) for group in optimizer.param_groups for p in group['params']) == sorted(names)
    for group in optimizer.param_groups:
        for param in group['params']:
            old, moment = before[id(param)]
            name = names[id(param)]
            if name.endswith(('.attn.q_proj.weight', '.attn.k_proj.weight')):
                factor = scales.get('qk_scale', 1.)
            elif name.endswith('.attn.v_proj.weight'):
                factor = scales.get('v_scale', 1.)
            else:
                factor = 1.
            torch.testing.assert_close(group['lr'], old['lr'].new_tensor(cfg['lr'] * factor), atol=0., rtol=0.)
            assert group['lr'].device == old['lr'].device
            assert {k: v for k, v in group.items() if k not in ('lr', 'params')} == {
                k: v for k, v in old.items() if k not in ('lr', 'params')}
            train.verify_tree(optimizer.state[param], moment)
    restored_model, _, _ = fixture('standard')
    restored = native_optimizer(restored_model.base)
    restored_model.base.load_state_dict(base.state_dict())
    train.set_projection_rates(restored_model.base, restored, cfg)
    path = tmp_path / 'optimizer.pt'
    torch.save(optimizer.state_dict(), path)
    restored.load_state_dict(torch.load(path, weights_only=True))
    train.verify_tree(restored.state_dict(), optimizer.state_dict())
    train.clock(restored, restored_model.base.parameters(), 1)
    tick(base, optimizer)
    tick(restored_model.base, restored)
    train.clock(restored, restored_model.base.parameters(), 2)
    train.verify_tree(restored_model.base.state_dict(), base.state_dict())
    train.verify_tree(restored.state_dict(), optimizer.state_dict())


def test_split_optimizer_isolates_layers_and_skips_existing_moments():
    model, base, adapters = fixture('split')
    steps = [0, 0, 0]
    cfg = dict(stride=2, cut=.95)
    x = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    y = x.roll(-1, 1)
    keep = torch.ones_like(x, dtype=torch.bool)
    first = train.update(model, base, adapters, x, y, keep, 1, cfg, steps)
    assert first['probe_admitted'] == first['probe_supervised'] == first['probe_sites'] == 4
    assert first['trial_positions'] == 16 and first['upper_trial_positions'] == 32
    assert steps == [1, 0, 0]
    params = list(model.adapter_parameters(0))
    moments = [{key: value.clone() for key, value in adapters.state[p].items()} for p in params]
    start = [p.detach().clone() for p in params]
    another = train.update(model, base, adapters, x, y, keep, 2, cfg, steps)
    assert another['probe_layer'] == 1 and steps == [1, 1, 0]
    # Step 4 revisits layer 0 at offset 1. All main targets remain valid.
    skipped = train.update(model, base, adapters, x, y, keep, 4, dict(cfg, cut=.01), steps)
    assert skipped['probe_supervised'] == 4 and skipped['probe_admitted'] == 0
    assert skipped['probe_raw'] == 0. and skipped['adapter_grad_norm'] is None
    skipped_empty = train.update(model, base, adapters, x, y, keep & torch.tensor([[True, False, True, False]]),
                                 4, cfg, steps)
    assert skipped_empty['probe_supervised'] == skipped_empty['probe_admitted'] == 0
    assert skipped_empty['probe_admitted_fraction'] is None and steps == [1, 1, 0]
    for param, initial, moment in zip(params, start, moments, strict=True):
        assert param.grad is None
        torch.testing.assert_close(param, initial, atol=0., rtol=0.)
        train.verify_tree(adapters.state[param], moment)
    for group, expected in zip(adapters.param_groups, steps, strict=True):
        train.clock(adapters, group['params'], expected)
    train.clock(base, model.base.parameters(), 4)


@pytest.mark.parametrize('mode', ('standard', 'continuous'))
def test_main_optimizer_and_eval_mode(mode):
    model, base, adapters = fixture(mode)
    steps = [0, 0, 0] if adapters is not None else []
    held = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    x, y = held[:, :-1], held[:, 1:]
    masks = {key: np.ones(x.shape, dtype=bool) for key in train.data.BUCKETS}
    rows, sums, logits = train.evaluate(model, held, 2, masks, initial=True)
    assert logits.shape == (2, 3, 11) and sums.shape == (2, 7)
    assert rows[0]['n'] == 6 and model.training and model.base.training
    update = train.update(model, base, adapters, x, y, torch.ones_like(x, dtype=torch.bool), 1, {}, steps)
    assert update['probe_layer'] is None and update['trial_positions'] == 0
    assert steps == ([1, 1, 1] if mode == 'continuous' else [])
    train.clock(base, model.base.parameters(), 1)
    assert train.parameter_budget(model)['trainable'] == sum(p.numel() for p in model.parameters())
    model.eval()
    train.evaluate(model, held, 2, masks)
    assert not model.training and not model.base.training


def test_event_receives_valid_labels_and_each_loss_component():
    logged = []
    events = SimpleNamespace(log=lambda *args, **kw: logged.append((args, kw)))
    row = dict(step=3, answers=100, answers_total=500, inputs_total=700, ce=2., aux=.8, probe_raw=.4)
    train.log_update(events, row, .001)
    args, fields = logged[0]
    assert args == (3, 500, 100, 2., .001)
    assert fields['balance'] == .8 and fields['guide'] == {'probe': (.4, 1.)}
    train.log_update(events, dict(row, probe_raw=None), .001)
    assert logged[-1][1]['guide'] is None
    train.log_update(events, dict(row, probe_advantage_raw=.25), .001)
    assert logged[-1][1]['guide'] == {'probe': (.4, 1.), 'advantage': (.25, 1.)}
    assert train.PROJECTION_SCOPE.keys().isdisjoint(logged[-1][1]['extra'])
    train.log_update(events, dict(row, qk_lr=.002, v_lr=.0005), .001)
    assert {key: logged[-1][1]['extra'][key] for key in train.PROJECTION_SCOPE} == dict(qk_lr=.002, v_lr=.0005)


def test_advantage_update_logs_components_and_skips_zero_admission():
    model, base, adapters = fixture('split')
    cfg = dict(stride=2, cut=.95, advantage_scale=.5, public=.55)
    x = torch.tensor([[1, 2, 3, 4]])
    y = x.roll(-1, 1)
    keep = torch.ones_like(x, dtype=torch.bool)
    steps = [0, 0, 0]
    row = train.update(model, base, adapters, x, y, keep, 1, cfg, steps)
    assert row['probe_advantage_raw'] > 0 and steps == [1, 0, 0]
    assert row['objective'] == pytest.approx(row['ce'] + .01 * row['aux'] + row['probe_raw'] + row['probe_advantage_raw'])
    assert row['probe_prediction_mse'] > 0
    row = train.update(model, base, adapters, x, y, keep, 4, dict(cfg, cut=.01), steps)
    assert row['probe_admitted'] == 0 and steps == [1, 0, 0]
    assert row['probe_advantage_raw'] == row['probe_raw'] == 0.
    assert row['probe_prediction_mse'] is not None
    train.clock(adapters, model.adapter_parameters(0), 1)


@pytest.mark.parametrize('path_grad', ('selected', 'ste'))
def test_factual_optimizer_ticks_with_no_admitted_probe_and_protects_moments(path_grad):
    model, base, adapters = fixture('split')
    with torch.no_grad():
        model.adapters[1].gate.bias[1] = 2.
    gates, banks = [0] * 3, [0] * 3
    cfg = dict(stride=2, cut=.95, path_grad=path_grad)
    x = torch.tensor([[1, 2, 3, 4]])
    y = x.roll(-1, 1)
    keep = torch.tensor([[False, True, False, True]])
    row = train.update(model, base, adapters, x, y, keep, 1, cfg, gates, banks)
    assert row['probe_admitted'] == 0 and row['factual_l1_eligible_private'] == 4
    assert banks == [0, 1, 0] and gates == [int(path_grad == 'ste')] * 3
    param = model.adapters[1].private
    before = param.detach().clone()
    moment = {key: value.clone() for key, value in adapters.state[param].items()}
    row = train.update(model, base, adapters, x, y, keep, 2, dict(cfg, cut=.001), gates, banks)
    assert row['probe_admitted'] == 0 and row['adapter_grad_norm'] is None
    assert row['factual_l1_eligible'] == 0 and row['bank_l1_steps'] == 1
    assert param.grad is None
    torch.testing.assert_close(param, before, atol=0., rtol=0.)
    train.verify_tree(adapters.state[param], moment)
    for layer, adapter in enumerate(model.adapters):
        train.clock(adapters, adapter.gate.parameters(), gates[layer])
        train.clock(adapters, (adapter.private,), banks[layer])
    train.clock(base, model.base.parameters(), 2)


def test_advantage_scale_is_optional_and_split_only():
    cfg = dict(lm='fixture', corpus='dclm_extra', train_start=train.sae.EXTRA_TRAIN[0],
               test_start=train.sae.EXTRA_DEV[0], test_rows=1, batch=16, mix=1, review=1, eval_steps=[0, 1, 2],
               mode='split', seed=1, lr=.001, adapter_lr=.001, spread=.25, offset=-.25, public=.55, cut=.95, stride=4)
    train.validate_config(cfg)
    train.validate_config(dict(cfg, advantage_scale=.5))
    for mode in ('selected', 'ste'):
        train.validate_config(dict(cfg, path_grad=mode))
    for mode in ('standard', 'continuous', 'split'):
        train.validate_config(dict(cfg, mode=mode, qk_scale=2., v_scale=.5))
    for key in train.PROJECTION_SCALES:
        for value in (0., -1., float('inf'), float('nan'), None, True, '2'):
            with pytest.raises(AssertionError):
                train.validate_config(dict(cfg, **{key: value}))
    for invalid in (dict(cfg, path_grad='soft'), dict(cfg, path_grad=None),
                    dict(cfg, mode='continuous', path_grad='ste')):
        with pytest.raises(AssertionError):
            train.validate_config(invalid)
    for invalid in (dict(cfg, advantage_scale=0.), dict(cfg, advantage_scale=float('inf')),
                    dict(cfg, advantage_scale=.5, mode='continuous'), dict(cfg, advantage_scale=None)):
        with pytest.raises(AssertionError):
            train.validate_config(invalid)
