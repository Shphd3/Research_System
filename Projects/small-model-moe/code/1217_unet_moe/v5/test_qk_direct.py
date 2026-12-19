from copy import deepcopy
import math

import numpy as np
import pytest
import torch

import qk_direct as d
from test_qk_core import batch


def warm():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        return d.core.Head(7, 5, dtype=torch.float32)


def same(left, right):
    torch.testing.assert_close(left, right, atol=0, rtol=0)


@pytest.mark.parametrize('mode', d.MODES)
def test_exact_initial_read_and_prior(mode):
    head = warm()
    x, y = batch()
    d.core.step(head, d.core.AdamState(head), x, y, lr_q=.03, lr_c=0., lr_v=.004)
    tables = head.A.detach() + 3, head.B.detach() - 4
    model, state = d.start(head, mode, tables)
    assert all(not value.count_nonzero() for value in state.buffers())
    same((model.A, model.B), tables)
    same(model.eval()(x), head.eval()(x))
    assert d.prior.condition_hash(model.A, model.B) == d.prior.condition_hash(*tables)
    assert model.U.shape == (head.cond_width, 24 if mode == 'direct_k' else 32)
    assert model.A.data_ptr() != tables[0].data_ptr()
    if mode == 'tied':
        assert state.qk_steps.numel() == 4
        with pytest.raises(AssertionError):
            model(x, torch.zeros_like(y))


def test_direct_keys_match_explicit_hadamard_equation_and_mac():
    head = warm()
    model, _ = d.start(head, 'direct_k', (head.A, head.B))
    x, _ = batch()
    with torch.no_grad():
        model.U.copy_(torch.linspace(-.1, .1, model.U.numel()).reshape_as(model.U))
        f, keys, colors, a, b = d.core.cue_features(x, model.Q.dtype)
        gains = 1 + torch.einsum('bc,ck->bk', model.A[a] * model.B[b], model.U)
        query = f @ model.Q[0]
        row_keys = torch.einsum('brk,bk,kw->brw', keys, gains, model.K[0])
        expected = (torch.einsum('brw,bw->br', row_keys, query) / math.sqrt(model.width)).softmax(-1)
        logits, attention = model(x)
        torch.testing.assert_close(attention, expected)
        torch.testing.assert_close(logits, torch.einsum('br,brc->bc', expected, model.V[colors]))
        _, operations = d.compute.profile(lambda: model(x))
    assert operations['mac'] == len(x) * model.budget()['forward_mac_per_example']
    assert model.budget()['forward_mac_per_example'] == head.budget()['forward_mac_per_example'] - 8 * head.cond_width


def test_frozen_qk_and_condition_clock_with_real_updates():
    head = warm()
    model, adam = d.start(head, 'direct_k', (head.A, head.B))
    x, y = batch()
    overlay = d.Shadow(model, .1)
    base = deepcopy(model.state_dict())
    rates = dict(lr_q=0., lr_c=.03, lr_v=.004)
    d.core.step(model, adam, x, y, **rates)
    overlay.advance(0, adam.condition_steps.item())
    assert overlay.updates == 1 and adam.qk_steps.tolist() == [0]
    same((model.Q, model.K), (base['Q'], base['K']))
    same(overlay.tensors['U'], base['U'].lerp(model.U, .1))
    assert model.U.count_nonzero()
    old_adam = deepcopy(adam.state_dict())
    old_overlay = deepcopy(overlay.tensors)
    d.core.step(model, adam, x, y, **dict(rates, lr_c=0.))
    overlay.advance(1, adam.condition_steps.item())
    assert adam.value_steps.item() == 2 and overlay.updates == 1 and overlay.seconds[-1] == 0.
    same(overlay.tensors, old_overlay)
    for key in d.CONDITION:
        for suffix in ('_m', '_v'):
            same(adam.state_dict()[key + suffix], old_adam[key + suffix])
    budget = d.parameter_budget(model, [rates])
    assert budget['trainable_params'] == model.budget()['condition_parameters'] + model.V.numel()
    assert budget['logical_params'] == budget['stored_params']


@pytest.mark.parametrize('mode', ('shared', 'tied'))
def test_native_optimizer_parity_and_overlay_isolation(mode):
    head = warm()
    model, adam = d.start(head, mode, (head.A, head.B))
    expected, expected_adam = d.core.fork(head, mode)
    x, y = batch()
    group = torch.arange(len(x)) % 4
    train = tuple(field[None].expand(3, *field.shape) for field in (x, y, group, group.roll(1)))
    shadow = d.Shadow(model, .03)
    scratch = deepcopy(model).eval()
    for step, rate in enumerate((.03, 0., .03), 1):
        rates = dict(lr_q=.08, lr_c=rate, lr_v=.004)
        before = adam.condition_steps.item()
        actual, _ = d.qr.update_batch(model, adam, *(field[step - 1] for field in train), rates, step_fn=d.core.step)
        result = d.core.step(expected, expected_adam, x, y, group if mode == 'tied' else None, **rates)
        shadow.advance(before, adam.condition_steps.item())
        d.deploy(scratch, model, shadow.tensors)
        scratch(x)
        same(actual, result)
        same(model.state_dict(), expected.state_dict())
        same(adam.state_dict(), expected_adam.state_dict())
        for key in ('Q', 'K', 'V'):
            same(getattr(scratch, key), getattr(model, key))
    assert shadow.updates == 2
    assert adam.qk_steps.tolist() == ([3] * 4 if mode == 'tied' else [3])


def test_inclusive_cost_ledger_and_recipe():
    head = warm()
    shadow = d.Shadow(head, .1)
    shadow.init_seconds, shadow.seconds, shadow.updates = 1., [2., 0., 4.], 2
    row = d.costs(2, [10., 20., 30.], shadow, 100., 500, 3, (7, 80, 120, 5.))
    assert row['seconds_at_k'] == 138. and row['seconds_full'] == 172.
    assert row['forward_mac_at_k'] == 580 + 2 * d.data.BATCH * 3
    assert row['total_supervision_events_at_k'] == (d.data.WARM + 2) * d.data.BATCH + 7
    assert row['shadow_bytes'] == 4 * row['ema_entries']
    assert d.costs(2, [10., 20., 30.], None, 100., 500, 3, (7, 80, 120, 5.))['seconds_at_k'] == 135.
    arm = dict(label='key', mode='direct_k', q=0., a=.03, v=.004)
    assert d.validate_recipe([arm]) == [arm]
    with pytest.raises(AssertionError):
        d.validate_recipe([arm, arm])
    with pytest.raises(AssertionError):
        d.validate_recipe([dict(arm, q=[0., 0., 0., 0.])])


def test_confirmation_and_stable_mid_use_the_original_bounds():
    points = {}
    for step in d.qr.OLD_STEPS:
        for panel in d.ar.evaluation_panels(step):
            for e in range(4):
                points[step, panel, e] = dict(n=d.data.EVAL_ROWS, accuracy=1., risk=0., nll=d.report.ENTROPY,
                                               attn_acc=1., attn_mass=1.)
    hits = {(step, 'old_seen'): np.ones((4, d.data.EVAL_ROWS), dtype=bool) for step in (d.qr.JOINT, d.data.STEPS)}
    for k in (180, 192):
        changed = deepcopy(points)
        changed[d.data.WARM + k, 'old_seen', 1]['accuracy'] = 0.
        row = d.quality(changed, hits)
        assert row['strict'] and row['restricted_k'] == 36
        assert row['stable_mid'] == (k == 180)
    changed = deepcopy(points)
    changed[d.qr.JOINT, 'old_seen', 1]['risk'] = d.report.TAIL_R + .01
    row = d.quality(changed, hits)
    assert row['hit'] and not row['strict'] and not row['stable_mid']
    for k in d.report.MIX_GRID:
        changed[d.data.WARM + k, 'old_seen', 1]['accuracy'] = 0.
    row = d.quality(changed, hits)
    assert row['confirm_k'] is None and row['restricted_k'] == d.data.MIX
