from copy import deepcopy

import numpy as np
import pytest
import torch

import qk_core as core
import qk_data as data
import qk_gain as gain
import qk_review as review
import qk_run as qr


SPEC = dict(scale=-.3, jitter=.2, p0=.75, split=True, read='hard', credit='soft')
RATES = dict(lr_q=(0., .01, .01, .01), lr_c=.01, lr_v=.01)


def joint():
    cfg = dict(seed=11, arm=dict(spec=SPEC))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg['seed'])
        model = gain.Gain(core.Head(dtype=torch.float32), SPEC, seed=cfg['seed'] + 700000, mode='gain')
    state = gain.AdamState(model)
    x = torch.zeros(data.BATCH, 45, dtype=torch.long)
    x[:, 2:32:8] = torch.tensor([15, 15, 16, 16])
    x[:, 4:32:8] = torch.tensor([39, 40, 39, 40])
    x[:, 7:32:8] = torch.tensor([55, 56, 57, 58])
    x[:, 37] = 39 + torch.arange(len(x)) % 2
    x[:, 40] = 23 + torch.arange(len(x)) % 8
    x[:, 42] = 71 + torch.arange(len(x)) % 12
    x[:, 43] = 83 + torch.arange(len(x)) % 12
    y = torch.arange(len(x)) % 4
    gain.step(model, state, x, y, **RATES)
    saved = dict(model=deepcopy(model.state_dict()), optimizer=deepcopy(state.state_dict()),
                 weights_sha256=qr.weights_hash(model), canonical_sha256=qr.weights_hash(model, canonical=True))
    return cfg, saved, x, y


@pytest.mark.parametrize('branch', ['q_only', 'gate_only', 'both'])
def test_full_admission_replays_weights_and_adam_exactly(branch):
    cfg, saved, x, y = joint()
    copied = deepcopy(saved)
    original, original_state = review.restore(saved, cfg)
    modified, modified_state = review.restore(saved, cfg)
    review.exact(original.state_dict(), modified.state_dict())
    review.exact(original_state.state_dict(), modified_state.state_dict())
    review.set_branch(modified, branch, 1.)
    assert original.spec == SPEC and cfg['arm']['spec'] == SPEC
    a = review.review_update(original, original_state, x, y, RATES, 'original', 1.)
    b = review.review_update(modified, modified_state, x, y, RATES, branch, 1.)
    for key in a.keys() - {'step_seconds'}:
        np.testing.assert_array_equal(a[key], b[key])
    assert a['prefix_admitted'] == a['examples'] == data.BATCH
    review.exact(original.state_dict(), modified.state_dict())
    review.exact(original_state.state_dict(), modified_state.state_dict())
    review.exact(saved, copied)


@pytest.mark.parametrize(('branch', 'freeze_q', 'freeze_gate'), [
    ('q_only', True, False), ('gate_only', False, True), ('both', True, True),
    ('freeze_q', True, False), ('v_only', True, True),
])
def test_intervention_holds_frozen_blocks_and_their_nonzero_moments(branch, freeze_q, freeze_gate):
    cfg, saved, x, y = joint()
    model, state = review.restore(saved, cfg)
    cut = 1e-6
    assert review.prefix_admission(model, x, cut) == 0
    assert saved['optimizer']['Q_m'][1:].norm() > 0 and saved['optimizer']['gate_bias_m'].norm() > 0
    review.set_branch(model, branch, cut)
    row = review.review_update(model, state, x, y.roll(1), RATES, branch, cut)
    assert row['examples'] == data.BATCH and row['admission_fraction'] == 0
    assert row['q_admitted'] == (0 if freeze_q else data.BATCH)
    assert row['gate_admitted'] == (0 if freeze_gate else data.BATCH)
    np.testing.assert_array_equal(row['clock_increment'], [0, *([int(not freeze_q)] * 3), int(not freeze_gate), 1])
    for names, frozen in ((('Q', 'K'), freeze_q), (gain.latent.CONDITION, freeze_gate)):
        if frozen:
            for name in names:
                for suffix in ('_m', '_v'):
                    key = name + suffix
                    review.exact(state.state_dict()[key], saved['optimizer'][key])
    for names, frozen in ((('Q', 'K'), freeze_q), (review.recombine.COMPONENTS[0], freeze_gate)):
        if frozen:
            for name in names:
                review.exact(model.state_dict()[name], saved['model'][name])
    assert not torch.equal(model.V, saved['model']['V'])
    review.exact(model.Q[0], saved['model']['Q'][0])
    review.exact(model.K[0], saved['model']['K'][0])


def test_update_totals_use_all_review_examples_and_actual_moves():
    cfg, saved, x, y = joint()
    model, state = review.restore(saved, cfg)
    review.set_branch(model, 'both', 1e-6)
    row = review.review_update(model, state, x, y, RATES, 'both', 1e-6)
    arrays = {name: np.stack([value] * data.REVIEW) for name, value in row.items()}
    totals = review.update_totals(arrays)
    assert totals['review_examples'] == data.REVIEW * data.BATCH
    assert totals['prefix_admitted'] == totals['q_admitted'] == totals['gate_admitted'] == 0
    assert totals['qk_moving_updates'] == totals['gate_moving_updates'] == 0
    assert totals['value_clock_increment'] == totals['v_moving_updates'] == data.REVIEW


def test_paired_world_effects_keep_direction_and_noop():
    rows = []
    for world in (2, 1):
        for branch in review.ARMS:
            metrics = dict.fromkeys(review.PAIRED, 0.)
            metrics['tail_post_risk'] = world - .25 * (branch == 'both')
            metrics['strict_after'] = branch == 'both'
            rows.append(dict(source='q11b', label='route', data='v5a2', world=world, branch=branch, **metrics))
    paired = {(row['branch'], row['metric']): row for row in review.paired_rows(rows, [2, 1])}
    for branch, point, wins in (('both', -.25, 2), ('q_only', 0., 0)):
        row = paired[branch, 'tail_post_risk']
        assert row['estimate'] == row['lo'] == row['hi'] == point and row['wins'] == wins
    assert paired['both', 'strict_after']['estimate'] == 1.


def test_exact_rejects_a_changed_nested_hash():
    _, saved, _, _ = joint()
    changed = deepcopy(saved)
    changed['canonical_sha256'] = 'changed'
    with pytest.raises(AssertionError, match='canonical_sha256'):
        review.exact(saved, changed)


def test_reset_m_clears_private_first_moments_without_aliasing():
    cfg, saved, _, _ = joint()
    for name in ('Q_m', 'K_m'):
        saved['optimizer'][name][0].fill_(.125)
        assert saved['optimizer'][name][1:].norm() > 0
    original = deepcopy(saved)
    model, state = review.restore(saved, cfg)
    _, sibling = review.restore(saved, cfg)
    review.reset_qk_momentum(state)
    expected = deepcopy(original['optimizer'])
    for name in ('Q_m', 'K_m'):
        expected[name][1:].zero_()
    review.exact(state.state_dict(), expected)
    review.exact(model.state_dict(), original['model'])
    review.exact(sibling.state_dict(), original['optimizer'])
    review.exact(saved, original)


def test_momentum_only_drifts_with_zero_fresh_gradient_and_preserves_other_updates():
    cfg, saved, x, y = joint()
    original = deepcopy(saved)
    model, state = review.restore(saved, cfg)
    frozen, frozen_state = review.restore(saved, cfg)
    rates = dict(RATES, lr_q=(0., .01, 0., .01))
    baseline = review.review_update(frozen, frozen_state, x, y, rates, 'freeze_q', .95)
    actual = review.review_update(model, state, x, y, rates, 'momentum_only', .95)
    np.testing.assert_array_equal(actual['clock_increment'], [0, 1, 0, 1, 1, 1])
    np.testing.assert_array_equal(actual['lr_q'], rates['lr_q'])
    np.testing.assert_array_equal(actual['grad_norm'][:2], 0.)
    assert actual['q_admitted'] == 0 and actual['gate_admitted'] == data.BATCH
    assert actual['loss'] == baseline['loss']
    np.testing.assert_array_equal(actual['delta_norm'][2:], baseline['delta_norm'][2:])
    for key in (*review.recombine.COMPONENTS[0], 'V'):
        review.exact(model.state_dict()[key], frozen.state_dict()[key])
    for key in (*gain.latent.CONDITION, 'V'):
        for suffix in ('_m', '_v'):
            review.exact(getattr(state, key + suffix), getattr(frozen_state, key + suffix))
    for clock in ('condition_steps', 'value_steps'):
        review.exact(getattr(state, clock), getattr(frozen_state, clock))
    active, idle = [1, 3], [0, 2]
    beta1, beta2 = core.BETAS
    for i, name in enumerate(('Q', 'K')):
        weight = model.state_dict()[name]
        before = saved['model'][name]
        first = saved['optimizer'][name + '_m']
        second = saved['optimizer'][name + '_v']
        m, v = getattr(state, name + '_m'), getattr(state, name + '_v')
        assert first[active].norm() > 0 and (actual['delta_norm'][i, active] > 0).any()
        torch.testing.assert_close(m[active], beta1 * first[active])
        torch.testing.assert_close(v[active], beta2 * second[active])
        step = (saved['optimizer']['qk_steps'][active] + 1).double()[:, None]
        offset = -.01 * (beta1 * first[active].double() / (1 - beta1 ** step))
        offset /= (beta2 * second[active].double() / (1 - beta2 ** step)).sqrt() + core.EPS
        torch.testing.assert_close(weight[active], before[active] + offset.float(), atol=1e-7, rtol=1e-6)
        review.exact(weight[idle], before[idle])
        review.exact(m[idle], first[idle])
        review.exact(v[idle], second[idle])
        np.testing.assert_array_equal(actual['delta_norm'][i], (weight - before).norm(dim=1).numpy())
    review.exact(saved, original)


def test_archived_point_argument_order_and_snapshot_match():
    n = data.EVAL_ROWS
    clean = np.zeros(n, dtype=np.uint8)
    pos = np.full(n, 2, dtype=np.uint8)
    raw = dict(pred=clean.copy(), attn_pred=pos.copy(), attn_hit=np.ones(n, dtype=np.uint8),
               nll=np.full(n, .7), attn_mass=np.full(n, .25))
    args = [raw[key] for key in review.RAW_FIELDS]
    point = review.report.recount_point(*args, clean, pos)
    assert point['n'] == n and point['accuracy'] == point['attn_acc'] == 1.
    assert point['attn_mass'] == .25 and point['nll'] == pytest.approx(.7)
    panel = 'tail_held'
    scored = {key: np.stack([value] * 4) for key, value in raw.items()}
    archived = {f'{panel}_{key}': values[None] for key, values in scored.items()}
    archived[f'{panel}_steps'] = np.array([qr.JOINT])
    recorded = {(qr.JOINT, panel, e): point for e in range(4)}
    review.recombine.check_replay(panel, qr.JOINT, [point] * 4, scored, archived, recorded)
    changed = dict(scored, attn_mass=scored['attn_mass'] + .125)
    with pytest.raises(AssertionError):
        review.recombine.check_replay(panel, qr.JOINT, [point] * 4, changed, archived, recorded)
