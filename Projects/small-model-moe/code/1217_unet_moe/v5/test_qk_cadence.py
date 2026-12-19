from copy import deepcopy

import numpy as np
import torch

import qk_cadence as cadence
import qk_core as core
import qk_data as data
import qk_gain as gain
import qk_review as review
import qk_run as qr


def examples():
    x = np.zeros((data.BATCH, 45), dtype=np.uint8)
    x[:, 2:32:8] = [15, 15, 16, 16]
    x[:, 4:32:8] = [39, 40, 39, 40]
    x[:, 7:32:8] = [55, 56, 57, 58]
    x[:, [37, 40, 42, 43]] = [39, 23, 71, 84]
    return x


def test_curricula_preserve_records_exposure_and_noise():
    shape = (data.REVIEW, data.BATCH)
    x = np.broadcast_to(examples(), (*shape, 45)).copy()
    classes = np.arange(12) // 3
    pair_e = classes[:, None] ^ classes[None, :]
    held = (np.arange(12)[:, None] + np.arange(12)) % 3 == 0
    aliases = np.full(16, 15)
    e = np.zeros(shape, dtype=np.uint8)
    _, clean = data.select_rows(x, aliases, e)
    idx = np.arange(x.shape[0] * x.shape[1]).reshape(shape) + 10000
    noise = idx % 3 == 0
    y = np.where(noise, idx % 16, clean).astype(np.uint8)
    public = dict(x=x, y=y, clean=clean, e=e, noise=noise, idx=idx)
    before = deepcopy(public)
    result = cadence.curricula(public, pair_e, held, aliases, np.random.default_rng(19))
    blocked, spread = (result[name] for name in cadence.SCHEDULES)
    orders = [np.argsort(rows['idx'][:, :2].ravel()) for rows in (blocked, spread)]
    for key in (*cadence.FIELDS, 'original_row'):
        left, right = [rows[key][:, :2].reshape(256, *rows[key].shape[2:])[order]
                       for rows, order in zip((blocked, spread), orders, strict=True)]
        np.testing.assert_array_equal(left, right)
    assert np.count_nonzero(np.diff(blocked['e'][:, 0])) == 2
    np.testing.assert_array_equal(blocked['e'][:, 0], blocked['e'][:, 1])
    np.testing.assert_array_equal((spread['e'][:, :2] == 1).sum(1), 1)
    for rows in (blocked, spread):
        for key in cadence.FIELDS:
            np.testing.assert_array_equal(rows[key][:, 2:], before[key][:, 2:])
            np.testing.assert_array_equal(public[key], before[key])
        np.testing.assert_array_equal(np.bincount(rows['e'].ravel()), [62 * 128, 128, 80, 48])
        source = rows['idx'][:, :2] - 10000
        np.testing.assert_array_equal(rows['original_row'][:, :2], source + qr.JOINT * data.BATCH)
        np.testing.assert_array_equal(rows['noise'][:, :2], noise.ravel()[source])
        clean_after = data.select_rows(rows['x'], aliases, rows['e'])[1]
        np.testing.assert_array_equal(rows['clean'], clean_after)
        np.testing.assert_array_equal(rows['y'], np.where(rows['noise'], y.ravel()[rows['idx'] - 10000], clean_after))
        ids = data.pair_ids(rows['x'][:, :2])
        assert not held.ravel()[ids].any()
        np.testing.assert_array_equal(pair_e.ravel()[ids], rows['e'][:, :2])


def joint_fixture(tmp_path):
    spec = dict(scale=0., jitter=.07, p0=.55, split=False, read='hard', credit='soft')
    cfg = dict(seed=37, arm=dict(spec=spec))
    model = gain.Gain(core.Head(32, 32, device='cpu', dtype=torch.float32), spec, 700037, mode='gain')
    state = gain.AdamState(model)
    with torch.no_grad():
        model.gate.head.weight.zero_()
        model.gate.head.bias.copy_(torch.tensor([0., 2., 0., 0.]))
        state.qk_steps.copy_(torch.tensor([0, 101, 102, 103]))
        state.condition_steps.fill_(109)
        state.value_steps.fill_(109)
        for name in ('Q', 'K'):
            getattr(state, name + '_m')[1:].fill_(.2)
            getattr(state, name + '_v')[1:].fill_(.3)
    path = tmp_path / 'joint.pt'
    qr.checkpoint(path, model, state, qr.JOINT, cfg, lambda p, payload: torch.save(payload, p))
    saved = torch.load(path, map_location='cpu', weights_only=True)
    x = torch.from_numpy(examples()).long()
    y = torch.arange(data.BATCH) % 4
    rates = dict(lr_q=(0., .03, .04, .05), lr_c=.036, lr_v=.004)
    return cfg, saved, x, y, rates


def test_original_exact_and_inactive_stale_adam_is_frozen(tmp_path):
    cfg, saved, x, y, rates = joint_fixture(tmp_path)
    baseline, baseline_state = review.restore(saved, cfg)
    expected = gain.step(baseline, baseline_state, x, y, **rates)
    rng = np.random.default_rng(1)
    for arm, increments in (('original', [0, 1, 1, 1]), ('active', [0, 1, 0, 0]), ('fixed', [0, 0, 0, 0])):
        model, state = review.restore(saved, cfg)
        row = cadence.train_update(model, state, x, y, rates, arm, rng)
        assert row['loss'] == expected['loss'].item()
        np.testing.assert_array_equal(row['qk_clock_increment'], increments)
        for key in ('A', 'B', 'V', 'gate.head.weight', 'gate.head.bias'):
            review.exact(model.state_dict()[key], baseline.state_dict()[key])
        for slot in np.flatnonzero(np.array(increments) == 0):
            for name in ('Q', 'K'):
                review.exact(getattr(model, name)[slot], saved['model'][name][slot])
                for suffix in ('_m', '_v'):
                    key = name + suffix
                    review.exact(state.state_dict()[key][slot], saved['optimizer'][key][slot])
            review.exact(state.qk_steps[slot], saved['optimizer']['qk_steps'][slot])
        if arm == 'original':
            review.exact(model.state_dict(), baseline.state_dict())
            review.exact(state.state_dict(), baseline_state.state_dict())
            assert not torch.equal(model.Q[2], saved['model']['Q'][2])
    restored, moments = review.restore(saved, cfg)
    cadence.initialize(restored, moments, 'reset')
    for name in ('Q', 'K'):
        assert not getattr(moments, name + '_m')[1:].count_nonzero()
        review.exact(getattr(moments, name + '_v'), saved['optimizer'][name + '_v'])
    review.exact(moments.qk_steps, saved['optimizer']['qk_steps'])
    clean_model, clean_moments = review.restore(saved, cfg)
    review.exact(clean_model.state_dict(), saved['model'])
    review.exact(clean_moments.state_dict(), saved['optimizer'])


def test_policy_masks_use_prior_or_observed_posterior(monkeypatch):
    log_gate = torch.tensor([[0., 2., 1., 0.], [2., 0., 0., 0.]]).log_softmax(-1)
    logits = torch.zeros(2, 4, 2)
    logits[:, :, 0] = -8.
    logits[:, 3, 0] = 8.
    logits[:, 2, 1] = 3.
    monkeypatch.setattr(gain.latent, 'predict_all', lambda model, x: (log_gate, logits, None))
    args = (None, torch.empty(2, 45), torch.zeros(2, dtype=torch.long))
    rng = np.random.default_rng(9)
    assert cadence.permitted_routes(*args, 'active', rng).tolist() == [False, True, False, False]
    assert cadence.permitted_routes(*args, 'post', rng).tolist() == [False, False, False, True]
    a = cadence.permitted_routes(*args, 'random', np.random.default_rng(9))
    b = cadence.permitted_routes(*args[:2], torch.ones(2, dtype=torch.long), 'random', np.random.default_rng(9))
    review.exact(a, b)
    assert not a[0] and a[1:].sum() == 1


def test_global_checkpoint_round_trip(tmp_path):
    cfg, joint, x, y, rates = joint_fixture(tmp_path)
    model, state = review.restore(joint, cfg)
    cadence.initialize(model, state, 'global')
    assert model.spec['write'] == dict(cut=.95, scope='qk', prior_power=1.)
    cadence.train_update(model, state, x, y, rates, 'global', np.random.default_rng(11))
    path = tmp_path / 'final.pt'
    identity = dict(source_config=cfg, effective_spec=model.spec)
    stamp = cadence.save_checkpoint(path, model, state, identity)
    assert stamp['weights_sha256'] == qr.weights_hash(model)
    assert 'write' not in cfg['arm']['spec']
