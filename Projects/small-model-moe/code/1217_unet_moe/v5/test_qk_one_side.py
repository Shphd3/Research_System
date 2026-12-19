import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import qk_aggregate as agg
import qk_aggregate_run as run
from test_qk_aggregate import assert_same, warmed
from test_qk_core import batch


READS = {
    'blend': ('channels', ('channels', 'hard')),
    'score': ('scores', ('scores', 'hard')),
    'attention': ('attention', ('attention', 'hard')),
    'answer': ('probability', ('hard', 'probability')),
}
NAMES = tuple(side + suffix for side in ('q', 'k') for suffix in READS)
SEED = 19


def fork_fixture():
    warm = warmed()
    fork, _ = agg.fork(warm, SEED, prior_tables=(warm.A * .9, warm.B * 1.1))
    return warm, fork


def make_panel(x, y):
    return dict(x=x.reshape(4, -1, x.shape[-1]), y=y.reshape(4, -1).numpy(),
                pos=(y % 4).reshape(4, -1).numpy())


def test_default_arms_and_new_deployments():
    assert run.DEFAULT_ARMS == ('prob', 'channels', 'scores', 'attention', 'expected', 'qonly',
                                'konly', 'vonly', 'qkvs', 'qkvf')
    assert set(run.ONE_SIDE_ARMS) == set(NAMES)
    for name in NAMES:
        read, deploy = READS[name[1:]]
        assert run.ARMS[name] == (read, name[0], 'shared', deploy)
    run.validate_initialization('train', NAMES, 'native')
    run.validate_initialization('train', (*NAMES, 'channels'), 'identity')
    run.validate_write('train', (*NAMES, 'qonly'), 'all')


@pytest.mark.parametrize('name', NAMES)
def test_native_hash_and_identity_public_start(name):
    warm, fork = fork_fixture()
    read, side, value, deploy = run.ARMS[name]
    active = side.upper()
    inactive = 'K' if side == 'q' else 'Q'
    baseline, baseline_state = run.new_arm(warm, fork, SEED, {'q': 'qonly', 'k': 'kinit'}[side])
    native, state = run.new_arm(warm, fork, SEED, name)
    assert state.parts == baseline_state.parts == side
    assert run.qr.weights_hash(native) == run.qr.weights_hash(baseline)
    assert_same(state.state_dict(), baseline_state.state_dict())
    # Zero-centered jitter uses the first draw for Q and the next draw for K.
    generator = torch.Generator(device='cpu').manual_seed(SEED)
    q_noise = torch.randn(native.Q[1:].shape, dtype=native.Q.dtype, generator=generator)
    k_noise = torch.randn(native.K[1:].shape, dtype=native.K.dtype, generator=generator)
    noise = q_noise if side == 'q' else k_noise
    assert_same(getattr(native, active)[1:], agg.SPEC['jitter'] * noise)
    assert_same(getattr(native, inactive), getattr(baseline, inactive))
    assert run.parameter_counts(native, side, value, read)['trainable_qk_params'] == 3 * noise.shape[-1]

    x, _ = batch()
    identity, identity_state = run.new_arm(warm, fork, SEED, name, init='identity')
    for gains in (identity.Q, identity.K):
        assert_same(gains, torch.ones_like(gains))
    assert_same(identity_state.state_dict(), state.state_dict())
    logits, attention = agg.predict(fork, x, 'pick0')
    for policy in deploy:
        current, weights = agg.predict(identity, x, policy, side)
        torch.testing.assert_close(current.log_softmax(-1), logits.log_softmax(-1), atol=1e-13, rtol=0)
        torch.testing.assert_close(weights, attention, atol=1e-13, rtol=0)


@pytest.mark.parametrize('side', ('q', 'k'))
@pytest.mark.parametrize('perturbed', (False, True))
def test_one_sided_channels_equal_scores_in_read_and_gradient(side, perturbed):
    warm, fork = fork_fixture()
    model, _ = run.new_arm(warm, fork, SEED, side + 'blend')
    x, y = batch()
    panel = make_panel(x, y)
    active = model.Q if side == 'q' else model.K
    inactive = model.K if side == 'q' else model.Q
    with torch.no_grad():
        rng = torch.Generator(device='cpu').manual_seed(103)
        model.gate.head.weight.normal_(std=.2, generator=rng)
        if perturbed:
            active[1:].normal_(generator=rng)
            inactive[1:].normal_(generator=rng)
    # With the other side fixed at one, each score is a linear map of
    # the active gain. The normalized gate weights sum to one, so this
    # map commutes with gain averaging before the shared softmax and V.
    blend = agg.predict(model, x, 'channels', side)
    scores = agg.predict(model, x, 'scores', side)
    torch.testing.assert_close(blend, scores, atol=1e-13, rtol=0)
    a = F.cross_entropy(blend[0], y)
    b = F.cross_entropy(scores[0], y)
    torch.testing.assert_close(a, b, atol=1e-13, rtol=0)
    weights = tuple(agg.latent._weights(model).values())
    agrad = torch.autograd.grad(a, weights, materialize_grads=True)
    bgrad = torch.autograd.grad(b, weights, materialize_grads=True)
    torch.testing.assert_close(agrad, bgrad, atol=1e-13, rtol=0)
    assert not agrad[1 if side == 'q' else 0].count_nonzero()
    left, _ = run.score_panel(model, panel, 'channels', side)
    right, _ = run.score_panel(model, panel, 'scores', side)
    fields = ('nll', 'risk', 'attn_mass', 'confidence', 'target_probability')
    for first, second in zip(left, right, strict=True):
        np.testing.assert_allclose([first[key] for key in fields], [second[key] for key in fields], atol=1e-13, rtol=0)


@pytest.mark.parametrize('name', NAMES)
def test_training_records_primary_read_and_checkpoint(tmp_path, monkeypatch, name):
    warm, fork = fork_fixture()
    read, side, value, deploy = run.ARMS[name]
    x, y = batch()
    panel = make_panel(x, y)
    panels = dict.fromkeys(run.qr.PANELS, panel)
    start = run.data.WARM
    joint, final = start + 1, start + 2
    boundaries = (start, joint, final)
    monkeypatch.setattr(run, 'ENDPOINTS', {joint: 'joint', final: 'final'})
    monkeypatch.setattr(run.qr, 'BOUNDARIES', boundaries)
    monkeypatch.setattr(run.report, 'BOUNDARIES', boundaries)
    monkeypatch.setattr(run.report, 'JOINT', joint)
    monkeypatch.setattr(run.report, 'END', final)
    assert all(run.evaluation_panels(step) == run.qr.PANELS for step in boundaries)
    # Thresholds and retention denominators belong to the full evaluation grid.
    monkeypatch.setattr(run, 'acceptance', lambda points, correct: {})
    cfg = dict(world=1, seed=SEED - 700000, fork_weight_sha256=run.qr.weights_hash(fork))
    u = SimpleNamespace(save=lambda path, settings: path.write_text(json.dumps(settings)))
    training = ([x] * final, [y] * final)
    with torch.random.fork_rng(devices=[]):
        rows, curves, retention = run.train_arm(tmp_path, u, name, None, '', cfg, None, warm, fork,
                                                training, panels, [agg.RATES] * 2, None, 0., 0., {})
    assert [(row['inference'], row['primary']) for row in rows] == [(deploy[0], True), (deploy[1], False)]
    assert all(row['parts'] == side and row['train_read'] == read and row['value'] == value for row in rows)
    assert {row['inference'] for row in retention} == set(deploy)
    folder = tmp_path / 'w1' / name
    settings = json.loads((folder / 'config.json').read_text())
    assert settings['parts'] == side and settings['primary_read'] == deploy[0]
    assert settings['evaluation_reads'] == list(deploy) and settings['training_read'] == read
    restored, state = run.new_arm(warm, fork, SEED, name)
    before = {key: tensor.clone() for key, tensor in restored.state_dict().items()}
    for step, mark in ((joint, 'joint'), (final, 'final')):
        saved = torch.load(folder / f'{mark}.pt', weights_only=True)
        assert saved['config'] == settings and saved['step'] == saved['data_cursor'] == step
        assert saved['tokens'] == step * run.data.BATCH
        restored.load_state_dict(saved['model'], strict=True)
        state.load_state_dict(saved['optimizer'], strict=True)
        assert run.qr.weights_hash(restored) == saved['weights_sha256'] == rows[0][mark + '_sha256']
        assert state.parts == side and state.qk_steps.tolist() == [0, step - start, step - start, step - start]
        active = side.upper()
        frozen = 'K' if side == 'q' else 'Q'
        assert_same(getattr(restored, frozen), before[frozen])
        assert_same(getattr(restored, active)[0], before[active][0])
        assert not getattr(state, frozen + '_m').any() and not getattr(state, frozen + '_v').any()
        assert not torch.equal(getattr(restored, active)[1:], before[active][1:])
        for policy in deploy:
            expected, _ = run.score_panel(restored, panel, policy, side)
            recorded = [row for row in curves if (row['step'], row['panel'], row['inference']) == (step, 'old_seen', policy)]
            assert len(recorded) == 4
            for actual, metrics in zip(recorded, expected, strict=True):
                assert {key: actual[key] for key in metrics} == metrics
    assert rows[0]['train_forward_mac_per_example'] == run.forward_mac(restored, read, diagnostic=False)
    for row in rows:
        assert row['forward_mac'] == run.forward_mac(restored, row['inference'], diagnostic=True)


def test_reject_invalid_one_sided_options():
    for init in ('weak', *run.CUE_INITIALIZATIONS, *agg.W_INITIALIZATIONS):
        with pytest.raises(AssertionError, match='native or identity'):
            run.validate_initialization('train', ['qblend', 'kanswer'], init)
        with pytest.raises(AssertionError, match='native or identity'):
            run.new_arm(None, None, SEED, 'qblend', init=init)
    with pytest.raises(AssertionError):
        run.validate_initialization('intervene', ['kblend'], 'native')
    with pytest.raises(AssertionError):
        run.validate_initialization('train', ['qblend', 'qonly'], 'identity')
    for write in ('private', 'both', 'rotated', 'mass'):
        with pytest.raises(AssertionError):
            run.validate_write('train', ['qonly', 'qanswer'], write)
    with pytest.raises(AssertionError):
        run.validate_free_lr('train', ['kanswer'], 'native', 'all', .03, .01)
