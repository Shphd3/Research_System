import hashlib
import inspect
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import qk_core as core
import qk_prior as prior
import qk_run as run
from test_qk_core import batch

SPEC = dict(kind='causal', rate=.02, temperature=.2, coef=1.)
ROUTER = dict(scale=.25, jitter=.02, p0=.75, split=True, read='hard', credit='soft')


def arm_for(mode):
    arm = dict(label=mode, mode=mode, d=5, c=12, q=.003, v=.004, a=.01, ramp=1., review='normal')
    if mode in ('gain', 'learned'):
        arm['spec'] = ROUTER
    return arm


def test_next_word_learns_and_shuffle_preserves_batch_marginals():
    assert tuple(inspect.signature(prior.fit).parameters) == ('prompts', 'A', 'B', 'spec', 'seed')
    ids = torch.arange(12).repeat(5)
    prompts = torch.stack((71 + ids, 83 + (ids + 5) % 12), dim=-1).repeat(120, 1, 1)
    rng = torch.Generator().manual_seed(4)
    A, B = (torch.randn(12, 12, generator=rng) for _ in range(2))
    before = torch.random.get_rng_state().clone()
    trained, _, rows = prior.fit(prompts, A, B, SPEC, 9)
    assert rows[-1]['accuracy'] == 1 and rows[-1]['loss'] < rows[0]['loss']
    assert rows[-1]['targets'] == prompts.shape[0] * prompts.shape[1]
    shuffled = dict(SPEC, kind='shuffle')
    left, _, _ = prior.fit(prompts[:4], A, B, shuffled, 9)
    right, _, _ = prior.fit(prompts[:4], A, B, shuffled, 9)
    other, _, _ = prior.fit(prompts[:4], A, B, shuffled, 10)
    torch.testing.assert_close(left.state_dict(), right.state_dict(), rtol=0, atol=0)
    assert not torch.equal(left.A, other.A)
    permuted = prior.targets_for(ids, 'shuffle', torch.Generator().manual_seed(9))
    assert not torch.equal(permuted, ids)
    torch.testing.assert_close(permuted.sort().values, ids.sort().values)
    assert torch.equal(before, torch.random.get_rng_state())
    random_fit, _, _ = prior.fit(prompts, A, B, dict(SPEC, kind='random'), 99)
    torch.testing.assert_close(random_fit.state_dict(), trained.state_dict(), rtol=0, atol=0)
    applied = prior.condition_tables(A, B, trained, SPEC)
    for table in applied:
        torch.testing.assert_close(table.square().mean(-1), torch.ones(12))
    for spec in (dict(SPEC, coef=0.), dict(SPEC, kind='random')):
        torch.testing.assert_close(prior.condition_tables(A, B, trained, spec), (A, B), rtol=0, atol=0)


@pytest.mark.parametrize('mode', prior.MODES)
def test_prior_fork_only_changes_ab(mode):
    warmed = core.Head(5, 12)
    warm_hash = run.weights_hash(warmed)
    arm = arm_for(mode)
    cfg = dict(seed=19, arm=arm)
    base, base_state = run.start_arm(warmed, cfg)
    trained = prior.Tables(warmed.A + .25, warmed.B - .5)
    tables = prior.condition_tables(warmed.A, warmed.B, trained, SPEC)
    conditioned = dict(cfg, arm=dict(arm, prior=SPEC), condition_init_sha256=prior.condition_hash(*tables))
    model, state = run.start_arm(warmed, conditioned, prior_tables=tables)
    assert prior.condition_hash(model.A, model.B) == conditioned['condition_init_sha256']
    for key, tensor in base.state_dict().items():
        if key not in ('A', 'B'):
            torch.testing.assert_close(model.state_dict()[key], tensor, rtol=0, atol=0)
    assert run.weights_hash(warmed) == warm_hash
    torch.testing.assert_close(state.state_dict(), base_state.state_dict(), rtol=0, atol=0)
    zero = prior.condition_tables(warmed.A, warmed.B, trained, dict(SPEC, coef=0.))
    zero_cfg = dict(conditioned, arm=dict(arm, prior=dict(SPEC, coef=0.)),
                    condition_init_sha256=prior.condition_hash(*zero))
    unchanged, _ = run.start_arm(warmed, zero_cfg, prior_tables=zero)
    assert run.weights_hash(unchanged) == run.weights_hash(base)


def test_saved_prior_and_arm_checkpoints_share_ab_and_keep_target_accounting(tmp_path, monkeypatch):
    monkeypatch.setattr(run.data, 'WARM', 1)
    monkeypatch.setattr(run.data, 'STEPS', 3)
    monkeypatch.setattr(run, 'JOINT', 2)
    monkeypatch.setattr(run, 'BOUNDARIES', (1, 2, 3))
    monkeypatch.setattr(run, 'OLD_STEPS', (1, 2, 3))
    monkeypatch.setattr(run, 'write_events', lambda dest, updates, telemetry: {'n': len(updates)})
    monkeypatch.setattr(prior, 'write_events', lambda dest, updates, telemetry: {'n': len(updates)})
    u = SimpleNamespace(save=lambda path, value: path.write_text(json.dumps(value)),
                        sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest(),
                        digest=lambda array: hashlib.sha256(array.tobytes()).hexdigest())
    telemetry = SimpleNamespace(save_state=lambda path, value: torch.save(value, path))
    x, y = batch()
    group = torch.arange(64) % 4
    train = (x.repeat(3, 1, 1), y.repeat(3, 1), group.repeat(3, 1), group.roll(1).repeat(3, 1))
    panel = dict(x=x[:4].repeat(4, 1, 1), e=group[:4, None].expand(4, 4), perm=group[:4, None].expand(4, 4),
                 y=y[:4].repeat(4, 1).numpy(), pos=(y[:4] % 4).repeat(4, 1).numpy())
    panels = dict.fromkeys(run.PANELS, panel)
    warm = dict(q=.01, v=.01)
    (tmp_path / 'warm').mkdir()
    warmed, updates, record = run.train_warm(tmp_path, 1, 19, arm_for('shared'), warm, train, 'fixture', telemetry)
    arms = [dict(arm_for(mode), prior=SPEC) for mode in prior.MODES]
    run.validate_config(dict(data='test', worlds=[1], seed_offset=18, warm=warm, arms=arms))
    warm_hash = record['warm_sha256']
    tables, auxiliary = prior.save_replay(tmp_path / 'aux', dict(world=1, seed=19, prior=SPEC),
                                          train[0][:1, :, 42:44], warmed.A, warmed.B, telemetry, u)
    auxiliary['file'] = 'aux/prior_v1.pt'
    with np.load(tmp_path / 'aux' / 'updates.npz') as logged:
        assert logged['step'].tolist() == [1] and logged['targets'].tolist() == [64]
    hashes = set()
    for i, arm in enumerate(arms):
        cfg = dict(world=1, seed=19, arm=arm, warm_sha256=warm_hash, stream_sha256='fixture')
        dest = tmp_path / arm['label']
        run.train_arm(dest, cfg, warm, warmed, updates, record, bool(i), train, panels, telemetry, u,
                      prior_tables=tables, prior_record=auxiliary, prior_reused=bool(i))
        report = json.loads((dest / 'metrics.json').read_text())
        final = torch.load(dest / 'final.pt', weights_only=True)
        assert final['config'] == report['config'] == json.loads((dest / 'config.json').read_text())
        hashes.add(final['config']['condition_init_sha256'])
        assert final['config']['warm_sha256'] == report['warm']['warm_sha256'] == warm_hash
        assert report['tokens'] == final['tokens'] == 3 * 64
        assert report['budget']['auxiliary_targets'] == 64
        assert report['budget']['auxiliary_forward_mac'] == 64 * 12 * 12
        assert report['prior']['reused'] == bool(i)
        assert (dest / 'snapshots.npz').is_file()
    assert hashes == {prior.condition_hash(*tables)}
    assert run.weights_hash(warmed, canonical=True) == warm_hash
    assert {path.name for path in tmp_path.iterdir()} == {'warm', 'aux', *prior.MODES}
