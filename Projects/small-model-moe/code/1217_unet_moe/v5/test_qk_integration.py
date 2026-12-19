import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import qk_core as core
import qk_latent as latent
import qk_run as run
from test_qk_core import batch

SPEC = dict(scale=0., jitter=.02, p0=.75, split=True, read='hard', credit='soft')
RATES = dict(lr_q=.002, lr_c=.01, lr_v=.004)


def arm(mode):
    result = dict(label=mode, mode=mode, d=5, c=6, q=.002, a=.01, v=.004, ramp=1., review='freeze_c')
    if mode == 'learned':
        result['spec'] = dict(SPEC)
    return result


def test_config_accepts_mixed_arms_and_requires_learned_spec():
    config = dict(data='fixture', worlds=[1], seed_offset=1, warm=dict(q=.01, v=.01),
                  arms=[arm('shared'), dict(arm('learned'), q=[.001, .002, .003, .004])])
    run.validate_config(config)
    del config['arms'][1]['spec']
    with pytest.raises(AssertionError):
        run.validate_config(config)


def test_learned_training_and_scoring_do_not_route_on_group_or_truth():
    warmed = core.Head(5, 6)
    cfg = dict(arm=arm('learned'), seed=17)
    model, state = run.start_arm(warmed, cfg)
    reference, other = run.start_arm(warmed, cfg)
    x, y = batch()
    e, shuffled = torch.arange(64) % 4, torch.arange(64).roll(9) % 4
    got, _ = run.update_batch(model, state, x, y, e, shuffled, RATES)
    expected = latent.step(reference, other, x, y, None, **RATES)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)
    assert got['condition_steps'].item() == 1
    assert got['delta_norm']['gate'] > 0
    clean, pos = y.numpy(), (y % 4).numpy()
    _, original = run.score_group(model, x, clean, pos, e, shuffled)
    _, changed = run.score_group(model, x, 15 - clean, 3 - pos, shuffled, e)
    for key in ('pred', 'attn_pred'):
        np.testing.assert_array_equal(original[key], changed[key])
    assert not np.array_equal(original['nll'], changed['nll'])


def test_mixed_attention_clips_only_roundoff_and_rejects_invalid_mass():
    model = SimpleNamespace(mode='learned', spec={'read': 'mix'})
    x, y = batch()
    x, y = x[:1], y[:1]
    clean, pos = np.array([0]), np.array([0])

    def score(mass):
        def call(actual, prefix, group):
            assert actual is model and prefix is x and group is None
            return torch.zeros(1, 16), torch.tensor([[mass, 0., 0., 0.]])
        return run.score_group(model, x, clean, pos, y, y, evaluate_fn=call)

    row, raw = score(1. + torch.finfo(torch.float32).eps)
    assert row['attn_mass'] == raw['attn_mass'][0] == 1.
    with pytest.raises(AssertionError):
        score(1.01)


def test_gate_grid_is_lexicographic_and_uses_no_expert_forward():
    model, _ = run.start_arm(core.Head(5, 6), dict(arm=arm('learned'), seed=13))
    with torch.no_grad():
        model.Q.fill_(float('nan'))
        expected = model.gate(model.A[3:4] * model.B[8:9]).exp().numpy()[0]
    grid = run.gate_grid(model)
    assert grid.shape == (12, 12, 4)
    np.testing.assert_allclose(grid[3, 8], expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize('mode', ['shared', 'learned'])
def test_joint_final_and_update_schema(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(run.data, 'WARM', 1)
    monkeypatch.setattr(run.data, 'STEPS', 3)
    monkeypatch.setattr(run, 'JOINT', 2)
    monkeypatch.setattr(run, 'BOUNDARIES', (1, 2, 3))
    monkeypatch.setattr(run, 'OLD_STEPS', (1, 2, 3))
    monkeypatch.setattr(run, 'write_events', lambda dest, updates, telemetry: {'n': len(updates)})
    u = SimpleNamespace(save=lambda path, obj: path.write_text(json.dumps(obj)),
                        sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest())
    telemetry = SimpleNamespace(save_state=lambda path, state: torch.save(state, path))
    (tmp_path / 'warm').mkdir()
    x, y = batch()
    group = torch.arange(64) % 4
    train = (x.repeat(3, 1, 1), y.repeat(3, 1), group.repeat(3, 1), group.roll(1).repeat(3, 1))
    panel = dict(x=x[:4].repeat(4, 1, 1), e=group[:4, None].expand(4, 4),
                 perm=group[:4, None].expand(4, 4), y=y[:4].repeat(4, 1).numpy(),
                 pos=(y[:4] % 4).repeat(4, 1).numpy())
    panels = dict.fromkeys(run.PANELS, panel)
    config = arm(mode)
    warm = dict(q=.01, v=.02)
    warmed, updates, record = run.train_warm(tmp_path, 1, 17, config, warm, train, 'fixture', telemetry)
    cfg = dict(world=1, seed=17, arm=config, stream_sha256='fixture', warm_sha256=record['warm_sha256'])
    dest = tmp_path / mode
    result = run.train_arm(dest, cfg, warm, warmed, updates, record, False, train, panels, telemetry, u)
    joint, final = [torch.load(dest / (name + '.pt'), weights_only=True) for name in ('joint', 'final')]
    assert (joint['step'], joint['tokens'], final['step'], final['tokens']) == (2, 128, 3, 192)
    for phase, state in [('joint', joint), ('final', final)]:
        assert result[phase]['weights_sha256'] == state['weights_sha256']
    assert joint['optimizer']['condition_steps'].item() == final['optimizer']['condition_steps'].item() == 1
    for key in ('A', 'B'):
        assert torch.equal(joint['model'][key], final['model'][key])
    with np.load(dest / 'updates.npz') as report:
        np.testing.assert_array_equal(report['condition_steps'], [0, 1, 1])
        if mode == 'learned':
            assert result['fork_weight_sha256'] == joint['config']['fork_weight_sha256']
            assert result['fork_weight_sha256'] != record['warm_sha256']
            assert report['parameters'].tolist() == list(latent.PARAMETERS)
            assert report['warm_parameters'].tolist() == list(core.PARAMETERS)
            assert report['gate_diagnostics_start_step'].item() == 2
            for key in ('gate_loads', 'responsibility_mass', 'gate_entropy'):
                assert not report[key][0].any()
            for key in ('grad_norm', 'delta_norm'):
                assert not report[key][0, core.PARAMETERS.index('U')].any()
            np.testing.assert_array_equal(report['gate_loads'][1:].sum(1), [64, 64])
            np.testing.assert_allclose(report['responsibility_mass'][1:].sum(1), [64, 64], atol=1e-5)
            assert torch.equal(joint['model']['gate.head.weight'], final['model']['gate.head.weight'])
            assert torch.equal(joint['model']['gate.head.bias'], final['model']['gate.head.bias'])
            for phase in ('joint', 'final'):
                with np.load(dest / (phase + '_gate.npz')) as grid:
                    assert grid['probabilities'].shape == (12, 12, 4)
                    np.testing.assert_array_equal(grid['a_tokens'], np.arange(71, 83))
                    np.testing.assert_array_equal(grid['b_tokens'], np.arange(83, 95))
        else:
            assert report['parameters'].tolist() == list(core.PARAMETERS)
            assert 'gate_loads' not in report and 'warm_parameters' not in report
            assert 'fork_weight_sha256' not in result
            assert not (dest / 'joint_gate.npz').exists()
    with np.load(dest / 'snapshots.npz') as snapshots:
        assert snapshots['panels'].tolist() == list(run.PANELS)
        assert snapshots['old_seen_pred'].shape == (3, 4, 4)
