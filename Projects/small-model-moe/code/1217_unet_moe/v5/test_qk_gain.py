from copy import deepcopy
import math

import pytest
import torch
import torch.nn.functional as F

import qk_core as core
import qk_gain as gain
import qk_latent as latent
import qk_run as run
from test_qk_core import batch

SPEC = dict(scale=-.3, jitter=.2, p0=.75, split=True, read='hard', credit='soft')
RATES = dict(lr_q=(.002, .003, .004, .005), lr_c=.01, lr_v=.004)


def make(mode, **spec):
    warm = core.Head(7, 5, dtype=torch.float64)
    cfg = dict(seed=19, arm=dict(mode=mode, spec=dict(SPEC, **spec)))
    model, state = run.start_arm(warm, cfg)
    return warm, cfg, model, state


def test_fused_scores_and_gradients_match_explicit_diagonal_factors():
    warm, cfg, model, _ = make('gain')
    oracle, _ = run.start_arm(warm, dict(cfg, arm=dict(cfg['arm'], mode='gain_oracle')))
    torch.testing.assert_close((model.Q, model.K), (oracle.Q, oracle.K), atol=0, rtol=0)
    x, _ = batch()
    f, keys, _, _, _ = core.cue_features(x, model.Q.dtype)
    q_gain = model.Q.detach().clone().requires_grad_()
    k_gain = model.K.detach().clone().requires_grad_()
    q = f @ (torch.diag_embed(q_gain) @ warm.Q[0].detach())
    k = keys @ (torch.diag_embed(k_gain) @ warm.K[0].detach())[:, None]
    expanded = (k * q[:, :, None]).sum(-1).transpose(0, 1) / math.sqrt(warm.width)
    combined = model._scores(f, keys, model.Q, model.K)
    torch.testing.assert_close(combined, expanded, atol=1e-13, rtol=0)
    coefficient = torch.linspace(-1, 1, expanded.numel(), dtype=expanded.dtype).reshape_as(expanded)
    expected = torch.autograd.grad((expanded * coefficient).sum(), (q_gain, k_gain))
    actual = torch.autograd.grad((combined * coefficient).sum(), (model.Q, model.K))
    torch.testing.assert_close(actual, expected, atol=1e-13, rtol=0)
    public = torch.zeros(len(x), dtype=torch.long)
    torch.testing.assert_close(gain.evaluate(oracle, x, public), core.evaluate(warm, x), atol=1e-13, rtol=0)


def test_oracle_uses_true_group_and_preserves_absent_adam_slots():
    _, cfg, model, state = make('gain_oracle')
    x, y = batch()
    first = torch.full_like(y, 2)
    second = torch.full_like(y, 1)
    gain.step(model, state, x, y, first, **RATES)
    weights, moments = deepcopy(model.state_dict()), deepcopy(state.state_dict())
    logits, _ = gain.evaluate(model, x, second)
    row, _ = run.update_batch(model, state, x, y, second, first, RATES)
    torch.testing.assert_close(row['loss'], F.cross_entropy(logits, y), atol=0, rtol=0)
    assert row['loads'].tolist() == [0, 64, 0, 0]
    assert state.qk_steps.tolist() == [0, 1, 1, 0]
    assert state.condition_steps.item() == 0 and state.value_steps.item() == 2
    absent = [0, 2, 3]
    for name in ('Q', 'K'):
        assert torch.equal(model.state_dict()[name][absent], weights[name][absent])
        for suffix in ('_m', '_v'):
            key = name + suffix
            assert torch.equal(state.state_dict()[key][absent], moments[key][absent])
    for name in ('Q0', 'K0', 'W'):
        assert torch.equal(model.state_dict()[name], weights[name])
    clean, pos = y.numpy(), (y % 4).numpy()
    _, raw = run.score_group(model, x, clean, pos, second, first)
    expected, _ = gain.evaluate(model, x, second)
    assert raw['pred'].tolist() == expected.argmax(1).tolist()
    with pytest.raises(AssertionError, match='true group'):
        gain.step(model, state, x, y, **RATES)


@pytest.mark.parametrize(('split', 'credit'), [(True, 'soft'), (False, 'winner')])
def test_gain_hard_read_group_isolation_and_checkpoint_replay(tmp_path, split, credit):
    warm, cfg, model, state = make('gain', split=split, credit=credit)
    x, y = batch()
    i = torch.arange(len(x))
    log_gate, logits, attention = latent.predict_all(model, x)
    pick = log_gate.argmax(1)
    expected = logits[i, pick], attention[i, pick]
    torch.testing.assert_close(gain.evaluate(model, x), expected, atol=1e-13, rtol=0)
    assert not pick.count_nonzero()
    hard_only = deepcopy(model)
    with torch.no_grad():
        hard_only.Q[1:].fill_(float('nan'))
    torch.testing.assert_close(gain.evaluate(hard_only, x), expected, atol=1e-13, rtol=0)
    with pytest.raises(AssertionError, match='no training groups'):
        gain.step(model, state, x, y, i % 4, **RATES)
    with pytest.raises(AssertionError, match='visible tokens only'):
        gain.evaluate(model, x, i % 4)
    row, _ = run.update_batch(model, state, x, y, i % 4, (i + 1) % 4, RATES)
    log_joint = log_gate + logits.log_softmax(-1)[i[:, None], torch.arange(4), y[:, None]]
    torch.testing.assert_close(row['loss'], -log_joint.detach().logsumexp(1).mean(), atol=1e-13, rtol=0)
    assert run.gate_grid(model).shape == (12, 12, 4)
    path = tmp_path / 'gain.pt'
    run.checkpoint(path, model, state, 1, cfg, lambda path, payload: torch.save(payload, path))
    saved = torch.load(path, weights_only=True)
    restored, restored_state = run.start_arm(warm, cfg)
    restored.load_state_dict(saved['model'], strict=True)
    restored_state.load_state_dict(saved['optimizer'], strict=True)
    torch.testing.assert_close(gain.evaluate(restored, x), gain.evaluate(model, x), atol=0, rtol=0)
    assert run.weights_hash(restored) == saved['weights_sha256']
    with torch.no_grad():
        restored.W[0, 0] += 1
    assert run.weights_hash(restored) != saved['weights_sha256']
    restored.load_state_dict(saved['model'], strict=True)
    left = gain.step(restored, restored_state, x, y.roll(1), **RATES)
    right = gain.step(model, state, x, y.roll(1), **RATES)
    torch.testing.assert_close(left, right, atol=0, rtol=0)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(restored_state.state_dict(), state.state_dict(), atol=0, rtol=0)


@pytest.mark.parametrize('mode', ['gain_oracle', 'gain'])
def test_budget_counts_fixed_storage_and_executed_routes(mode):
    _, _, model, _ = make(mode)
    budget = model.budget()
    learned = mode == 'gain'
    trainable = 4 * (32 + 24) + 16 * 16 + (24 * 5 + 4 * (5 + 1) if learned else 0)
    assert trainable == budget['trainable_parameters'] == sum(p.numel() for p in model.parameters())
    assert budget['stored_parameters'] == sum(t.numel() for t in model.state_dict().values())
    assert budget['effective_parameters'] == trainable + (32 + 24) * 7
    assert budget['merged_matrix_elements'] == 32 * 24
    assert budget['selected_qk_groups'] == 1 and budget['train_qk_groups'] == (4 if learned else 1)
    assert budget['forward_mac_per_example'] == 928 + (20 if learned else 0)
    assert budget['train_forward_mac_per_example'] == (4 * 928 + 20 if learned else 928)
