from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import qk_cue_repair as repair


def test_mixed_feedback_matches_reference_and_prior_can_saturate():
    prior = torch.tensor([[.997, .001, .001, .001]] * 6).log()
    pair = torch.tensor([1, 1, 3, 4, 4, 5])
    observed = torch.tensor([1, 1, 1, 0, 1, 1])
    logits = torch.tensor([[2., 0., 0.], [0., 4., 0.], [2., 0., 1.], [2., 0., 1.]]).repeat(len(pair), 1, 1)
    # For cue 5 the maximum-likelihood branch misses, but branch 1 predicts the answer.
    logits[-1, 1] = torch.tensor([0., 1., 0.])
    logits[-1, 2] = torch.tensor([.01, 0., -8.])
    state = repair.Feedback(len(prior))
    state.update(pair, prior[pair], logits, observed)
    reference = repair.credit.CreditState(len(prior))
    reference.update(pair, logits, observed)
    torch.testing.assert_close(state.total, reference.total, atol=0, rtol=0)
    assert state.count.tolist() == [0, 2, 0, 1, 2, 1]
    assert state.events.tolist() == [0, 2, 0, 1, 1, 1]
    assert state.hits[4].tolist() == [1, 1, 1, 1]
    torch.testing.assert_close(state.repair[1], state.total[1], atol=0, rtol=0)
    torch.testing.assert_close(state.posterior.sum(-1), state.count.double())
    choices = repair.choose_policies(prior, state)
    assert choices['primary'][1] == 1 and choices['self'][1] == 0
    assert choices['repair'][1] == 1 and choices['repair'][3] == 0
    assert choices['only_wrong'][1] == 1
    for name in ('primary', 'self', 'repair', 'rolled', 'only_wrong'):
        assert choices[name][[0, 2]].tolist() == [0, 0]
    assert choices['channels_repair'][[0, 2]].tolist() == [repair.CHANNELS] * 2
    supported = state.count.nonzero(as_tuple=True)[0]
    torch.testing.assert_close(choices['channels_displaced'][supported], choices['channels_repair'][supported].roll(1))
    for name in ('channels_repair', 'channels_displaced'):
        assert choices[name].ne(repair.CHANNELS).sum() == choices['channels_repair'].ne(repair.CHANNELS).sum()


def test_weak_feedback_and_training_only_wrong_boundary():
    prior = torch.tensor([[.997, .001, .001, .001]] * 3).log()
    state = repair.Feedback(3)
    state.count[:] = torch.tensor([1, 3, 2])
    state.total[:] = torch.tensor([[.24, .28, .24, .24], [.1, 2.7, .1, .1], [.1, 1.7, .1, .1]])
    state.hits[:, 0] = torch.tensor([0, 2, 1])
    decisions = repair.choose_policies(prior, state)
    assert decisions['primary'].tolist() == [0, 1, 1]
    assert decisions['only_wrong'].tolist() == [0, 0, 1]
    assert decisions['channels_repair'].tolist() == [repair.CHANNELS, repair.CHANNELS, 1]
    rolled = (.5 * prior.double().exp() + state.total.roll(1, dims=0)).argmax(-1)
    torch.testing.assert_close(decisions['rolled'], rolled)


def test_replay_batches_verify_visible_prior_and_keep_observed_counts(monkeypatch):
    monkeypatch.setattr(repair, 'BATCH', 2)
    prior = torch.tensor([[.4, .3, .2, .1]] * 4).log()
    x = torch.zeros(3, 45, dtype=torch.long)
    repair.base.set_cues(x.numpy(), np.array([1, 2, 1]))
    y = torch.tensor([1, 0, 1])
    reads = []

    def fake_read(model, words):
        ids = repair.credit.pair_ids(words)
        reads.append(ids.tolist())
        return prior[ids], torch.zeros(len(words), 4, 2)

    monkeypatch.setattr(repair.profile, 'read_branches', fake_read)
    state = repair.collect_feedback(None, x, y, prior)
    assert reads == [[1, 2], [1]] and state.count.tolist() == [0, 2, 1, 0]
    assert state.hits[2].tolist() == [1, 1, 1, 1] and not state.events.any()
    with pytest.raises(AssertionError):
        repair.collect_feedback(None, x, y, prior.flip(-1))


def test_held_outcomes_only_change_metrics_and_oracle():
    ids = np.array([1, 1, 2])
    branches = np.array([[[4, 0], [0, 4], [2, 0], [1, 0]]] * len(ids), dtype=float)
    channels = np.array([[4., 0.], [0., 4.], [4., 0.]])
    hard = np.array([0, 0, 0])
    decisions = dict(native_hard=hard, native_channels=np.full(3, repair.CHANNELS),
                     channels_repair=np.array([repair.CHANNELS, 1, repair.CHANNELS]),
                     hard_equal=np.array([0, 1, 0]))
    support = [dict(world=27, pair=i, n=2, native_hard_route=0, hard_equal_route=int(decisions['hard_equal'][i]))
               for i in range(3)]
    clean = np.array([1, 1, 0])
    identity = dict(world=27, panel='old_seen', e=1)
    selected = repair.policy_logits(ids, branches, channels, decisions)
    np.testing.assert_array_equal(selected['channels_repair'][1], [branches[0, 1], branches[1, 1], channels[2]])
    rows, diagnostics = repair.score_panel(ids, branches, channels, clean, decisions, support, identity)
    rows = {row['policy']: row for row in rows}
    old, new = rows['native_channels'], rows['channels_repair']
    assert (old['correct'], new['correct'], new['wrong_to_correct'], new['correct_to_wrong']) == (2, 3, 1, 0)
    assert new['changed_from_hard_count'] == 3 and new['channel_read_count'] == 1
    expected = repair.data.expected_nll(selected['channels_repair'][1], clean).mean()
    assert new['nll'] == pytest.approx(expected)
    assert new['risk'] == pytest.approx(expected - repair.profile.report.ENTROPY)
    edited = rows['hard_equal']
    assert (edited['correct'], edited['changed_from_hard_count'], edited['channel_read_count']) == (3, 2, 0)
    assert diagnostics[0]['hard_equal_route'] == 1
    assert rows['oracle']['nondeployable'] and diagnostics[0]['oracle_route'] == 1
    assert diagnostics[0]['route_1_correct'] == diagnostics[0]['n'] == 2
    assert diagnostics[0]['channels_correct'] == 1
    _, after = repair.score_panel(ids, branches, channels, 1 - clean, decisions, support, identity)
    assert after[0]['oracle_route'] == 0
    for name, output in repair.policy_logits(ids, branches, channels, decisions).items():
        for actual, before in zip(output, selected[name], strict=True):
            np.testing.assert_array_equal(actual, before)


def test_cli_defaults_to_q51():
    args = repair.parse_args(['q52', '--worlds', '173901'])
    assert args.archive == 'q51base' and args.workers == 2 and args.worlds == [173901]
    args = repair.parse_args(['q60edit', '--archive', 'q58recent', '--worlds', *map(str, repair.Q58_WORLDS)])
    assert args.archive == 'q58recent' and args.worlds == list(range(174201, 174361))


def test_minimum_edit_satisfies_equality_and_metric_stationarity():
    seen = torch.tensor([[1., 0., 1.], [1., 1., 1.], [1., 2., 1.], [0., 1., 1.]], dtype=torch.float64)
    x = seen[[0, 3]]
    desired = x.new_tensor([[3., -1., -1., -1.], [-2., 6., -2., -2.]])
    null = x.new_tensor([1., 1., -1.])
    eye = torch.eye(3, dtype=x.dtype)
    torch.testing.assert_close(x @ null, x.new_zeros(2))
    for weights in (None, x.new_full((4,), .25), x.new_tensor([.1, .2, .3, .4])):
        delta = repair.minimum_gate_edit(seen, x, desired, weights)
        torch.testing.assert_close(x @ delta, desired)
        metric = eye
        if weights is not None:
            raw = sum(w * torch.outer(u, u) for w, u in zip(weights, seen, strict=True))
            metric = raw + .01 * raw.trace() / 3 * eye
        torch.testing.assert_close(null @ metric @ delta, x.new_zeros(4), rtol=0, atol=1e-12)


def test_covariance_edit_reduces_weighted_drift_on_correlated_cues():
    seen = torch.tensor([[1., 0., 1.], [1., 1., 1.], [1., 2., 1.]], dtype=torch.float64)
    desired = seen.new_tensor([[3., -1., -1., -1.]])
    weights = seen.new_tensor([.1, .1, .8])
    euclidean = repair.minimum_gate_edit(seen, seen[:1], desired, None)
    frequency = repair.minimum_gate_edit(seen, seen[:1], desired, weights)
    drift = lambda delta: (weights[1:, None] * (seen[1:] @ delta).square()).sum()
    assert drift(frequency) < drift(euclidean)
    assert frequency.norm() > euclidean.norm()


@pytest.mark.parametrize('has_correction', [False, True])
@torch.no_grad()
def test_gate_edits_match_saved_native_head_and_preserve_original(has_correction):
    gate = repair.base.st.latent.PrefixRouter(context=32, experts=3, split=False)
    gate.head.weight.zero_()
    gate.head.bias.copy_(torch.tensor([1., 0., 0., 0.]))
    model = SimpleNamespace(A=torch.ones(12, 32), B=torch.zeros(12, 32), gate=gate, spec={'split': False})
    model.B[:, 0] = 1
    model.B[:, 1] = torch.arange(12)
    cues = torch.arange(repair.PAIR_COUNT)
    hidden = model.A[cues // repair.WORDS] * model.B[cues % repair.WORDS]
    old = repair.profile.old_gate(model, cues // repair.WORDS, cues % repair.WORDS)
    state = repair.Feedback(repair.PAIR_COUNT)
    state.count[:3] = torch.tensor([3, 2, 5])
    if has_correction:
        state.total[0, 2] = 3.
    choices = repair.choose_policies(old, state)
    assert (*choices, 'oracle') == repair.POLICIES
    before = deepcopy(gate.state_dict())

    def digest(*arrays):
        return sha256(b''.join(array.tobytes() for array in arrays)).hexdigest()

    edited, audit = repair.edit_gate(model, old, state, choices, digest)
    assert tuple(edited) == repair.EDIT_POLICIES
    assert audit['correction_cues'] == ([0] if has_correction else [])
    assert audit['targets'] == ([2] if has_correction else []) and audit['seen_cues'] == [0, 1, 2]
    assert audit['policies']['hard_equal']['cue_weights'] == pytest.approx([1 / 3] * 3)
    assert audit['policies']['hard_frequency']['cue_weights'] == pytest.approx([.3, .2, .5])
    support = repair.support_rows(174201, old, state, dict(choices, **edited))
    for name, picked in edited.items():
        fit = audit['policies'][name]
        restored = deepcopy(gate.head)
        restored.weight.copy_(torch.tensor(fit['weight'], dtype=restored.weight.dtype))
        restored.bias.copy_(torch.tensor(fit['bias'], dtype=restored.bias.dtype))
        assert fit['head_sha256'] == digest(restored.weight.numpy(), restored.bias.numpy())
        scores = restored(hidden)
        torch.testing.assert_close(picked, scores.argmax(-1), atol=0, rtol=0)
        assert [row[f'{name}_route'] for row in support] == picked.tolist()
        assert fit['correction_count'] == int(has_correction)
        if has_correction:
            assert picked[0] == 2 and fit['max_margin_error'] < 1e-6
            assert fit['delta_frobenius_norm'] > 0 and fit['solve_product_mac'] == 33 * 5
            assert fit['changed_other_seen'] == int(picked[1:3].ne(choices['native_hard'][1:3]).sum())
            assert fit['changed_unsupported'] == int(picked[3:].ne(choices['native_hard'][3:]).sum())
            drift = scores[1:3].double() - gate(hidden)[1:3].double()
            assert fit['mean_squared_logit_drift_other_seen'] == pytest.approx(float(drift.square().mean()))
        else:
            torch.testing.assert_close(picked, choices['native_hard'], atol=0, rtol=0)
            assert fit['delta_frobenius_norm'] == fit['mean_squared_logit_drift_other_seen'] == 0
            assert fit['covariance_mac'] == fit['solve_product_mac'] == 0
            assert fit['max_margin_error'] is None
    torch.testing.assert_close(gate.state_dict(), before, atol=0, rtol=0)
