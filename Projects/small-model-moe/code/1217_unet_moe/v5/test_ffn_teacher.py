import numpy as np
import pytest
import torch

import ffn_teacher as teacher


def test_peer_distribution_excludes_student_and_averages_probabilities():
    logits = torch.tensor([[80., -80.], [2., 0.], [0., 0.], [0., 1.]], dtype=torch.float64)
    called = []

    def read(i):
        called.append(i)
        return logits[i]

    actual = teacher.peer_probability(read, range(4), 0)
    assert called == [1, 2, 3]
    torch.testing.assert_close(actual, logits[1:].softmax(-1).mean(0))
    assert not torch.allclose(actual, logits[1:].mean(0).softmax(-1))


def test_expected_ce_self_minimum_and_within_batch_donor():
    own = torch.tensor([[[.8, .2], [.4, .6]], [[.3, .7], [.9, .1]]], dtype=torch.float64)
    peer = own.flip(-1)
    native = teacher.expected_costs(own.log(), peer, own, moved=True)
    alternative = teacher.expected_costs(peer.log(), peer, own, moved=False)
    torch.testing.assert_close(native['self'], -(own * own.log()).sum(-1))
    torch.testing.assert_close(native['moved'], -(peer.roll(1, dims=0) * own.log()).sum(-1))
    assert (native['self'] < alternative['self']).all()
    assert (alternative['peer'] < native['peer']).all()
    assert set(alternative) == {'peer', 'self'}


def test_teacher_rank_columns_put_the_live_native_pair_first():
    loss = np.arange(6, dtype=np.float64).reshape(1, 1, 6) + .125
    scores = np.array([[[1., 2., 1., 0.]]])
    ranks = np.array([[[1, 2, 0, 3]]], dtype=np.uint8)
    native = np.array([[3]], dtype=np.uint8)
    actual = teacher.rank_expected(loss, scores, ranks, native)
    np.testing.assert_array_equal(actual, loss[..., [3, 0, 4, 1, 5, 2]])
    with pytest.raises(AssertionError, match='Native pair ID'):
        teacher.rank_expected(loss, scores, ranks, native - 1)


def test_actual_fit_reproduces_f03_ridge_actions_without_extra_rx_choices(monkeypatch):
    spans = dict(fit=slice(0, 2), tune=slice(2, 4), test=slice(4, 6))
    monkeypatch.setattr(teacher, 'SPLITS', spans)
    monkeypatch.setattr(teacher.route, 'BATCH', 1)
    x = torch.tensor([[-2., 5.], [-1., 5.], [1., 5.], [2., 5.], [3., 999.], [-3., 999.]], dtype=torch.float64)
    ce = np.full((6, 1, 6), 10.)
    ce[..., 1] -= x[:, 0].numpy()[:, None]
    ce[..., 2:] += 1
    seen = []

    def read(part):
        seen.append(part.start)
        return x[part].clone()

    actual, _, tune, selection, _ = teacher.fit_policy(read, 2, ce[:2], ce[2:4], 'cpu', 'actual_RX')
    assert set(seen) == set(range(6))
    fit, original_tune, selected, _ = teacher.f.calibrate(read, 2, ce[:2], ce[2:4], spans['fit'], spans['tune'], 'cpu')
    original = teacher.f.infer(read, fit, selected, spans['test'], 1, 'RX')
    assert set(actual) == {(scope, 'actual_RX') for scope in teacher.SCOPES}
    assert selected == selection
    for scope in teacher.SCOPES:
        np.testing.assert_array_equal(actual[scope, 'actual_RX'], original[scope, 'RX'])
        np.testing.assert_array_equal(tune['ridge', scope], original_tune['ridge', scope])
        np.testing.assert_array_equal(actual[scope, 'actual_RX'], [[1], [0]])


def test_assembly_and_signed_contrasts_use_true_test_ce():
    ce = np.full((2, 1, 6), 10.)
    ce[:, 0, 1] = [8., 11.]
    ce[:, 0, 3] = 6.
    peer_ce = ce.copy()
    peer_ce[:, 0, 1] = [7., 8.]
    peer_ce[:, 0, 4] = 5.
    actions = {(scope, policy): np.zeros((2, 1), dtype=np.uint8)
               for scope in teacher.SCOPES for policy in teacher.POLICIES if policy not in teacher.DIAGNOSTIC}
    actions['anchor', 'peer_RX'][0] = 1
    choices = teacher.assemble(actions, ce, peer_ce)
    p = teacher.POLICIES.index
    np.testing.assert_array_equal(choices[0, p('peer_direct')], [[1], [1]])
    np.testing.assert_array_equal(choices[1, p('peer_direct')], [[4], [4]])
    np.testing.assert_array_equal(choices[1, p('oracle')], [[3], [3]])
    np.testing.assert_array_equal(choices[0, p('peer_displaced')], [[0], [1]])
    masks = dict.fromkeys(teacher.nr.BUCKETS, np.ones((2, 1), dtype=bool))
    counts = np.ones((2, len(masks)), dtype=int)
    sums, _ = teacher.f.document_results(ce, choices, masks)
    rows = {(r['scope'], r['policy'], r['reference'], r['bucket']): r
            for r in teacher.paired_rows(np.stack((sums, sums)), counts, draws=16)}
    for ref, point in (('native', -1.), ('actual_RX', -1.), ('peer_displaced', -1.5), ('peer_direct', -.5)):
        row = rows['anchor', 'peer_RX', ref, 'tail']
        assert row['point'] == point and row['n'] == 2 and row['n_models_negative'] == 2
