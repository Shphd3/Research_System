import numpy as np
import pytest
import torch

import ffn_direction as d


def test_direction_cost_identity_matches_distribution_arithmetic():
    candidates = np.array([[.5, .3, .2], [.7, .2, .1], [.1, .6, .3]])
    peer = np.array([.65, .1, .25])
    own = candidates[0]
    logp = np.log(candidates)
    u, h, c = d.components((-logp @ peer)[None, None], (-logp @ own)[None, None])
    delta = logp[1:] - logp[0]
    np.testing.assert_allclose(c[0, 0], (-delta * own).sum(-1), atol=1e-14)
    np.testing.assert_allclose(h[0, 0], (delta * (peer - own)).sum(-1), atol=1e-14)
    np.testing.assert_allclose(u[0, 0], (delta * peer).sum(-1), atol=1e-14)
    assert (c > 0).all() and not np.allclose(h, u)
    own_ce = np.array([[[.5, .5 - d.teacher.SELF_ATOL / 2, .7]]])
    assert d.components(own_ce, own_ce)[2][0, 0, 0] < 0
    own_ce[..., 1] -= d.teacher.SELF_ATOL
    with pytest.raises(AssertionError, match='Self KL'):
        d.components(own_ce, own_ce)


def test_visible_rank_mass_and_component_probes():
    scores = np.array([[[0., -2., 0., -3.], [3., 7., -1., -10.]]])
    ranks = np.array([[[2, 0, 1, 3], [1, 3, 0, 2]]])
    np.testing.assert_array_equal(d.runner_up_mass(scores, ranks).ravel(), [.5, .02])
    raw = torch.tensor([[[4., 2., -1., 4.]]], dtype=torch.float64)
    h, raw_c, c = d.batch_components(raw, torch.tensor([[.5]]), 'split')
    assert h.flatten().tolist() == [2., 1.]
    assert raw_c.flatten().tolist() == [-.25, 1.] and c.flatten().tolist() == [0., 1.]
    exact = (torch.tensor([[.1, .2]], dtype=h.dtype), torch.tensor([[-.00001, .1]], dtype=h.dtype))
    for policy, expected in (('split_RX', h - c), ('cost_only', -c), ('direction_only', h),
                             ('exact_C', h - exact[1]), ('exact_H', exact[0] - c)):
        torch.testing.assert_close(d.gains(policy, h, c, exact), expected)
    assert d.f.choose(d.f.advantages(d.gains('cost_only', h, c, exact)), d.SIZE).item() == 0


def test_cpu_fit_recovers_direction_and_cost_and_uses_realized_tune(monkeypatch):
    monkeypatch.setattr(d.route, 'BATCH', 1)
    x = torch.tensor([[-2.], [-1.], [1.], [2.], [3.], [-3.], [4.], [-4.]], dtype=torch.float64)
    seen = []

    def read(part):
        seen.append(part.start)
        return x[part].clone()

    h = np.stack((x[:4, 0].numpy(), -x[:4, 0].numpy()), axis=-1)
    labels = np.concatenate((2 * h, np.ones_like(h)), axis=-1)[:, None, :]
    fit = d.fit_heads(read, 1, labels, slice(0, 4), 'cpu')
    assert set(seen) == set(range(4))
    policies = ('split_RX', 'exact_C', 'exact_H')
    mass = np.full((2, 1, 1), .5)
    ce = np.array([[[10., 8., 11.]], [[10., 11., 8.]]])
    exact = (np.array([[[2., -1.]], [[-1., 2.]]]), np.full((2, 1, 2), .25))
    seen.clear()
    nll = d.evaluate_bank(read, fit, slice(4, 6), mass, 'split', policies, tune_ce=ce, exact=exact)
    assert seen == [4, 5]
    selected = {name: int(loss.argmin()) for name, loss in nll.items()}
    assert selected == dict.fromkeys(policies, 0)
    assert all(loss[0] == 8. for loss in nll.values())
    seen.clear()
    chosen, predictions = d.evaluate_bank(read, fit, slice(6, 8), mass, 'split', policies, selected=selected, exact=exact)
    assert seen == [6, 7]
    np.testing.assert_array_equal(chosen['split_RX'], [[1], [2]])
    np.testing.assert_allclose(predictions['predicted_C'], .25)
    np.testing.assert_allclose(predictions['predicted_H'][:, 0], [[4, -4], [-4, 4]], atol=.001)
    np.testing.assert_array_equal(d.f.displace(chosen['split_RX']), [[2], [1]])


def test_archive_alignment_checks_coordinates_rank_ce_donor_and_scope(monkeypatch):
    monkeypatch.setattr(d, 'SPLITS', {'fit': slice(0, 2), 'test': slice(2, 4)})
    monkeypatch.setattr(d.teacher.o, 'BATCH', 2)
    ce = np.full((4, 1, 6), 10., dtype=np.float32)
    ce[:, 0, 1] = 8.
    docs = dict(line=np.arange(10, 14), index=np.arange(4) + 200)
    source = dict(docs=docs, split_hashes={'fit': 'sealed_fit'})
    archive = dict(line=docs['line'][:2], index=docs['index'][:2], rank_ce=ce[:2], split='fit',
                   split_sha256='sealed_fit', rank_pairs=d.f.PAIRS, moved_donor_line=[11, 10],
                   **{key: ce[:2].astype(np.float64) for key in ('peer', 'self', 'moved')})
    assert d.aligned_split(archive, 'fit', source, ce)['moved'].shape == (2, 1, 3)
    for key, changed in (('rank_ce', ce[:2] + .25), ('line', [10, 12]), ('index', [200, 202]),
                         ('split_sha256', 'other'), ('moved_donor_line', [10, 11])):
        with pytest.raises(AssertionError, match=key if key != 'moved_donor_line' else 'Arrays are not equal'):
            d.aligned_split(dict(archive, **{key: changed}), 'fit', source, ce)
    packed = np.zeros((2, len(d.teacher.POLICIES), 2, 1), dtype=np.uint8)
    for policy in ('oracle', 'peer_direct'):
        packed[0, d.teacher.POLICIES.index(policy)] = 1
    test_archive = dict(scopes=tuple(d.f.SCOPES), policies=d.teacher.POLICIES, rank_pairs=d.f.PAIRS,
                        line=docs['line'][2:], index=docs['index'][2:], donor=[1, 0], actions=packed)
    test_ce = ce[2:]
    peer = test_ce[..., :d.SIZE].astype(np.float64)
    choice = d.archived_actions(test_archive, docs, test_ce, peer)
    np.testing.assert_array_equal(choice['peer_direct'], [[1], [1]])
    packed[0, d.teacher.POLICIES.index('peer_RX'), 0, 0] = 3
    with pytest.raises(AssertionError):
        d.archived_actions(test_archive, docs, test_ce, peer)


def test_paired_comparisons_use_the_same_documents_and_realized_loss():
    ce = np.array([[[10., 7., 12.]], [[10., 11., 9.]]])
    choices = np.zeros((len(d.POLICIES), 2, 1), dtype=np.uint8)
    choices[d.POLICIES.index('split_RX'), 0] = 1
    choices[d.POLICIES.index('peer_RX'), 1] = 1
    masks = dict.fromkeys(d.nr.BUCKETS, np.ones((2, 1), dtype=bool))
    sums, _ = d.f.document_results(ce, choices, masks)
    counts = np.ones((2, len(d.nr.BUCKETS)), dtype=np.int64)
    rows = {(r['policy'], r['reference'], r['bucket']): r for r in
            d.paired_rows(np.stack([sums, sums]), counts, draws=16)}
    assert rows['split_RX', 'native', 'tail']['point'] == -1.5
    row = rows['split_RX', 'peer_RX', 'tail']
    assert (row['point'], row['n_models_negative'], row['n']) == (-2., 2, 2)
