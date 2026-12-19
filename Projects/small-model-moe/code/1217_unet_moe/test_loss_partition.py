import numpy as np
import pytest
import torch

from loss_partition import (AGREEMENT_BUCKETS, BOOT_SEED, BUCKETS, DRAWS, MODELS, SEEDS,
                            document_sums, interval_rows, partition, replay_agreement,
                            verify_counts, verify_partition)


@pytest.fixture
def stable():
    # Low IDs 1–4. Document 1 repeats y at distance 16, document 2 at 17.
    rows = torch.tensor([
        [1, 1, 0, 1, 3, 1, 3, 2, 2, 0, 1, 3, 1, 2, 3, 0, 4, 4],
        [1, 2] + [0] * 14 + [1, 4],
        [1, 2] + [0] * 15 + [1],
    ])
    low = torch.tensor([False, True, True, True, True, False])
    generator = torch.Generator().manual_seed(25)
    logits = torch.randn(3, 17, 6, generator=generator, dtype=torch.float64)
    logits[0, 0] = torch.tensor([10000., -10000., 800., -500., 20., 400.], dtype=torch.float64)
    logits[0, 4] = torch.tensor([4., 3., -2., 3., 1., 0.], dtype=torch.float64)
    return rows, low, logits


def reference(rows, low, logits):
    rare = set(low.nonzero(as_tuple=True)[0].tolist())
    scores, seen_masks, target_scores = [], {bucket: [] for bucket in BUCKETS}, []
    for words, matrix in zip(rows.tolist(), logits, strict=True):
        current = {bucket: [] for bucket in BUCKETS}
        for t, raw in enumerate(matrix):
            y = words[t + 1]
            prefix = words[:t + 1]
            old = set(prefix) & rare
            repeats = y in old
            multi = repeats and len(old) > 1
            hard = multi and next(word for word in reversed(prefix) if word in rare) != y
            memberships = (y in rare and not repeats, repeats, repeats and len(old) == 1,
                           multi, hard, hard and y not in prefix[-16:])
            for bucket, member in zip(BUCKETS, memberships, strict=True):
                current[bucket].append(member)
            if y in rare:
                allowed = old if repeats else rare - old
                z = raw.logsumexp(0)
                z_l = raw[sorted(rare)].logsumexp(0)
                selected = raw[sorted(allowed)]
                z_u = selected.logsumexp(0)
                rank_one = bool(raw[y] >= selected.max())
                scores.append(torch.stack((z - z_l, z_l - z_u, z_u - raw[y])))
                target_scores.append((rank_one, rank_one and (selected == raw[y]).sum().item() > 1))
        for name, mask in current.items():
            seen_masks[name].append(mask)
    return (torch.stack(scores).T, {key: torch.tensor(mask) for key, mask in seen_masks.items()},
            torch.tensor(target_scores).T)


def test_stable_partition_against_independent_prefix_sets(stable):
    rows, low, logits = stable
    got = partition(logits, rows, low)
    parts, masks, ranks = reference(rows, low, logits)
    for bucket in BUCKETS:
        torch.testing.assert_close(got['panels'][bucket], masks[bucket])
    torch.testing.assert_close(got['parts'], parts, rtol=0, atol=2e-12)
    torch.testing.assert_close(torch.stack((got['top1'], got['tied'])), ranks)
    error = verify_partition(got)
    assert error.max().item() < 2e-12
    assert got['panels']['single'][0, 0] and got['panels']['single'][0, 2]
    assert got['panels']['tail_first'][0, 3] and got['panels']['multi'][0, 4]
    assert got['panels']['hard'][0, 4]
    assert got['tied'][(got['doc'] == 0) & (got['position'] == 4)].item()
    assert got['panels']['hard'][1, 15] and not got['panels']['far_hard'][1, 15]
    assert got['panels']['far_hard'][2, 16]
    sums, counts = document_sums(got)
    for bucket, name in enumerate(BUCKETS):
        mask = masks[name]
        np.testing.assert_array_equal(counts[bucket], mask.sum(1).numpy())
        for doc in range(len(rows)):
            use = (got['doc'] == doc) & mask[got['doc'], got['position']]
            expected = torch.cat((parts[:, use].sum(1), got['nll'][doc, mask[doc]].sum().view(1),
                                  ranks[:, use].sum(1))).numpy()
            np.testing.assert_allclose(sums[:, bucket, doc], expected, atol=2e-12, rtol=2e-15)


def test_forged_scores_and_moved_denominators_fail(stable):
    rows, low, logits = stable
    got = partition(logits, rows, low)
    _, counts = document_sums(got)
    got['parts'][0, 0] += .1
    with pytest.raises(AssertionError, match='decomposition differs'):
        verify_partition(got)
    altered = counts.copy()
    altered[0, 0] -= 1
    altered[0, 1] += 1
    assert altered[0].sum() == counts[0].sum()
    with pytest.raises(AssertionError, match='document denominators differ'):
        verify_counts(altered, counts)


def test_remote_mismatch_is_retained_and_flagged():
    saved = np.ones((2, 2), dtype=np.float32)
    local = saved.copy()
    local[0, 0] += .005
    remote_pred = np.zeros((2, 2), dtype=np.uint16)
    local_pred = remote_pred.copy()
    local_pred[0, 0] = 3
    panels = {name: np.ones_like(saved, dtype=bool) for name in AGREEMENT_BUCKETS}
    panels['tail_first'][0, 0] = False
    report = {row['bucket']: row for row in replay_agreement(local, local_pred, saved, remote_pred, panels)}
    assert report['all']['verification_failed']
    assert report['all']['pred_disagreement_rate'] == .25
    assert report['all']['max_abs_error'] == pytest.approx(float(local[0, 0] - saved[0, 0]))
    assert report['all']['n'] == 4 and report['tail_first']['n'] == 3
    assert not report['tail_first']['verification_failed']


def test_intervals_restore_absolute_scale_with_centered_bootstrap():
    counts = np.array([[2, 5]])
    rates = np.array([9.0, 4.0, 6.0])
    values = np.broadcast_to(rates[:, None, None, None, None] * counts, (3, len(SEEDS), 1, 1, 2))
    calls = []

    def centered_boot(sums, n, *, k, seed, device):
        calls.append((k, seed, device))
        np.testing.assert_array_equal(n, counts)
        np.testing.assert_array_equal(sums[:3], values[:, :, None])
        np.testing.assert_array_equal(sums[3:], np.zeros_like(values[:1, :, None]))
        centered = sums - sums[0, 0, 0]
        samples = []
        for documents in ([0, 0], [0, 1], [1, 1]):
            numerator = centered[:, 0][..., documents].sum(-1)
            samples.append(numerator / n[:, documents].sum(-1))
        return np.stack(samples, axis=-1).astype(np.float32)

    absolute, paired = interval_rows(values, counts, ('nll',), ('all',), centered_boot)
    assert calls == [(DRAWS, BOOT_SEED, 'cpu')]
    assert [row['model'] for row in absolute] == list(MODELS)
    assert [(row['plus'], row['minus']) for row in paired] == [(MODELS[0], model) for model in MODELS[1:]]
    for row, expected in zip(absolute + paired, [9., 4., 6., 5., 3.], strict=True):
        assert row['n'] == 7
        for key in ('estimate', 'lo95', 'hi95', 'lo97_5', 'hi97_5', *(f'seed_{seed}' for seed in SEEDS)):
            assert row[key] == expected


def test_real_bootstrap_preserves_constant_absolute_and_paired_rates():
    import universal  # Establish the cross-project import paths before real_results.
    from real_results import boot

    counts = np.array([[2, 5, 3]], dtype=np.int64)
    rates = np.array([7., 2., 12.])
    values = np.broadcast_to(rates[:, None, None, None, None] * counts,
                             (len(MODELS), len(SEEDS), 1, 1, counts.shape[-1])).copy()
    absolute, paired = interval_rows(values, counts, ('nll',), ('all',), boot)
    assert [row['model'] for row in absolute] == list(MODELS)
    assert [(row['plus'], row['minus']) for row in paired] == [(MODELS[0], model) for model in MODELS[1:]]
    for rows, expected in ((absolute, [7., 2., 12.]), (paired, [5., -5.])):
        for row, rate in zip(rows, expected, strict=True):
            assert row['n'] == 10
            for key in ('estimate', 'lo95', 'hi95', 'lo97_5', 'hi97_5'):
                assert row[key] == pytest.approx(rate, rel=0, abs=2e-6)


def test_all_high_frequency_batch_has_no_partition_candidates():
    rows = torch.tensor([[0, 1, 0, 2], [2, 2, 1, 0]])
    low = torch.zeros(3, dtype=torch.bool)
    logits = torch.arange(18, dtype=torch.float64).reshape(2, 3, 3) / 4
    got = partition(logits, rows, low)
    torch.testing.assert_close(got['nll'], logits.logsumexp(-1) - logits.gather(2, rows[:, 1:, None]).squeeze(-1))
    torch.testing.assert_close(got['pred'], logits.argmax(-1))
    assert got['parts'].shape == (3, 0)
    assert got['top1'].numel() == got['tied'].numel() == 0
    assert verify_partition(got).numel() == 0
    sums, counts = document_sums(got)
    np.testing.assert_array_equal(sums, np.zeros((sums.shape[0], len(BUCKETS), len(rows))))
    np.testing.assert_array_equal(counts, np.zeros((len(BUCKETS), len(rows)), dtype=np.int64))
