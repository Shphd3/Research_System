import numpy as np
import torch

import ffn_compact as c


def example():
    words = np.array([[8, 7, 8, 7, 6, 7, 8, 7]], dtype=np.uint16)
    ranks = np.tile(np.array([0, 1, 2, 3], dtype=np.uint8), (*words.shape, 1))
    ranks[0, 3] = [0, 1, 3, 2]
    ranks[0, 5] = [0, 1, 3, 2]
    x = torch.ones(*words.shape, 2, dtype=torch.float64)
    h = x.clone()
    h[:, 5] = -1.
    gains = np.zeros((len(c.SIGNALS), *words.shape, 2))
    gains[:, 0, 1] = [4., 0.]
    gains[:, 0, 3] = [3., 3.]
    gains[:, 0, 5] = [-2., 0.]
    return words, ranks, (x, h), gains


def test_suffix_recent_cosine_and_dynamic_rank_ties():
    words, ranks, features, gains = example()
    record = c.decisions(words, ranks, features, gains)
    np.testing.assert_array_equal(record['donors'][:, 0, 7], [3, 5, 5, 3])
    np.testing.assert_array_equal(record['support'][0, [1, 3, 5, 7]], [0, 1, 2, 3])
    np.testing.assert_array_equal(record['donors'][:, 0, 1], -np.ones(4))
    assert not record['recommended'][:, 0, 1].any()
    assert not record['confidence'][:, 0, 1].any()
    for signal in c.SIGNALS:
        suffix = c.threshold_record(record, 'suffix_' + signal)
        recent = c.threshold_record(record, 'recent_' + signal)
        assert suffix['recommended'][0, 3] == 2
        assert suffix['recommended'][0, 7] == 2 and suffix['confidence'][0, 7] == 3.
        assert recent['recommended'][0, 7] == 0 and recent['confidence'][0, 7] == 0.
    ranks[0, 5, :2] = [1, 0]
    updated = c.decisions(words, ranks, features, gains)
    np.testing.assert_array_equal(updated['donors'][:, 0, 7], [3, 3, 3, 3])
    tied_words = np.array([[1, 7, 2, 7, 3, 7]], dtype=np.uint16)
    ranks[0, 5] = [0, 1, 3, 2]
    tied = c.decisions(tied_words, ranks[:, :6], tuple(x[:, :6] for x in features), gains[:, :, :6])
    assert tied['donors'][0, 0, 5] == 3


def test_prefix_mutations_and_empty_tuning():
    words, ranks, features, gains = example()
    record = c.decisions(words, ranks, features, gains)
    for stop in range(1, words.shape[1] + 1):
        c.audit_prefix(words, ranks, features, gains, record, stop)
    no_support = c.decisions(np.arange(words.size).reshape(words.shape), ranks, features, gains)
    assert (no_support['donors'] == -1).all()
    threshold, rows = c.history.tune_threshold(c.threshold_record(no_support, c.PRIMARY), np.ones((*words.shape, 3)))
    assert threshold is None and rows[0]['selected'] and rows[0]['status'] == 'no_support'
    assert not c.history.apply_threshold(c.threshold_record(no_support, c.PRIMARY), threshold).any()


def test_gain_identities_and_targets_visible_only_after_donor():
    rng = torch.Generator().manual_seed(14)
    weight = torch.randn(11, 5, dtype=torch.float64, generator=rng)
    states = torch.randn(2, 5, 3, 5, dtype=torch.float64, generator=rng)
    targets = torch.randint(11, (2, 5), generator=rng)
    delta = states[..., 1:, :] - states[..., :1, :]
    logits = states @ weight.T
    logit_delta = logits[..., 1:, :] - logits[..., :1, :]
    rows, delta, target = c.target_terms(weight, targets, delta)
    expected_target = logit_delta.gather(-1, targets[..., None, None].expand(-1, -1, 2, 1)).squeeze(-1)
    torch.testing.assert_close(target, expected_target, atol=1e-12, rtol=0)
    torch.testing.assert_close(c.centered_gain(rows, delta, weight.mean(0)), expected_target - logit_delta.mean(-1),
                               atol=1e-12, rtol=0)
    native = logits[..., 0, :]
    actual = c.gradient_gain(rows, delta, native, weight)
    step = 1e-5
    derivative = (torch.logsumexp(native.unsqueeze(-2) + step * logit_delta, -1)
                  - torch.logsumexp(native.unsqueeze(-2) - step * logit_delta, -1)) / (2 * step)
    torch.testing.assert_close(actual, expected_target - derivative, atol=1e-9, rtol=0)
    ce = -logits.log_softmax(-1).gather(-1, targets[..., None, None].expand(-1, -1, 3, 1)).squeeze(-1)
    expected_exact = expected_target - (logits[..., 1:, :].logsumexp(-1) - native.logsumexp(-1).unsqueeze(-1))
    np.testing.assert_allclose(c.exact_gain(ce.numpy()), expected_exact.numpy(), atol=1e-12, rtol=0)
    words = np.ones(targets.shape, dtype=np.uint16)
    ranks = np.tile(np.arange(4, dtype=np.uint8), (*words.shape, 1))
    features = (states[..., 0, :], states[..., 0, :])
    initial = np.stack((target.numpy(), c.centered_gain(rows, delta, weight.mean(0)).numpy(),
                        actual.numpy(), c.exact_gain(ce.numpy())))
    first = c.decisions(words, ranks, features, initial)
    for stop in range(1, words.shape[1] + 1):
        y = targets.clone()
        y[:, stop - 1:] = (y[:, stop - 1:] + 1) % len(weight)
        new_rows, _, new_target = c.target_terms(weight, y, delta)
        new_ce = -logits.log_softmax(-1).gather(-1, y[..., None, None].expand(-1, -1, 3, 1)).squeeze(-1)
        changed = np.stack((new_target.numpy(), c.centered_gain(new_rows, delta, weight.mean(0)).numpy(),
                            c.gradient_gain(new_rows, delta, native, weight).numpy(), c.exact_gain(new_ce.numpy())))
        other = c.decisions(words, ranks, features, changed)
        for key, value in first.items():
            np.testing.assert_array_equal(value[..., :stop], other[key][..., :stop])


def test_controls_and_summary_recount_across_documents_and_models():
    nll = np.array([[[3., 1., 7.], [2., 5., 1.], [4., 6., 3.]],
                    [[7., 4., 9.], [1., 3., 5.], [2., 0., 3.]]])
    values = np.stack((nll, nll / 4, nll * .75, nll < 2), axis=-1)
    primary = np.array([[1, 2, 0], [2, 0, 0]], dtype=np.uint8)
    actions = {policy: np.zeros_like(primary) for policy in c.POLICIES}
    actions[c.PRIMARY] = primary
    actions.update(c.fixed_controls(primary))
    masks = {bucket: np.ones(primary.shape, dtype=bool) for bucket in c.nr.BUCKETS}
    masks['common'] = np.array([[True, False, False], [True, False, True]])
    masks['tail'] = ~masks['common']
    masks['tail_first'] = np.array([[False, True, False], [False, True, False]])
    masks['tail_seen'] = masks['tail'] & ~masks['tail_first']
    for key in ('tail_linked', 'tail_separate'):
        masks[key] = np.zeros_like(masks['all'])
    counts = np.stack([masks[bucket].sum(-1) for bucket in c.nr.BUCKETS], axis=-1)
    sums, placement = c.score_documents(values, masks, actions)
    # Use a second model with a different NLL scale so pooling cannot reuse one model's total.
    other, other_placement = c.score_documents(2 * values, masks, actions)
    rows = {(row['policy'], row['bucket']): row for row in
            c.summary_rows({}, sums + other, placement + other_placement, counts, 2)}
    expected = {'native': (19., 0, 0.), c.PRIMARY: (18., 3, 1.),
                c.CONTROLS[0]: (17., 3, 1.), c.CONTROLS[1]: (23., 3, 2.), c.CONTROLS[2]: (20.5, 3, 1.5)}
    for policy, (loss, switches, hurt) in expected.items():
        row = rows[policy, 'all']
        assert (row['n'], row['nll_sum'], row['switched'], row['hurt']) == (12, 3 * loss, 2 * switches, 2 * hurt)
        assert row['within_nll_sum'] == 3 * .75 * loss
    assert rows[c.PRIMARY, 'tail_first']['n'] == 4
    assert rows[c.PRIMARY, 'tail_seen']['n'] == 2
    assert rows[c.PRIMARY, 'tail']['n'] == rows[c.PRIMARY, 'common']['n'] == 6
    assert rows[c.PRIMARY, 'tail_linked']['nll'] is None
    paired = {(row['policy'], row['reference'], row['metric'], row['bucket']): row
              for row in c.paired_rows(np.stack((sums, other)), counts, draws=16)}
    for policy in c.CONTROLS:
        for ref in ('native', c.PRIMARY):
            contrast = paired[policy, ref, 'within_nll', 'all']
            assert contrast['n'] == 12
            np.testing.assert_allclose(contrast['point'], rows[policy, 'all']['within_nll'] - rows[ref, 'all']['within_nll'])
