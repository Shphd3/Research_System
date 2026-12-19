import numpy as np
import torch

import qk_cue_cache as cache
from test_qk_scope import digest, task


def test_reversal_and_exact_legacy_orientation_mapping(task):
    train_x, original, old_eval, offline, aliases = task
    x, observed, views, targets, historical, audit = cache.author_task(train_x, original, old_eval, offline, aliases, digest)
    assert observed.shape == (32, 128, 64) and targets.shape == (32, 10, 384)
    assert len(set(cache.CONDITIONS)) == 32
    assert [(row['concordant'], row['orientation'], cache.CONDITIONS[row['condition']]) for row in audit['legacy']] == [
        (concordant, orientation, (same, *statuses))
        for same in (False, True) for concordant in (False, True)
        for orientation, statuses in enumerate(cache.legacy_conditions(concordant))]
    ids = cache.data.pair_ids(x.numpy())
    primary = cache.CONDITIONS.index((False, 'primary', 'none'))
    witness = cache.CONDITIONS.index((False, 'witness', 'none'))
    both = cache.CONDITIONS.index((False, 'both', 'none'))
    none = cache.CONDITIONS.index((False, 'none', 'none'))
    changed = [np.flatnonzero(np.any(targets[c] != targets[none], axis=1)).tolist()
               for c in (primary, witness, both)]
    assert changed == [[0], [2], [0, 2, 4]]
    taught, rare, unseen = np.asarray(audit['cue_pairs'])[:, 0]
    assert ((ids == taught).sum(), (ids == rare).sum(), (ids == unseen).sum()) == (128, 16, 0)
    assert historical[unseen] == 0
    mask, _ = cache.s.noise_draw(offline)
    np.testing.assert_array_equal(observed[primary] != observed[witness], ~mask & np.isin(ids, [taught, rare]))
    rule = offline['rules'][0]
    assert np.array_equal(cache.data.table_keys(views['test', rule]), cache.data.table_keys(views['witness', rule]))
    np.testing.assert_array_equal(cache.condition_rules([2, 3])[cache.CONDITIONS.index((True, 'both', 'both'))],
                                  [[2, 2], [2, 2], [2, 2]])


def test_cached_reads_and_shared_counts_match_direct_sequential_credit(monkeypatch):
    words = torch.zeros((2, 3, 45), dtype=torch.long)
    cache.base.set_cues(words.numpy(), np.array([[0, 1, 0], [1, 0, 2]]))
    prior = torch.full((cache.PAIR_COUNT, cache.ROUTES), -.5)
    branches = torch.arange(3 * 4 * 16, dtype=torch.float32).reshape(3, 4, 16).sin()
    reads = []

    def read(model, batch):
        reads.append(batch.clone())
        return prior[cache.credit.pair_ids(batch)], branches

    monkeypatch.setattr(cache.profile, 'read_branches', read)
    y = np.array([[[0, 1, 2], [2, 3, 4]], [[2, 1, 0], [2, 1, 0]]])
    count, total = cache.accumulate(None, words, y, prior, marks=(0, 1, 2))
    assert len(reads) == 2
    torch.testing.assert_close(torch.stack(reads), words, atol=0, rtol=0)
    for c, answers in enumerate(y):
        state = cache.credit.CreditState(cache.PAIR_COUNT)
        for step, (batch, answer) in enumerate(zip(words, answers, strict=True), 1):
            state.update(cache.credit.pair_ids(batch), branches, torch.from_numpy(answer))
            np.testing.assert_array_equal(total[c, step], state.total.numpy())
            np.testing.assert_array_equal(count[step], state.count.numpy())
    assert not total[:, 0].any()
    np.testing.assert_array_equal(count[-1, :3], [3, 2, 1])


def test_route_sums_use_clean_hits_expected_noise_ce_and_noisy_query_labels():
    branches = torch.arange(3 * 4 * 16, dtype=torch.float32).reshape(3, 4, 16).sin()
    saved = branches.clone()
    ids = torch.tensor([4, 1, 4])
    clean = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.uint8)
    mask, redraw = cache.query_draw(27, (1, 2))
    noisy = np.where(mask[0], redraw[0], clean[:, :2])
    for c, target in enumerate(clean):
        y, used = cache.data.corrupt(target[None, :2], np.random.default_rng([27, cache.QUERY_SEED]))
        np.testing.assert_array_equal(used, mask)
        np.testing.assert_array_equal(y[0], noisy[c])
    correct, nll, counts, query_ids, query_logp = cache.panel_statistics(ids, branches, clean, noisy, 2)
    logp = branches.double().log_softmax(-1).numpy()
    for c, target in enumerate(clean):
        for r in range(4):
            for pair in (1, 4):
                rows = np.flatnonzero(ids.numpy() == pair)
                hit = (logp[rows, r].argmax(-1) == target[rows]).sum()
                noisy_ce = -(1 - cache.data.NOISE) * logp[rows, r, target[rows]].sum() - cache.data.NOISE * logp[rows, r].mean(-1).sum()
                assert correct[c, pair, r] == hit
                np.testing.assert_allclose(nll[c, pair, r], noisy_ce, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(counts[[1, 4]], [1, 2])
    np.testing.assert_array_equal(query_ids, [4, 1])
    expected = torch.stack([cache.base.answer_log_likelihoods(branches[:2], torch.from_numpy(y).long()) for y in noisy])
    np.testing.assert_array_equal(query_logp, expected.numpy())
    alternate = (noisy + 1) % cache.data.COLORS
    changed = cache.panel_statistics(ids, branches, clean, alternate, 2)
    for first, second in zip((correct, nll, counts, query_ids), changed[:4], strict=True):
        np.testing.assert_array_equal(first, second)
    assert not np.array_equal(query_logp, changed[-1])
    torch.testing.assert_close(branches, saved, atol=0, rtol=0)
