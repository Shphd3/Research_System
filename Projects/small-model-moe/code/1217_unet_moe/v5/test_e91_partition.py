import numpy as np
import pytest
import torch

import e91_partition as partition
from e76_focus import FocusQK


def test_prefix_masks_include_adjacent_self_and_deduplicate_successors():
    row = torch.tensor([[2, 2, 3, 2, 3, 2, 4, 2, 5]])
    t = torch.arange(row.shape[1])
    full = partition.prefix_masks(row.expand(len(t), -1), t, 7)
    seen, linked, prior, left = full
    assert not linked[0].any() and linked[1, 2] and not linked[1, 3]
    assert linked[7].nonzero().flatten().tolist() == [2, 3, 4]
    assert prior.tolist() == [0, 1, 0, 2, 1, 3, 0, 4, 0]
    assert left.tolist() == [False, False, False, False, True, True, False, False, False]
    for i in range(len(t)):
        short = partition.prefix_masks(row[:, :i + 1], t[i:i + 1], 7)
        for actual, expected in zip(short, full, strict=True):
            torch.testing.assert_close(actual[0], expected[i], atol=0, rtol=0)
    assert not seen[7, 5]


def test_components_against_independent_probability_products_and_official_masks(monkeypatch):
    monkeypatch.setattr(partition, 'CHUNK', 3)
    words = torch.tensor([[2, 2, 3, 2, 3, 2, 4, 2, 5, 0], [0, 1, 2, 1, 2, 0, 1, 3, 4, 2]])
    x, y = words[:, :-1], words[:, 1:]
    groups = np.array([0, 1, 2, 2, 3, 2, 0])
    common = torch.as_tensor(groups <= 1)
    logits = torch.sin(torch.arange(x.numel() * len(groups), dtype=torch.float32)).reshape(*x.shape, -1)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual, sites = partition.decompose(logits, x, y, common)
    expected = np.empty((*x.shape, 5))
    for d, row in enumerate(x.tolist()):
        for t, current in enumerate(row):
            gold = int(y[d, t])
            p = logits[d, t].double().softmax(-1).numpy()
            visible = set(row[:t + 1])
            links = {row[i + 1] for i in range(t) if row[i] == current}
            frequency = {i for i in range(len(groups)) if (groups[i] <= 1) == (groups[gold] <= 1)}
            c = frequency & links
            b = (frequency & visible) - c
            a = frequency - visible
            match = c if gold in c else a | b
            choice = next(item for item in (a, b, c) if gold in item)
            masses = [p[list(item)].sum() for item in (frequency, match, choice)]
            f, m, s = masses
            expected[d, t] = -np.log([p[gold], f, m / f, s / m, p[gold] / s])
            assert sites['successor_types'][d, t] == len(links)
    np.testing.assert_allclose(actual.numpy(), expected, atol=1e-6, rtol=0.)
    assert partition.verify_terms(actual.numpy()) < 1e-6
    bins = partition.trainer.data.test_masks(words.numpy(), groups, batch=2)
    metadata = {key: value.numpy() for key, value in sites.items()}
    partition.verify_buckets(metadata, common[y].numpy(), bins)
    assert all(bins[name].any() for name in ('tail_first', 'tail_separate', 'tail_linked'))
    bad = {**bins, 'tail_linked': ~bins['tail_linked']}
    with pytest.raises(AssertionError, match='tail_linked'):
        partition.verify_buckets(metadata, common[y].numpy(), bad)


def test_empty_c_and_b_keep_finite_losses_at_extreme_scores():
    x, y = torch.tensor([[0]]), torch.tensor([[1]])
    common = torch.tensor([True, False, False])
    logits = torch.tensor([[[1000., -1000., -1000.]]])
    actual, sites = partition.decompose(logits, x, y, common)
    log_two = np.log(2.)
    expected = torch.tensor([2000., 2000. - log_two, 0., 0., log_two], dtype=torch.float64)
    ce, frequency, transition, status, word = actual[0, 0]
    torch.testing.assert_close(actual[0, 0], expected, atol=1e-12, rtol=0.)
    torch.testing.assert_close(frequency + transition + status + word, ce, atol=1e-12, rtol=0.)
    assert sites['regime'].item() == 0 and sites['successor_types'].item() == 0
    partition.verify_terms(actual.numpy())


@pytest.mark.parametrize('policy', ('noq', 'nok', 'off'))
def test_projection_disables_only_requested_side_and_restores_on_failure(policy):
    z = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 8
    mass = torch.full(z.shape[:2], .7)
    cue = torch.full_like(mass, .3)
    focus = FocusQK(z, 4, 2, dict(head=1, scale=.125, gate='query', gain=3)).eval()
    with torch.no_grad():
        focus.projection.weight.copy_(torch.arange(1, 33).reshape(8, 4) / 32)
        focus.w.fill_(.2)
        native = (z + 1, z - 1)
        factual = focus(z, *native, mass, cue)
        before = focus.projection.weight.clone()
        assert all(not torch.equal(a, b) for a, b in zip(factual, native, strict=True))
        with pytest.raises(RuntimeError, match='fixture'):
            with partition.disable_projection(focus.projection, policy) as calls:
                result = focus(z, *native, mass, cue)
                assert len(calls) == 1
                expected = (native[0] if policy in ('noq', 'off') else factual[0],
                            native[1] if policy in ('nok', 'off') else factual[1])
                for actual, control in zip(result, expected, strict=True):
                    torch.testing.assert_close(actual, control, rtol=0., atol=0.)
                raise RuntimeError('fixture')
        torch.testing.assert_close(focus.projection.weight, before, rtol=0., atol=0.)
        for actual, control in zip(focus(z, *native, mass, cue), factual, strict=True):
            torch.testing.assert_close(actual, control, rtol=0., atol=0.)


def test_bucket_history_means_and_document_denominator():
    counts = np.array([[0, 1, 2], [0, 2, 3]])
    left = np.array([[False, True, True], [False, True, False]])
    tail = np.array([[False, True, True], [False, True, False]])
    masks = dict(all=np.ones_like(tail), common=~tail, tail=tail,
                 tail_first=tail & (counts == 1), tail_separate=tail & (counts >= 2),
                 tail_linked=np.zeros_like(tail))
    values = np.repeat(np.arange(6).reshape(2, 3, 1), 5, axis=-1)
    rows = {(r['bucket'], r['prior_x_count'], r['left_match']): r
            for r in partition.metric_rows('fixture', 'factual', values, dict(prior_x_count=counts, left_hit=left), masks)}
    b = rows['B', '2+', 'left_hit']
    assert (b['n'], b['n_documents'], b['ce']) == (2, 2, 3.)
    empty = rows['C', 'all', 'all']
    assert empty['n'] == empty['n_documents'] == 0 and empty['ce'] is None
