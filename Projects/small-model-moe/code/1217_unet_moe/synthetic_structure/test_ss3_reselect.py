from itertools import product

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from ss3_reselect import (ARM, Compact, candidate_coarse, choose_routes, components,
                          infer_name, losses_by_path, select_name, summarize, transition_matrix)


def frozen_model():
    torch.manual_seed(39)
    return Compact(ARM).double().eval().requires_grad_(False)


@torch.no_grad()
def test_candidates_and_selections_match_brute_force_routes():
    model = frozen_model()
    prefix = torch.randn(192, 96, dtype=torch.float64)
    names = torch.full((192,), 13, dtype=torch.long)
    y = torch.arange(192) % 16
    matrix = transition_matrix(model)
    first, soft, keep, _ = components(model, prefix, names)
    candidates = candidate_coarse(first, keep, matrix)
    losses = {}
    for a, b in product(range(4), repeat=2):
        prior = first[:, a]
        gate = keep[:, b, None]
        logits = (gate * prior + (1. - gate) * (prior @ matrix[b])).clamp_min(1e-10).log()
        torch.testing.assert_close(candidates[:, a, b], logits, atol=1e-12, rtol=1e-12)
        losses[a, b] = F.cross_entropy(logits, y, reduction='none')
    native, selected = select_name(model, matrix, prefix, names, y)
    assert native == tuple(soft[0].argmax(-1).tolist())
    a, b = native
    for key, n, pairs in [('select12', 12, losses), ('select192', 192, losses),
                           ('select_a12', 12, [(i, b) for i in range(4)]),
                           ('select_b12', 12, [(a, j) for j in range(4)])]:
        assert selected[key] == min(pairs, key=lambda pair: (float(losses[pair][:n].mean()), pair))


def test_first_exposure_and_full_exposures_can_disagree():
    loss = torch.full((192, 4, 4), 9.)
    loss[:12, 2, 1] = 0
    loss[12:, 0, 3] = 0
    loss[:12, 2, 0] = 2
    loss[:12, 1, 3] = 1
    loss[:12, 2, 3] = 4
    got = choose_routes(loss, (2, 3))
    assert got == dict(select12=(2, 1), select192=(0, 3), select_a12=(1, 3), select_b12=(2, 1))


def test_exact_ties_take_lowest_flat_id_within_allowed_pairs():
    got = choose_routes(torch.ones(192, 4, 4), (3, 2))
    assert got == dict(select12=(0, 0), select192=(0, 0), select_a12=(0, 2), select_b12=(3, 0))


@torch.no_grad()
def test_permuting_heldout_truth_only_changes_scoring():
    model = frozen_model()
    matrix = transition_matrix(model)
    demonstrations = torch.randn(192, 96, dtype=torch.float64)
    demo_names = torch.full((192,), 7, dtype=torch.long)
    demo_y = torch.arange(192) % 16
    prefix = torch.randn(20, 96, dtype=torch.float64)
    test_names = torch.full((20,), 7, dtype=torch.long)
    truth = torch.arange(20) % 16

    def score(y):
        routes = select_name(model, matrix, demonstrations, demo_names, demo_y)
        logits, _ = infer_name(model, matrix, prefix, test_names, routes)
        return routes, logits, losses_by_path(logits, y)

    routes, logits, original = score(truth)
    changed_routes, changed_logits, changed = score(truth.roll(1))
    assert routes == changed_routes
    torch.testing.assert_close(logits, changed_logits, rtol=0, atol=0)
    assert not torch.equal(original['select12', 'base'][1], changed['select12', 'base'][1])


def test_pool_siblings_then_weight_families_equally():
    rows = []
    n = {1: [1, 1, 1, 7], 2: [2, 2, 2, 2]}
    correct = {1: [0, 0, 0, 7], 2: [0, 0, 0, 0]}
    for family, sibling, method in product((1, 2), range(4), ('native_soft', 'native_hard', 'select12')):
        count = n[family][sibling]
        hits = correct[family][sibling] if method == 'select12' else 0
        rows.append(dict(family=family, sibling=sibling, group='change', stage='base', method=method,
                         n=count, correct=hits, nll_sum=float(2 * count - hits)))
    families, summary, paired = summarize(pd.DataFrame(rows))
    selected = families[families.method == 'select12']
    assert selected.n.tolist() == [10, 8]
    assert selected.accuracy.tolist() == [.7, 0.]
    result = summary[(summary.method == 'select12') & (summary.metric == 'accuracy')].iloc[0]
    assert result.n == 18 and result.estimate == pytest.approx(.35)
    assert (result.lo, result.hi) == pytest.approx((0., .7))
    for ref in ('native_soft', 'native_hard'):
        difference = paired[(paired.method == 'select12') & (paired.ref == ref) & (paired.metric == 'nll')].iloc[0]
        assert difference.estimate == pytest.approx(-.35)
        assert (difference.lo, difference.hi) == pytest.approx((-.7, 0.))
