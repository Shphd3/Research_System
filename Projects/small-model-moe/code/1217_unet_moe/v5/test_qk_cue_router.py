import numpy as np
import pytest
import torch

import qk_cue_router as router


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_fit_updates_transfer_and_temperature_with_replayable_draws():
    rng = np.random.default_rng(8)
    mark_count = len(router.FIT_MARKS)
    pi = np.broadcast_to([.4, .3, .2, .1], (router.PAIRS, router.ROUTES)).copy()
    hidden = rng.normal(size=(router.PAIRS, router.WIDTH))
    hidden /= np.linalg.norm(hidden, axis=-1, keepdims=True)
    count = np.zeros((mark_count, router.PAIRS), dtype=np.int64)
    count[:, :2] = [2, 8]
    total = np.zeros((router.C, mark_count, router.PAIRS, router.ROUTES))
    total[:, :, 0, 3] = 2
    total[:, :, 1, 3] = 8
    logp = np.broadcast_to([-5., -4., -3., -.1], (router.C, router.L, router.QUERIES, router.ROUTES))
    fields = dict(pi=pi, hidden=hidden, count=count, total=total, query_logp=logp,
                  query_ids=np.full((router.L, router.QUERIES), 3))
    batches = router.FitBatches([fields])
    options = dict(updates=5, trace_steps=(0, 5), batch_size=3)
    parameters, trace = router.fit_arm(batches, 'learned', **options)
    assert (parameters, trace) == router.fit_arm(batches, 'learned', **options)
    assert all(a != b for a, b in zip(parameters, trace[0]['effective'], strict=True))
    assert trace[-1]['batch_nll'] < trace[0]['batch_nll']
    hidden_off, _ = router.fit_arm(batches, 'learned_no_hidden', **options)
    role_off, _ = router.fit_arm(batches, 'learned_no_role', **options)
    assert hidden_off[2] == hidden_off[4] == role_off[3] == role_off[4] == 0.


def test_learned_transfer_is_equivariant_and_masks_self_and_padding():
    rng = torch.Generator().manual_seed(7)
    pi = torch.rand(5, 4, generator=rng, dtype=torch.float64).softmax(-1)
    hidden = torch.rand(5, 5, generator=rng, dtype=torch.float64)
    h, p = hidden @ hidden.T, pi @ pi.T
    local = torch.rand(5, 4, generator=rng, dtype=torch.float64)
    n = torch.tensor([1., 3., 1., 8., 2.], dtype=torch.float64)
    means = local / n[:, None]
    eligible = ~torch.eye(5, dtype=torch.bool)
    eligible[:, 2] = False
    params = torch.tensor([.5, -2., .7, 1.2, -.9, .5, 6.], dtype=torch.float64)

    def score(arm='learned', queries=torch.arange(5), sources=torch.arange(5), hidden=h, role=p):
        index = queries[:, None], sources
        return router.learned_scores(pi[queries], local[queries], hidden[index], role[index], n[sources],
                                     means[sources], eligible[index], params, arm)

    order = torch.tensor([4, 0, 2, 1, 3])
    torch.testing.assert_close(score(sources=order), score())
    torch.testing.assert_close(score(queries=order, sources=order), score()[order])
    torch.testing.assert_close(score(sources=torch.tensor([0, 1, 3, 4])), score())
    torch.testing.assert_close(score(sources=torch.empty(0, dtype=torch.long)), .5 * pi + local)
    torch.testing.assert_close(score('learned_no_hidden', hidden=10 * h), score('learned_no_hidden'))
    torch.testing.assert_close(score('learned_no_role', role=10 * p), score('learned_no_role'))
    assert not torch.allclose(score(hidden=10 * h), score())
    assert not torch.allclose(score(role=10 * p), score())


def test_fixed_routes_match_credit_and_eval_reads_only_support_before_scoring(monkeypatch):
    rng = np.random.default_rng(14)
    pi = rng.dirichlet(np.ones(router.ROUTES), size=router.PAIRS)
    features = {name: np.zeros((router.PAIRS, router.WIDTH)) for name in router.credit.FEATURES}
    for i, matrix in enumerate(features.values(), 1):
        matrix[:, :2] = np.cos(i), np.sin(i)
    count = np.zeros(router.SUPPORT_SHAPES['count'], dtype=np.int64)
    count[1:, :2] = [9, 2]
    total = np.zeros(router.SUPPORT_SHAPES['total'])
    total[:, 1:, 0, 1] = 9
    total[:, 1:, 1, 2] = 2
    fitted = {arm: [.5, -2., 0., 0., 0., .5, 6.] for arm in router.FITTED_ARMS}
    support = dict(pi=pi, count=count, total=total, **features)
    fixed = router.credit.Geometry(torch.from_numpy(pi), {key: torch.from_numpy(value) for key, value in features.items()})
    reference = router.credit.CreditState(router.PAIRS)
    reference.count = torch.from_numpy(count[-1])
    reference.total = torch.from_numpy(total[0, -1])
    expected = fixed.compile(reference)
    original = router.route_decisions
    decisions = []

    def score(fields, parameters):
        assert set(fields) == router.SCORE_SHAPES.keys() and not decisions
        picks = original(fields, parameters)
        decisions.append(picks)
        return picks

    class HeldCache(dict):
        def __getitem__(self, key):
            if key in router.OUTCOME_SHAPES:
                assert decisions
            assert key not in ('query_ids', 'query_logp')
            return super().__getitem__(key)

    monkeypatch.setattr(router, 'route_decisions', score)
    eval_n = np.zeros(router.OUTCOME_SHAPES['eval_n'], dtype=np.int64)
    eval_n[:, 0] = router.data.EVAL_ROWS
    correct = np.zeros(router.OUTCOME_SHAPES['correct'])
    correct[:, :, 0] = [1, 2, 3, 4]
    archive = HeldCache(support, correct=correct, nll_sum=correct * 2.5, eval_n=eval_n,
                        query_ids=None, query_logp=None)
    arrays, accounting = router.evaluate_cache(archive, fitted)
    for arm in router.FIXED_ARMS:
        picks = arrays['routes'][router.ARMS.index(arm)]
        np.testing.assert_array_equal(picks[0, -1], expected[arm].argmax(-1).numpy())
    for arm in router.ARMS:
        np.testing.assert_array_equal(arrays['routes'][router.ARMS.index(arm), 0, 0], pi.argmax(-1))
    assert arrays['routes'].dtype == np.uint8
    assert accounting['route_decisions'] == arrays['routes'].size
    assert arrays['routes'][router.ARMS.index('frequency'), 0, -1, 0] == 1
    assert arrays['routes'][router.ARMS.index('rare_prior'), 0, -1, 2] == 2
    assert np.array_equal(arrays['correct'][..., 0], 1 + arrays['routes'][..., 0])
    np.testing.assert_array_equal(arrays['nll_sum'], 2.5 * arrays['correct'])
    archive['query_logp'] = np.full(router.FIT_SHAPES['query_logp'], 99.)
    archive['query_ids'] = np.full(router.FIT_SHAPES['query_ids'], 99)
    decisions.clear()
    again, _ = router.evaluate_cache(archive, fitted)
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], again[key])


def test_gather_over_cues_and_aggregate_schedule_group_status():
    picks = np.array([[[[0, 1, 0], [1, 0, 1]], [[1, 1, 0], [0, 1, 1]]]], dtype=np.uint8)
    values = np.arange(24.).reshape(2, 2, 3, 2)
    counts = np.array([[1, 2, 3], [4, 5, 6]])
    result = router.gather_outcomes(picks, dict(correct=values, nll_sum=values * 3, eval_n=counts))
    expected = np.array([[[values[c, p, np.arange(3), picks[0, c, m]].sum() for p in range(2)]
                          for m in range(2)] for c in range(2)])
    np.testing.assert_array_equal(result['correct'][0], expected)
    np.testing.assert_array_equal(result['nll_sum'][0], 3 * expected)
    np.testing.assert_array_equal(result['n'], [6, 15])

    shape = len(router.ARMS), router.C, router.M, router.L
    correct = np.broadcast_to(np.arange(router.C)[None, :, None, None], shape)
    rows = list(router.summarize(correct, correct * 3, np.full(router.L, 768), 2))
    assert {row['mark'] for row in rows} == set(router.MARKS)
    for row in rows:
        if row['panel'] in ('stable', 'old_tail'):
            assert row['status'] == 'overall'
            indices = list(range(router.C))
        else:
            indices = [i for i, condition in enumerate(router.CONDITIONS)
                       if row['status'] == condition[1 + row['group']]]
            assert {router.CONDITIONS[i][0] for i in indices} == {False, True}
        assert row['correct'] == sum(indices) and row['n'] == 768 * len(indices)
        assert row['accuracy'] == sum(indices) / row['n']
        assert row['nll'] == 3 * sum(indices) / row['n']


def test_cli_modes():
    fit = router.parse_args(['fit', 'q50model', '--source', 'q50fit'])
    assert fit.mode == 'fit' and fit.source == 'q50fit'
    result = router.parse_args(['eval', 'q50scores', '--source', 'q50tune', '--fitted', 'q50model'])
    assert result.mode == 'eval' and result.workers == 2 and result.fitted == 'q50model'
