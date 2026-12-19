import numpy as np
import pytest

import transfer_compare as compare


def test_exact_pairing_uses_lm_and_document_identity():
    counts = np.array([[1, 0], [3, 2]])
    index = np.array([(4, 10), (4, 11)], dtype=[('shard', '<i4'), ('line', '<i8')])
    docs = dict(counts=counts, index=index, line=np.array([10, 11]))
    reference = {lm: dict(identity=dict(model=lm, config={'seed': 7}), documents=docs, native=counts * i)
                 for i, lm in enumerate(('a', 'b', 'c', 'd'), 1)}
    reversed_order = dict(reversed(list(reference.items())))
    compare.pair_runs(reference, reversed_order)
    for field, value in (('index', index[::-1]), ('counts', counts[::-1]), ('line', docs['line'][::-1])):
        bad = dict(reference['a'], documents=dict(docs, **{field: value}))
        with pytest.raises(AssertionError):
            compare.pair_runs(reference, dict(reversed_order, a=bad))
    with pytest.raises(AssertionError):
        compare.pair_runs(reference, dict(reversed_order, a=reference['b']))
    with pytest.raises(AssertionError):
        compare.pair_runs(reference, {lm: reference[lm] for lm in ('a', 'b', 'c')})
    with pytest.raises(AssertionError, match='duplicate arm'):
        compare.add_arms({'same': {}}, {'same': {}})


def test_native_bound_is_per_document_and_bucket():
    counts = np.array([[1, 0], [3, 2]])
    native = counts.astype(float)
    compare.require_native(native + 4.9e-6 * counts, native, counts)
    with pytest.raises(AssertionError, match='step 0'):
        compare.require_native(native + np.array([[5.1e-6, 0], [-5.1e-6, 0]]), native, counts)


def test_pooled_curve_and_paired_contrast_count_each_document_once():
    counts = np.broadcast_to(np.array([[1], [3]]), (2, len(compare.nr.BUCKETS))).copy()
    counts[:, -1] = 0
    steps = [0, 2, 3]
    costs = [dict.fromkeys(compare.COSTS, s * 10) for s in steps]
    labels = ('treated', 'base')
    arms = {label: {} for label in labels}
    lms = ['a', 'b', 'c', 'd']
    for i, lm in enumerate(lms, 1):
        for label in labels:
            means = [10, 10 - i, 10 - 2 * i] if label == 'treated' else [10, 10, 10]
            sums = np.asarray(means)[:, None, None] * counts
            arms[label][lm] = dict(endpoints=sums[1:], numerators=sums.sum(axis=1), costs=costs)
    native = np.broadcast_to(10 * counts.sum(0), (4, len(compare.nr.BUCKETS)))
    curves = compare.pooled_curves('treated', steps, 2, [arms['treated'][lm] for lm in lms], native, counts)
    mix, = (r for r in curves if r['step'] == 2 and r['bucket'] == 'all')
    assert (mix['n_models'], mix['n'], mix['native_nll'], mix['nll'], mix['delta'], mix['answers']) == (4, 4, 10., 7.5, -2.5, 20)
    rows = list(compare.paired_rows(arms, lms, [labels, labels[::-1]], counts, 7, draws=32))
    selected = [r for r in rows if r['bucket'] == 'all']
    assert [r['stage'] for r in selected] == list(compare.STAGES) * 2
    assert [r['point'] for r in selected] == [-2.5, -5., -2.5, 2.5, 5., 2.5]
    assert [r['n_models_negative'] for r in selected] == [4, 4, 4, 0, 0, 0]
    assert all(r['n'] == 4 and r['n_models'] == 4 for r in selected)
    assert all(r['point'] is None and r['valid_draws'] == 0 for r in rows if r['bucket'] == 'tail_separate')


def test_joint_confirmation_and_ratios_use_observed_mix_steps(tmp_path):
    steps = [0, 2, 5, 9, 12, 15, 20]
    all_delta = [-.02, -.006, 0., -.005, -.006, -.007, -.008]
    tail_delta = [-.02, 0., -.011, -.010, -.012, 0., -.013]
    points = [dict(step=s, all=a, tail=t, **{key: s for key in compare.COSTS})
              for s, a, t in zip(steps, all_delta, tail_delta, strict=True)]
    targets = {'all': .005, 'tail': .010}
    ns = {'all': 40, 'tail': 11}
    hit = compare.milestone(points, 15, targets, ns)
    assert (hit['first_step'], hit['confirm_step'], hit['eligible_points'], hit['qualifying_points']) == (9, 12, 5, 2)
    assert (hit['post_confirm_points'], hit['sustained_points'], hit['sustained_fraction']) == (1, 0, 0.)
    assert (hit['n'], hit['tail_n']) == (40, 11)
    early = [dict(point, all=-.006, tail=-.011) for point in points]
    control = compare.milestone(early, 15, targets, ns)
    miss = compare.milestone(points, 9, targets, ns)
    assert miss['miss'] and miss['confirm_step'] is miss['sustained_fraction'] is None
    milestones = [dict(lm='pooled', arm=label, **row)
                  for label, row in (('a', hit), ('b', control), ('c', miss))]
    ratios = list(compare.efficiency_rows(milestones, [('a', 'b'), ('b', 'a'), ('a', 'c')]))
    assert [r['answers_ratio'] for r in ratios] == [12 / 5, 5 / 12, None]
    assert [r['optimizer_seconds_ratio'] for r in ratios] == [12 / 5, 5 / 12, None]
    assert [r['tails_ratio'] for r in ratios] == [12 / 5, 5 / 12, None]
    path = tmp_path / 'efficiency.csv'
    compare.nr.write_csv(path, ratios)
    assert compare.nr.csv_rows(path)[-1]['answers_ratio'] == ''


def test_excluded_arm_is_fully_recounted_and_only_its_start_threshold_is_waived(tmp_path, monkeypatch):
    counts = np.ones((1, len(compare.nr.BUCKETS)), dtype=np.int64)
    native = counts.astype(np.float64)
    sums = np.stack((native.copy(), native, native))
    sums[0, 0, :3] += 5.722e-6
    cfg = dict(lm='lm', eval_steps=[0, 1, 2], mix=1)
    run = dict(cfg=cfg, tag='source', root=tmp_path, documents={'counts': counts}, native=native, positions=1)
    totals = np.zeros((3, len(compare.nr.EXPOSURES)), dtype=np.int64)
    clocks = np.zeros((3, 2))
    monkeypatch.setattr(compare.nr, 'read_trace', lambda *args: (totals, clocks))
    records = {
        ('source', 'f7', step, bucket): dict(lm='lm', n='1', top1_nll_sum=str(sums[step, 0, j]),
                                           wall_seconds='0', optimizer_seconds='0', train_wall_seconds='0',
                                           **{key: '0' for key in compare.nr.EXPOSURES})
        for step in cfg['eval_steps'] for j, bucket in enumerate(compare.nr.BUCKETS)
    }
    pending = records.copy()
    f7 = compare.recount_arm(run, 'f7', sums, pending, t4=False)
    assert not pending
    bad = records.copy()
    key = ('source', 'f7', 2, 'tail')
    bad[key] = dict(bad[key], top1_nll_sum='9')
    with pytest.raises(AssertionError):
        compare.recount_arm(run, 'f7', sums, bad, t4=False)

    clean = dict(f7, start=dict(f7['start'], max_abs_nll=0., above_tolerance=0))
    arms = {'f7': {'lm': f7}, 'a': {'lm': clean}, 'b': {'lm': clean}}
    with pytest.raises(AssertionError, match='step 0 differs from native'):
        list(compare.start_audit_rows(arms, ()))
    audit = {row['arm']: row for row in compare.start_audit_rows(arms, ('f7',))}
    assert audit['f7']['excluded'] and audit['f7']['above_tolerance'] == 3
    assert audit['f7']['max_abs_nll'] == pytest.approx(5.722e-6)
    assert not audit['a']['excluded'] and audit['a']['above_tolerance'] == 0
    included, pairs = compare.select_arms(arms, ('f7',), ['a:b'])
    assert included.keys() == {'a', 'b'} and pairs == [('a', 'b')]
    with pytest.raises(AssertionError, match='unknown excluded arm'):
        compare.select_arms(arms, ('unknown',), ['a:b'])
    with pytest.raises(AssertionError):
        compare.select_arms(arms, ('f7',), ['a:f7'])
