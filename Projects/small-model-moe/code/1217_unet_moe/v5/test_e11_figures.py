import numpy as np
import pandas as pd
import pytest

import e11_figures as figures


def test_paired_endpoints_use_position_counts_and_shared_document_draws():
    counts = np.tile([[1], [3]], (1, len(figures.BUCKETS)))
    counts[0, -1] = 0
    baseline = np.broadcast_to(10. * counts, (len(figures.STEPS), *counts.shape)).copy()
    panels = {}
    for i, start in enumerate(figures.STARTS, 1):
        for arm in figures.ARMS:
            panels[start, arm] = baseline.copy()
        for step, difference in ((192, [-1, 3]), (224, [-4, 0]), (256, [-7, -3]), (320, [-5, 3])):
            delta = i * np.array(difference)[:, None] * (counts > 0)
            k = figures.STEPS.index(step)
            panels[start, 'pco'][k] += delta
            panels[start, 'psp'][k] += delta / 2
    draws, seed = 64, 9
    estimates, individual = figures.paired_values(panels, counts, draws=draws, seed=seed)
    assert len(estimates) == len(figures.CONTRASTS) * 3 * 7
    assert not estimates.duplicated(['left', 'right', 'endpoint', 'bucket']).any()
    rows = estimates.query("left == 'pco' and right == 'mco' and bucket == 'tail_first'").set_index('endpoint')
    assert rows['n'].tolist() == [4, 4, 4]
    np.testing.assert_allclose(rows['point'], [-2.5, -6.25, 5.])
    starts = individual.query("left == 'pco' and right == 'mco' and bucket == 'tail_first' and endpoint == 'last_three_mix'")
    assert starts['point'].tolist() == [-1., -2., -3., -4.]
    assert rows['n_negative'].tolist() == [4, 4, 0]

    chosen = np.random.default_rng(seed).integers(2, size=(draws, 2))
    expected = np.array([-10., 0.])[chosen].sum(axis=1) / counts[:, 0][chosen].sum(axis=1)
    np.testing.assert_allclose(rows.loc['last_three_mix', ['lower', 'upper']].to_numpy(dtype=float),
                               np.percentile(expected, (2.5, 97.5)))
    reversed_pair, = estimates.query("left == 'psp' and right == 'pco' and bucket == 'tail_first' and endpoint == 'last_three_mix'").itertuples(index=False)
    assert reversed_pair.point == pytest.approx(1.25)
    np.testing.assert_allclose([reversed_pair.lower, reversed_pair.upper], np.percentile(-expected / 2, (2.5, 97.5)))
    sparse, = estimates.query("left == 'pco' and right == 'mco' and bucket == 'tail_separate' and endpoint == 'last_three_mix'").itertuples(index=False)
    assert sparse.valid_draws == np.any(chosen == 1, axis=1).sum()


def test_curve_audit_checks_order_and_position_denominator():
    steps, buckets = (0, 256), ('all', 'tail_first')
    counts = np.array([[1, 0], [3, 3]])
    sums = np.array([[[2., 0.], [12., 12.]], [[4., 0.], [16., 15.]]])
    rows = pd.DataFrame(dict(step=[0, 0, 256, 256], bucket=list(buckets) * 2, n=[4, 3, 4, 3],
                             nll_sum=[14., 12., 20., 15.], nll=[3.5, 4., 5., 5.],
                             answers=[0, 0, 1000, 1000], inputs=[0, 0, 1000, 1000], tails=[0, 0, 250, 250]))
    verified = figures.check_curve(rows, sums, counts, steps, buckets)
    assert verified['nll'].tolist() == [3.5, 4., 5., 5.]
    with pytest.raises(AssertionError):
        figures.check_curve(rows.iloc[::-1], sums, counts, steps, buckets)
    with pytest.raises(AssertionError):
        figures.check_curve(rows.assign(n=4), sums, counts, steps, buckets)


def test_curve_points_pair_to_own_standard_and_detail_keeps_review():
    rows = []
    for i, start in enumerate(figures.STARTS, 1):
        for arm in ('st', 'psp'):
            for step in (0, 192, 256, 320):
                base = i + step / 1000
                correction = -i / 1000 if arm == 'psp' and step else 0.
                rows.append(dict(start=start, step=step, bucket='tail_first', arm=arm,
                                 run=figures.run_tag(start, arm), n=5, answers=4096 * step,
                                 nll=base + correction))
    full, plotted = figures.curve_values(pd.DataFrame(rows[::-1]))
    assert list(plotted['step']) == [0, 192, 256]
    np.testing.assert_allclose(plotted['vs_standard_mnat'], [0., -2.5, -2.5])
    np.testing.assert_allclose(plotted['answers_millions'], [0., .786432, 1.048576])
    review = full.query("step == 320 and arm == 'psp'").sort_values('start')
    np.testing.assert_allclose(review['vs_standard_mnat'], [-1., -2., -3., -4.])
    assert review['reference_run'].tolist() == [figures.run_tag(start, 'st') for start in figures.STARTS]


def test_cli_rejects_existing_prefix_before_reading(tmp_path):
    out = tmp_path / 'figures'
    out.mkdir()
    existing = out / '07_pair_prior.svg'
    existing.write_text('prior figure', encoding='utf-8')
    with pytest.raises(SystemExit) as error:
        figures.main(['--root', str(tmp_path / 'experiment'), '--out', str(out)])
    assert error.value.code == 2
    assert existing.read_text(encoding='utf-8') == 'prior figure'
    assert list(out.iterdir()) == [existing]
