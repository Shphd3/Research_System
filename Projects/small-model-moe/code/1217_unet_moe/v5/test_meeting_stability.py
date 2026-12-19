import numpy as np
import pandas as pd
import pytest

import meeting_stability as s
from test_meeting_history import check_bounds


def metrics(*, rare_fail=(), common_fail=()):
    report = s.report
    return pd.DataFrame([
        dict(step=report.WARM + k, tokens=(report.WARM + k) * report.BATCH,
             panel='old_seen', e=e, n=report.EVAL_ROWS, risk=0.,
             accuracy=0. if (k in common_fail if e == 0 else e == 3 and k in rare_fail) else 1.)
        for k in (*s.SCHEDULE, 1, 2, 4, 8) for e in range(4)
    ]).sample(frac=1, random_state=8)


def test_off_grid_first_confirmation_and_transient_drop():
    row, checks = s.recount(metrics(rare_fail=(1, 2, 4, 8, 84)))
    assert row['first_k'] == 12 and row['confirm_k'] == row['restricted_k'] == 36
    assert row['hit'] and row['strict'] and not row['stable_first']
    assert row['stable_mid'] and row['stable_last3']
    assert row['terminal_mix_k'] == row['terminal_review_k'] == 120
    assert len(checks) == 4 * len(s.SCHEDULE)


def test_terminal_exactly_three_and_last_check_failure():
    row, _ = s.recount(metrics(rare_fail=(348,)))
    assert row['terminal_mix'] and row['terminal_review'] and row['stable_last3']
    assert not row['stable_mid'] and row['terminal_mix_k'] == 384
    row, _ = s.recount(metrics(rare_fail=(384,)))
    assert row['hit'] and not row['strict'] and not row['terminal_mix']
    assert row['terminal_mix_k'] == row['terminal_review_k'] == 384
    row, _ = s.recount(metrics(rare_fail=(388,)))
    assert row['strict'] and row['terminal_mix'] and not row['terminal_review'] and not row['stable_first']
    row, _ = s.recount(metrics(common_fail=(388,)))
    assert row['terminal_mix'] and not row['terminal_review'] and not row['strict']


def test_alias_paired_denominator_and_stability_bounds():
    full, _ = s.recount(metrics())
    miss, _ = s.recount(metrics(rare_fail=s.MIX))
    transient, _ = s.recount(metrics(rare_fail=(192,)))
    frame = pd.DataFrame([dict(method=method, world=world, **(
        full if method == 'repair' and world == 1 else transient if method in ('recent', 'repair') else miss))
        for method in s.METHODS for world in (1, 2)])
    tables = s.stability_tables(frame, (1, 2), draws=200)
    row = tables['paired'].set_index(['reference', 'metric']).loc['recent', 'stable_mid']
    assert (row['n'], row['point'], row['repaired_higher'], row['repaired_lower'], row['exact_sign_p']) == (2, 50., 1, 0, 1.)
    assert tables['timing']['n'].eq(2).all()
    fig = s.plot_stability(tables)
    assert len(fig.axes[0].lines) == 4 and len(fig.axes[1].texts) == 10
    assert '0' in [text.get_text() for text in fig.axes[1].texts]
    check_bounds(fig)
    s.mf.plt.close(fig)
    frame.loc[frame['method'].eq('repair') & frame['world'].eq(1), 'confirm_k'] = 48
    with pytest.raises(AssertionError):
        s.stability_tables(frame, (1, 2), draws=20)


def test_partner_export_estimates_and_bounds():
    cohort = [dict(anchor=anchor, scope='same', population='full_test', bucket='all', n=524288, n_models=4)
              for anchor in s.SITES]
    pooled = pd.DataFrame([dict(**row, run='pooled', policy=policy, n_sites=s.SITES[row['anchor']],
                                nll=2. if policy == 'f10' else 2.001 + i / 1000)
                           for row in cohort for i, policy in enumerate(('f10', *s.PARTNERS))])
    paired = pd.DataFrame([dict(**row, policy='f10', reference=reference, metric='nll',
                                point=-(i + 2) / 1000, lower=-(i + 3) / 1000, upper=-(i + 1) / 1000,
                                draws=4096, valid_draws=4096)
                           for row in cohort for i, reference in enumerate(s.PARTNERS)])
    audit = dict(full_test_model_positions=524288, same_sites=s.SITES, models_verified=4,
                 document_sum_files_with_discrepancies=0, paired_rows_verified=len(paired))
    rows = s.partner_estimates(paired, pooled, audit)
    np.testing.assert_allclose(rows['point_millinats'], [-2., -3., -4., -5., -6.] * 2)
    fig = s.plot_partner(rows)
    check_bounds(fig)
    s.mf.plt.close(fig)
    paired.loc[0, 'point'] = 1.
    with pytest.raises(AssertionError):
        s.partner_estimates(paired, pooled, audit)
