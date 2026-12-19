import numpy as np
import pandas as pd
import pytest

import meeting_controls as c


def native_input():
    worlds = [1, 2, 3]
    settings = dict(options=dict(worlds=worlds), tables=list(c.NATIVE_NAMES), baselines=[], fit_prefixes=[12, 48],
                    dispatch=dict(true=[0, 1, 2, 3], private_cycle=[0, 2, 3, 1]))
    manifest = dict(settings=settings, records=[dict(world=world) for world in worlds])
    rows = []
    n = c.EVAL_ROWS
    for world in worlds:
        for method in c.NATIVE_NAMES:
            for k, test in ((12, 'true'), (48, 'true'), (48, 'private_cycle')):
                values = [world, world + 1, world + 2] if test == 'true' else [0, 0, 0]
                row = dict(world=world, panel='tail_held', method=method, k=k, test=test)
                for e, correct in enumerate(values, 1):
                    rows.append(dict(row, e=str(e), n=n, correct=correct, accuracy=correct / n))
                rows.append(dict(row, e='rare_macro', n=3 * n, correct=sum(values), accuracy=sum(values) / (3 * n)))
                rows.append(dict(row, e='rare_min', n=n, correct=min(values), accuracy=min(values) / n))
    return pd.DataFrame(rows), manifest


def bucket_counts(full):
    half = full // 2
    return dict(zip(c.BUCKETS, (full, half, half, half // 2, half // 2, half // 4, half // 4), strict=True))


def ffn_input():
    models = ['a', 'b', 'c', 'd']
    manifest = dict(settings=dict(rows=[297000, 299048], runs=models, policies=c.FFN_POLICIES,
                                  buckets=c.BUCKETS, bootstrap=dict(draws=30)), sources=dict.fromkeys(models))
    means, paired = [], []
    effects = dict(zip(c.FFN_POLICIES, (0., -.003, -.001, -.002), strict=True))
    counts = bucket_counts(2048 * c.SPAN * 4)
    for bucket, n in counts.items():
        for policy, (same, different) in zip(c.FFN_POLICIES, ((0, 0), (2, 5), (2, 0), (0, 5)), strict=True):
            nll = 2. + effects[policy]
            means.append(dict(policy=policy, bucket=bucket, n=n, n_models=4, run='pooled', documents=2048,
                              nll=nll, nll_sum=nll * n, switched=same + different,
                              same_input_switched=same, different_input_switched=different))
        for policy, reference in ((c.PRIMARY, 'native'), (c.SAME, 'native'), (c.DIFFERENT, 'native'),
                                  (c.PRIMARY, c.SAME), (c.PRIMARY, c.DIFFERENT)):
            point = effects[policy] - effects[reference]
            paired.append(dict(policy=policy, reference=reference, bucket=bucket, n=n, n_models=4, metric='nll',
                               point=point, lower_975=point - .0001, upper_975=point + .0001, draws=30, valid_draws=30))
    return pd.DataFrame(paired), pd.DataFrame(means), manifest


def review_input():
    rates = {'ordinary': 1., 'frozen': 0., **{f'rate_{rate}': rate for rate in reversed(c.RATES[1:-1])}}
    settings = dict(arms=list(c.REVIEW_ARMS), rate_policies=rates, test_rows=[512, 2048],
                    fitted_rates={'rps7': .62}, holds={'hold_theta': ['theta']})
    manifest = dict(settings=settings, runs=dict.fromkeys('abcd'))
    rows = []
    for arm in c.REVIEW_ARMS:
        frozen = 2. if arm == 'rps7' else 2.005
        policies = rates | dict(hold_theta=1., fit_lr=.62, deploy_restore_theta=1.) if arm == 'rps7' else rates
        for policy, rate in policies.items():
            for bucket, n in bucket_counts(1536 * c.SPAN).items():
                delta = -.012 * rate if bucket == 'common' else .01 * rate
                nll = frozen + delta
                rows.append(dict(arm=arm, policy=policy, bucket=bucket, rate=rate, split='test', model='pooled',
                                 lm='pooled', n_models=4, n=n, nll=nll, nll_sum=nll * n, delta_vs_frozen=delta))
    return pd.DataFrame(rows), manifest


def test_native_uses_all_rare_cells_and_separates_the_swap():
    frame, manifest = native_input()
    rows = c.native_tables(frame, manifest)['points'].set_index(['method', 'k', 'test'])
    point = rows.loc['public_attention', 48, 'true']
    assert point.n_cells == 9
    assert point.mean_percent == pytest.approx(300 / c.EVAL_ROWS)
    assert point.worst_percent == pytest.approx(100 / c.EVAL_ROWS)
    assert rows.loc[('public_attention', 48, 'private_cycle'), 'mean_percent'] == 0
    with pytest.raises(KeyError):
        c.native_tables(frame.iloc[1:], manifest)
    with pytest.raises(AssertionError):
        c.native_tables(frame.assign(n=1), manifest)


def test_ffn_uses_measured_equivalent_interval_and_checks_support():
    paired, pooled, manifest = ffn_input()
    rows = c.ffn_tables(paired, pooled, manifest)['points']
    assert len(rows) == 13
    assert rows.loc[rows['panel'].eq('buckets'), 'bucket'].tolist() == list(c.BUCKETS)
    no_direct = paired.loc[~(paired.policy.eq(c.SAME) & paired.reference.eq('native'))]
    result = c.ffn_tables(no_direct, pooled, manifest)['points']
    same = result.loc[result['display_policy'].eq(c.SAME)]
    assert same['reference'].eq(c.DIFFERENT).all()
    np.testing.assert_allclose(same['point_millinats'], -1.)
    np.testing.assert_allclose(same['lower_975_millinats'], -1.1)
    with pytest.raises(KeyError):
        c.ffn_tables(no_direct.loc[~no_direct.reference.eq(c.DIFFERENT)], pooled, manifest)
    with pytest.raises(AssertionError):
        c.ffn_tables(paired.assign(n=1), pooled, manifest)


def test_review_uses_one_origin_and_rejects_missing_rate_and_extra_fit():
    frame, manifest = review_input()
    rows = c.review_tables(frame, manifest)['points']
    frozen = rows.set_index(['arm', 'policy']).loc['vds7', 'frozen']
    np.testing.assert_allclose([frozen.common_gain, frozen.rare_damage], [-5., 5.])
    for _, path in rows.loc[rows['on_path']].groupby('arm'):
        assert tuple(path['rate']) == c.RATES
    assert rows.loc[rows['policy'].eq('fit_lr'), 'arm'].tolist() == ['rps7']
    with pytest.raises(AssertionError):
        c.review_tables(frame.iloc[1:], manifest)
    with pytest.raises(AssertionError):
        c.review_tables(frame.assign(n=4 * frame['n']), manifest)
    extra_fit = frame.loc[frame['policy'].eq('fit_lr')].assign(arm='vds7')
    with pytest.raises(AssertionError):
        c.review_tables(pd.concat([frame, extra_fit]), manifest)


@pytest.mark.parametrize('only', list(c.STEMS))
def test_draw_modes_use_expected_members_and_axes(only):
    native, native_manifest = native_input()
    ffn, placement, ffn_manifest = ffn_input()
    review, review_manifest = review_input()
    manifests = {c.NATIVE_RUN: ('v5_qk_align_probe', native_manifest),
                 c.FFN_RUN: ('v5_ffn_validate', ffn_manifest), c.REVIEW_RUN: ('v5_v18_protect', review_manifest)}
    members = {(c.NATIVE_RUN, 'accuracy.csv'): native, (c.FFN_RUN, 'paired.csv'): ffn,
               (c.FFN_RUN, 'pooled.csv'): placement, (c.REVIEW_RUN, 'pooled.csv'): review}

    class Inputs:
        source_reads = []

        def manifest(self, run, kind):
            actual_kind, value = manifests[run]
            assert kind == actual_kind
            return value

        def csv(self, run, manifest, name):
            assert manifest is manifests[run][1]
            return members[run, name]

        def read(self, path, kind):
            assert kind == 'architecture_source'
            self.source_reads.append(path.name)

    inputs = Inputs()
    fig, tables = c.build(inputs, only)
    try:
        assert len(fig.axes) == (1 if only == 'architecture' else 2)
        assert (fig.get_size_inches() <= (14, 8)).all()
        if only == 'architecture':
            assert tables == {} and tuple(inputs.source_reads) == c.ARCH_SOURCES
            labels = [text.get_text() for text in fig.axes[0].texts]
            assert sum('Color softmax' in text for text in labels) == 4
            assert any('Top-1' in text for text in labels)
            assert any('Shared V still learns' in text for text in labels)
        else:
            assert not tables['points'].empty and not inputs.source_reads
            if only == 'ffn':
                for ax, panel in zip(fig.axes, ('split', 'buckets'), strict=True):
                    rows = tables['points'].loc[tables['points']['panel'].eq(panel)]
                    assert [text.get_text() for text in ax.texts] == [
                        f'{row.point_millinats:+.4f}\nn = {row.n:,}' for row in rows.itertuples(index=False)
                    ]
                    assert all(text.get_fontsize() >= 9.5 for text in ax.texts)
                labels = [text.get_text() for text in fig.axes[0].get_yticklabels()]
                assert sum('Different input' in label for label in labels) == 2
            if only == 'review':
                full, zoom = fig.axes
                assert zoom.get_xlim() == (10.4, 11.3)
                assert zoom.get_ylim() == (70., 82.)
                assert not full.texts
                points = tables['points'].set_index(['arm', 'policy'])
                expected = (('vds7', 'ordinary', 'vds7 ordinary'), ('rps7', 'hold_theta', 'rps7 hold θ'),
                            ('rps7', 'fit_lr', 'rps7 matched rate'))
                for annotation, (arm, policy, label) in zip(zoom.texts, expected, strict=True):
                    x, y = points.loc[(arm, policy), ['common_gain', 'rare_damage']]
                    assert annotation.xy == (x, y)
                    assert annotation.get_text() == f'{label}\n({x:.3f}, {y:.3f})'
    finally:
        c.mf.plt.close(fig)
