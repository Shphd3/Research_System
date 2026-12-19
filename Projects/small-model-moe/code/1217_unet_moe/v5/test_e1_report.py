import numpy as np
import pytest

import e1_report as report


def candidate(name, mode, common, tail):
    def curve(start, end):
        return {0: dict(nll=start), **{step: dict(nll=end) for step in report.SELECT_STEPS}}

    return dict(tag=name, manifest_sha256=name, cfg=dict(mode=mode, lr=.001, adapter_lr=.001),
                levels=dict(common=curve(2., common), tail_first=curve(5., tail)))


def test_selection_checks_common_margin_and_preserves_cli_ties():
    arms = [candidate('a', 'standard', 2.005, 4.5), candidate('b', 'standard', 2.006, 1.),
            candidate('c', 'standard', 2.004, 4.5), candidate('d', 'continuous', 2.009, 1.),
            candidate('e', 'continuous', 2.007, 2.), candidate('f', 'continuous', 2.007, 1.5),
            candidate('g', 'split', 2.004, 4.), candidate('h', 'split', 2.003, 3.)]
    scores, winners = report.selection(arms)
    assert [winners[mode]['run'] for mode in report.MODES] == ['a', 'f', 'h']
    assert [row['run'] for row in scores if row['selected']] == ['a', 'f', 'h']
    assert scores[0]['eligible'] and not scores[1]['eligible'] and not scores[5]['eligible']
    assert scores[5]['common_excess'] == pytest.approx(.002)


def test_milestone_last_single_pass_is_miss_and_later_review_can_fail():
    steps = [0, 32, 64, 96, 128, 160, 192]
    common = dict.fromkeys(steps, 2.)
    nll = dict(zip(steps, [3., 3., 2.98, 3., 2.98, 2.98, 2.98], strict=True))
    miss = report.milestone(steps, nll, common, 128, .01)
    assert all(value is None for value in miss.values())
    nll[96] = 2.98
    common[160] = 2.006
    metric = report.milestone(steps, nll, common, 128, .01)
    assert (metric['first_step'], metric['confirm_step']) == (64, 96)
    assert metric['retained_through_mix'] and not metric['retained_through_final'] and metric['final_pass']
    common[96] = 2.006
    assert report.milestone(steps, nll, common, 128, .01)['confirm_step'] is None


def test_paired_effects_preserve_sign_denominator_and_model_weighting():
    counts = np.tile(np.array([[1], [3]]), (1, len(report.nr.BUCKETS)))
    counts[:, -1] = 0
    cfg = dict(eval_steps=[0, 32, 64, 96, 128], mix=96)
    standard = np.broadcast_to(5. * counts, (2, 5, *counts.shape)).copy()
    continuous = standard + np.arange(5)[None, :, None, None] * counts
    split = continuous - np.array([1., 3.])[:, None, None, None] * np.arange(5)[None, :, None, None] * counts
    panel = dict(standard=standard, continuous=continuous, split=split)
    results = {tuple(row[key] for key in ('mode', 'reference_mode', 'contrast', 'bucket')): row
               for row in report.paired(panel, counts, cfg, 'pooled', draws=16)}
    for stage, expected in (('mix', -6.), ('final', -8.), ('review_minus_mix', -2.),
                            ('last_three_mix', -4.), ('mean_mix_change_from_start', -4.)):
        row = results['split', 'continuous', stage, 'all']
        assert row['point'] == row['lower'] == row['upper'] == expected
        assert row['n'] == 4 and row['n_models'] == row['n_models_negative'] == 2
    empty = results['split', 'standard', 'mix', 'tail_separate']
    assert empty['point'] is None and empty['valid_draws'] == 0


def test_selection_design_accepts_balanced_grid_and_split_specific_scale():
    arms = [dict(cfg=dict(lm='fixture', mode=mode, seed=3, mix=128, eval_steps=[0, 32, 64, 96, 128, 129],
                          lr=rate, **({'advantage_scale': .5, 'path_grad': 'ste'} if mode == 'split' else {})),
                 refs=dict(base_fingerprint='same'))
            for rate in (.001, .002) for mode in report.MODES]
    arms[0]['cfg']['qk_scale'] = 2.
    arms[1]['cfg']['v_scale'] = .5
    arms[5]['cfg'].update(qk_scale=.5, v_scale=2.)
    assert set(report.compare_design(arms, select=True)) == {'fixture'}
    assert set(report.compare_design(arms[:3], select=False)) == {'fixture'}
    with pytest.raises(AssertionError):
        report.compare_design(arms[:-1], select=True)
    with pytest.raises(AssertionError):
        report.compare_design(arms, select=False)


def test_projection_settings_verify_actual_tensor_rates_and_legacy_shape():
    cfg = dict(lr=.001, v_scale=.5)
    rates = dict(qk_lr=float(np.float32(.001)), v_lr=float(np.float32(.0005)))
    settings = dict(projection_scope=report.trainer.PROJECTION_SCOPE, projection_rates=rates)
    assert report.audit_projection_settings(cfg, settings) == rates
    assert report.audit_projection_settings(dict(lr=.001), {}) == {}
    with pytest.raises(AssertionError):
        report.audit_projection_settings(dict(cfg, v_scale=2.), settings)
    with pytest.raises(AssertionError):
        report.audit_projection_settings(cfg, dict(settings, projection_scope={}))


def test_parameter_budget_matches_current_model():
    from e1_model import E1
    from per_layer import PerLayer

    arch = dict(vocab=23, dim=16, heads=2, span=8, experts=4, hidden=20, depth=3, balance='aux', rotary=True)
    for mode in report.MODES:
        model = E1(PerLayer(**arch), mode)
        assert report.parameter_counts(arch, mode) == report.trainer.parameter_budget(model)
