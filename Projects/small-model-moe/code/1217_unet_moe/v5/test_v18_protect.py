from copy import deepcopy

import numpy as np
import pytest
import torch

import v18_protect as study
from test_nat_gain import backbone


def panels():
    counts = np.repeat(np.array([[1], [3], [2], [4]]), len(study.nr.BUCKETS), axis=1)
    model_offset = np.arange(4)[:, None, None] / 8
    base = 10. + model_offset
    rps, vds = study.ARMS
    values = {(arm, policy): (level + model_offset) * counts for arm, initial, slope in
              ((rps, 10., -2.), (vds, 8., 2.)) for policy, rate in study.RATE_POLICIES.items()
              for level in (initial + slope * rate,)}
    for policy, loss_change in zip(study.SELECTIVE, (-.875, -.5, .25, -1.125, -1.5), strict=True):
        values[rps, policy] = (base + loss_change) * counts
    return values, counts


def fit(panel, counts):
    return study.fit_matches({key: block[:, :2] for key, block in panel.items()}, counts[:2])


def test_rates_use_absolute_common_quality_and_both_bracket_directions():
    panel, counts = panels()
    assert list(study.RATE_POLICIES.values()) == [0., .03125, .0625, .125, .25, .375, .5, .625, .75, .875, 1.]
    rps, vds = study.ARMS
    matches = fit(panel, counts)
    for arm, expected in ((rps, (.375, .5, .4375)), (vds, (.5, .625, .5625))):
        row = matches['hold_theta', arm]
        assert (row['left_rate'], row['right_rate'], row['interpolated_rate']) == expected
        assert row['right_weight'] == .5 and row['common_n'] == 4
        assert row['target_nll'] == 9.3125
    assert matches['hold_theta', rps]['frozen_common_nll'] - matches['hold_theta', vds]['frozen_common_nll'] == 2.
    assert not matches['hold_gate', rps]['matched'] and matches['hold_gate', vds]['interpolated_rate'] is None
    assert matches['hold_B', rps]['interpolated_rate'] == .25
    assert (matches['hold_B', rps]['left_rate'], matches['hold_B', rps]['right_rate']) == (.125, .25)
    for block in panel.values():
        block[:, 2:] += 1_000.
    assert fit(panel, counts) == matches


def test_paired_signs_use_fixed_weights_and_test_token_counts():
    panel, counts = panels()
    rps, vds = study.ARMS
    matches = fit(panel, counts)
    held = {key: block[:, 2:] for key, block in panel.items()}
    n = counts[2:]
    held[rps, 'hold_theta'] = held[rps, 'hold_theta'] - .25 * n
    held[rps, study.FIT] = study.interpolated_panel(held, rps, matches['hold_theta', rps]) - .5 * n
    held[vds, study.FIT] = study.interpolated_panel(held, vds, matches['hold_theta', vds]) + .125 * n
    rows = {(row['arm'], row['policy'], row['reference_arm'], row['reference_policy'], row['bucket']): row
            for row in study.paired_rows(held, n, matches, draws=16)}
    for arm, reference, point in ((rps, 'frozen', -1.125), (rps, 'ordinary', .875),
                                  (rps, 'interpolated_ordinary', -.25), (vds, 'interpolated_ordinary', -.25),
                                  (rps, study.FIT, .25), (vds, study.FIT, -.375)):
        row = rows[rps, 'hold_theta', arm, reference, 'common']
        assert (row['point'], row['lower'], row['upper'], row['n'], row['n_models']) == (point, point, point, 6, 4)
    assert (rps, 'hold_gate', vds, 'interpolated_ordinary', 'common') not in rows
    assert rows[rps, 'hold_theta', rps, study.DEPLOY, 'common']['point'] == .375


@pytest.mark.parametrize('policy', study.INTERVENTIONS)
def test_holds_preserve_first_native_update_moments_and_only_named_weights(policy):
    base = backbone('gg')

    def build():
        model = study.trainer.v10.V18(base, 6, compatibility='relative', query_power=2, pair_route='past')
        groups = model.optimizer_groups()
        return model, torch.optim.AdamW(groups, lr=.02, betas=(.9, .95), weight_decay=0., foreach=False)

    def step(model, optimizer, keys=()):
        x = torch.tensor([[2, 5, 6, 2, 4]])
        raw = torch.arange(30, dtype=torch.float32).reshape(1, 5, 6) / 30
        keep = torch.tensor([[True, False, True, True, False]])
        return study.protect.review_step(model, optimizer, lambda words: model(words, raw), x,
                                         x.roll(-1, dims=-1), keep, .95, 'hold', keys)

    start, optimizer = build()
    with torch.no_grad():
        start.B.copy_(torch.arange(start.B.numel(), dtype=start.B.dtype).reshape_as(start.B) / 20)
        start.theta.copy_(torch.tensor([.1, -.2, .3, -.4]))
    step(start, optimizer)
    saved = deepcopy(study.trainer.checkpoint_state(start, optimizer))
    saved['progress'] = dict(group_steps={'gain': 1, 'gate': 1})
    ordinary, ordinary_opt = study.protect.fork(build, saved)
    protected, protected_opt = study.protect.fork(build, saved)
    keys = study.INTERVENTIONS[policy]
    assert keys == {'hold_theta': ('theta',), 'hold_B': ('B',), 'hold_gate': ('gate.weight', 'gate.bias'),
                    'hold_theta_B': ('theta', 'B')}[policy]
    expected = step(ordinary, ordinary_opt)
    actual = step(protected, protected_opt, keys)
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
    for opt in (ordinary_opt, protected_opt):
        study.trainer.group_clocks(opt, {'gain': 2, 'gate': 2})
    protected_state = protected_opt.state_dict()
    ordinary_state = ordinary_opt.state_dict()
    assert protected_state['param_groups'] == ordinary_state['param_groups']
    torch.testing.assert_close(protected_state['state'], ordinary_state['state'], atol=0., rtol=0.)
    ordinary_weights = study.nt.trainables(ordinary)
    for name, tensor in study.nt.trainables(protected).items():
        target = saved['weights'][name] if name in keys else ordinary_weights[name]
        torch.testing.assert_close(tensor, target, atol=0., rtol=0.)
    study.trainer.assert_checkpoint_equal(study.trainer.checkpoint_state(start, optimizer), saved)


def test_deployment_is_u14_theta_rollback_and_leaves_inputs_intact():
    groups = study.exchange.ARM_GROUPS[study.TREATED]
    keys = (*study.native.WEIGHTS, 'theta')
    mix = {key: torch.arange(4.) for key in keys}
    final = {key: mix[key] + 10. for key in keys}
    old_mix, old_final = deepcopy((mix, final))
    state = study.deployment_weights(mix, final)
    assert groups[-1] == 'theta'
    for key in keys:
        torch.testing.assert_close(state[key], mix[key] if key == 'theta' else final[key], atol=0., rtol=0.)
    torch.testing.assert_close(mix, old_mix, atol=0., rtol=0.)
    torch.testing.assert_close(final, old_final, atol=0., rtol=0.)


def test_trace_audit_matches_training_csv_roundtrip(tmp_path):
    step = study.MIX + 1
    exposure = dict(inputs=2, answers=1, tails=0, tail_targets_present=1, tail_inputs=0)
    update = dict(loss=torch.tensor(.5), norm=torch.tensor(.25), top1_sum=torch.tensor(.5),
                  loads=torch.tensor([1, 0, 0, 0]), prior_mass=torch.tensor([1.]),
                  resp_mass=torch.tensor([1.]), admitted=1, skip_gain=False)
    row = study.trainer.trace_row(step, study.MIX, exposure, exposure, update, .1, .2)
    path = tmp_path / 'trace.csv'
    study.nt.write_csv(path, [row])
    expected, = study.nr.csv_rows(path)
    assert row['resp_mass_1'] is None and expected['resp_mass_1'] == ''
    study.audit_trace_row(dict(row, step_seconds=.3, step_wall_seconds=.4), expected, study.TREATED, 'ordinary')
    for key, value in (('resp_mass_1', 'None'), ('prior_mass_1', '0.0'), ('ce', '0.5000000000000001'),
                       ('top1_load_1', ''), ('gain_skipped', 'false')):
        with pytest.raises(AssertionError, match=key):
            study.audit_trace_row(row, dict(expected, **{key: value}), study.TREATED, study.FIT)


def test_archive_parity_requires_exact_positions_and_document_sums():
    positions = np.ones((1, 2), dtype=np.float32)
    sums, counts = np.array([[2.]]), np.array([[2]])
    assert study.exact_corner(positions, sums, positions, sums, counts)['position_max_abs'] == 0.
    changed = positions.copy()
    changed[0, 0] = np.nextafter(np.float32(1), np.float32(2))
    with pytest.raises(AssertionError):
        study.exact_corner(changed, sums, positions, sums, counts)
    with pytest.raises(AssertionError):
        study.exact_corner(positions, sums + 1e-8, positions, sums, counts)
