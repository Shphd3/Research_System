import numpy as np
import pytest
import torch

import qk_credit as credit
from test_qk_scope import digest, task


def geometry():
    pi = torch.tensor([[.4, .3, .2, .1], [.1, .2, .3, .4], [.2, .4, .1, .3], [.4, .3, .2, .1]], dtype=torch.float64)
    h = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [-1., 0.]], dtype=torch.float64)
    shuffled = h[[0, 2, 1, 3]]
    return credit.Geometry(pi, dict(hidden=h, shuffled_hidden=shuffled, function=h.abs()))


def test_no_signal_uses_frozen_prior_and_zero_step_allocates_no_credit():
    fixed = geometry()
    state = credit.CreditState(4)
    result = fixed.compile(state)
    assert set(result) == set(credit.ARMS)
    for score in result.values():
        assert torch.equal(score.argmax(-1), fixed.pi.argmax(-1))
    torch.testing.assert_close(result['prior_only'], .5 * fixed.pi, atol=0, rtol=0)
    torch.testing.assert_close(result['no_prior'], fixed.pi, atol=0, rtol=0)
    assert not state.count.any() and not state.total.any()
    for arm in credit.NEIGHBOR_CONTROLS:
        torch.testing.assert_close(result[arm], result['local'], atol=0, rtol=0)


def test_likelihood_posterior_has_no_prior_and_repeated_witness_transfer_saturates():
    fixed = geometry()
    logits = torch.tensor([[[2., 0.], [0., 2.], [1., 0.], [0., 1.]]], requires_grad=True)
    answer = torch.tensor([0])
    posterior = logits.detach().softmax(-1)[0, :, 0].double()
    posterior /= posterior.sum()
    role = fixed.pi[0] @ fixed.pi[1]
    for exposure in (1, 5, 100):
        state = credit.CreditState(4)
        state.update(torch.ones(exposure, dtype=torch.long), logits.expand(exposure, -1, -1), answer.expand(exposure))
        expected_sum = exposure * posterior
        torch.testing.assert_close(state.total[1], expected_sum, atol=1e-5, rtol=1e-6)
        assert state.count.tolist() == [0, exposure, 0, 0] and not state.total.requires_grad
        scores = fixed.compile(state)
        capped = expected_sum / (1 + exposure)
        torch.testing.assert_close(scores['capped'][0], .5 * fixed.pi[0] + role * capped)
        torch.testing.assert_close(scores['uncapped'][0], .5 * fixed.pi[0] + role * expected_sum)
        torch.testing.assert_close(scores['no_old_role'][0], .5 * fixed.pi[0] + capped)
        torch.testing.assert_close(scores['capped'][1], .5 * fixed.pi[1] + expected_sum, atol=1e-5, rtol=1e-6)
        torch.testing.assert_close(scores['no_local'][1], .5 * fixed.pi[1])
        torch.testing.assert_close(scores['shuffled'][0], .5 * fixed.pi[0])
        torch.testing.assert_close(scores['linear_compressed'][3], .5 * fixed.pi[3] - capped)
        mean = state.total[1] / exposure
        for arm in ('nearest', 'nearest2', 'rare_neighbor', 'nearest_hidden'):
            torch.testing.assert_close(scores[arm][0], mean)
            torch.testing.assert_close(scores[arm][1:], scores['local'][1:])
        torch.testing.assert_close(scores['vote_agree'], scores['local'])
        torch.testing.assert_close(scores['unit_vote'][0], .5 * fixed.pi[0] + role * mean)
        torch.testing.assert_close(scores['two_vote'][0], scores['unit_vote'][0])
        torch.testing.assert_close(scores['sqrt_count'][0], .5 * fixed.pi[0] + role * expected_sum / np.sqrt(1 + exposure))
    assert logits.grad is None


def test_compile_is_read_only_and_opposite_answer_cannot_cross_orthogonal_kernel():
    fixed = geometry()
    branches = torch.tensor([[[3., 0.], [0., 3.], [0., 0.], [0., 0.]]])
    state = credit.CreditState(4)
    start = fixed.compile(state)
    scores = []
    for target in (0, 1):
        trial = credit.CreditState(4)
        trial.update(torch.tensor([1]), branches, torch.tensor([target]))
        sha = trial.digest(digest)
        scores.append(fixed.compile(trial))
        assert trial.digest(digest) == sha
    assert not torch.equal(scores[0]['capped'][0], scores[1]['capped'][0])
    assert torch.equal(scores[0]['capped'][2], scores[1]['capped'][2])
    assert torch.equal(scores[0]['capped'][2], start['capped'][2])
    assert not torch.equal(scores[0]['role_only'][2], scores[1]['role_only'][2])
    assert torch.equal(start['capped'], .5 * fixed.pi)


def test_linear_compression_matches_signed_off_diagonal_product():
    fixed = geometry()
    state = credit.CreditState(4)
    branches = torch.arange(24, dtype=torch.float32).reshape(3, 4, 2) / 8
    state.update(torch.tensor([0, 1, 1]), branches, torch.tensor([1, 0, 1]))
    h = fixed.features['hidden']
    kernel = (h @ h.T).fill_diagonal_(0)
    expected = .5 * fixed.pi + state.total + kernel @ (state.total / (1 + state.count[:, None]))
    torch.testing.assert_close(fixed.compile(state)['linear_compressed'], expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize('concordant', [False, True])
def test_teacher_controls_share_inputs_noise_and_held_views(task, concordant):
    train_x, original, old_eval, offline, aliases = task
    scope = credit.s
    witnesses, tests = scope.witness_pairs(old_eval, offline)
    views = scope.evaluation_inputs(train_x, old_eval, offline, tests)
    mask, redraw = scope.noise_draw(offline)
    options = dict(concordant=concordant)
    left, left_y, steps, slots = scope.make_stream(original, offline, witnesses, tests, aliases, 4, mask, redraw, **options)
    right, right_y, _, _ = scope.make_stream(original, offline, witnesses, tests, aliases, 4, mask, redraw,
                                            same_action=True, **options)
    assert torch.equal(left, right)
    first, second = offline['rules']
    for orientation, ((observed, clean, rules), (old_y, _, old_rules)) in enumerate(zip(right_y, left_y, strict=True)):
        wanted = old_rules.copy()
        wanted[wanted == second] = first
        np.testing.assert_array_equal(rules, wanted)
        np.testing.assert_array_equal(clean, credit.data.select_rows(right.numpy(), aliases, wanted)[1])
        np.testing.assert_array_equal(observed.numpy(), np.where(mask, redraw, clean))
        np.testing.assert_array_equal(observed.numpy()[mask], old_y.numpy()[mask])
        assert len(steps) == len(slots) == 4
        ordinary = scope.evaluation_targets(views, old_eval, offline['rules'], aliases, orientation, **options)
        same = scope.evaluation_targets(views, old_eval, offline['rules'], aliases, orientation, same_action=True, **options)
        assert ordinary.keys() == same.keys()
        for key, (panel, rule, target) in same.items():
            old_panel, old_rule, old_target = ordinary[key]
            assert panel == old_panel
            expected_rule = first if key[0] in ('taught', 'test') and old_rule == second else old_rule
            assert rule == expected_rule
            if rule == old_rule:
                np.testing.assert_array_equal(target, old_target)
            else:
                np.testing.assert_array_equal(target, credit.data.select_rows(views[key], aliases, first)[1])


def test_neighbor_controls_weight_candidates_and_require_positive_agreement():
    pi = torch.tensor([[.7, .1, .1, .1]], dtype=torch.float64).repeat(8, 1)
    h = torch.eye(8, dtype=torch.float64)
    fixed = credit.Geometry(pi, {name: h for name in credit.FEATURES})
    kernel = fixed.kernel['capped']
    for query, source, value in ((0, 1, .2), (3, 0, .75), (3, 1, .25), (3, 2, .125),
                                 (4, 0, .5), (4, 1, .5), (4, 2, .5),
                                 (5, 0, .5), (5, 1, .500000000001), (6, 0, .6), (6, 2, .4)):
        kernel[query, source] = kernel[source, query] = value
    fixed.kernel['no_old_role'][3, 1] = fixed.kernel['no_old_role'][1, 3] = .9
    fixed.kernel['no_old_role'][3, 0] = fixed.kernel['no_old_role'][0, 3] = .8
    # Despite its high score, unseen pair 7 cannot vote or enter the rank.
    kernel[3, 7] = kernel[7, 3] = .99
    state = credit.CreditState(8)
    means = pi.new_tensor([[.1, .6, .2, .1], [.1, .1, .7, .1], [.1, .5, .3, .1]])
    state.count[:3] = torch.tensor([9, 1, 3])
    state.total[:3] = means * state.count[:3, None]
    scores = fixed.compile(state)
    local = .5 * pi + state.total
    torch.testing.assert_close(scores['nearest'][[3, 4, 5, 6]], means[[0, 0, 1, 0]])
    torch.testing.assert_close(scores['rare_neighbor'][3], means[1])
    torch.testing.assert_close(scores['nearest_hidden'][3], means[1])
    torch.testing.assert_close(scores['nearest2'][3], .75 * means[0] + .25 * means[1])
    torch.testing.assert_close(scores['nearest2'][4], (means[0] + means[1]) / 2)
    torch.testing.assert_close(scores['two_vote'][4], local[4] + .5 * (means[0] + means[1]))
    torch.testing.assert_close(scores['two_vote'][0], local[0] + .2 * means[1])
    torch.testing.assert_close(scores['unit_vote'][3], local[3] + .75 * means[0] + .25 * means[1] + .125 * means[2])
    torch.testing.assert_close(scores['vote_agree'][6], pi.new_tensor([0., 1., 0., 0.]))
    torch.testing.assert_close(scores['vote_agree'][3:6], local[3:6])
    for arm in ('nearest', 'nearest2', 'rare_neighbor', 'nearest_hidden', 'vote_agree'):
        torch.testing.assert_close(scores[arm][:3], local[:3])
    for arm in credit.NEIGHBOR_CONTROLS:
        torch.testing.assert_close(scores[arm][7], local[7])


def test_compile_mac_charges_dense_and_top_two_controls():
    for observed in (0, 1, 2, 3):
        original = 7 * 8 * observed * credit.ROUTES + 5 * credit.ROUTES * (8 + observed)
        extra = 2 * 8 * credit.ROUTES * (observed + min(2, observed))
        assert credit.compile_mac(8, observed, 5) == original + extra


def test_cli_has_only_credit_study_options():
    args = credit.parse_args(['credit', '--worlds', '27', '--same-action', '--concordant'])
    assert args.same_action and args.concordant and args.doses == credit.s.DOSES
    with pytest.raises(SystemExit):
        credit.parse_args(['credit', '--worlds', '27', '--routed-credit'])
