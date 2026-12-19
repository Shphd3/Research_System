from hashlib import sha256
from itertools import islice, permutations

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import qk_scope as scope
from test_qk_profile import task_fixture, warmed


def digest(*arrays):
    return sha256(b''.join(value.tobytes() for value in arrays)).hexdigest()


@pytest.fixture(scope='module')
def task():
    training, panels, pairs, aliases = task_fixture()
    past = training[0][:scope.qr.JOINT].numpy()
    seen = np.flatnonzero(~pairs['pair_held'].ravel())
    scope.base.set_cues(past, np.resize(seen, past.shape[:2]))
    for name, first in (('old_seen', 59), ('tail_held', 63)):
        panel = panels[name]
        words = panel['x'].numpy()
        colors = islice(permutations(range(first, first + 8), 4), scope.data.EVAL_ROWS)
        words[..., 7:32:8] = np.asarray(list(colors))
        panel['pos'], panel['y'] = scope.data.select_rows(words, aliases, np.arange(4)[:, None])
    for rule in range(1, 4):
        tail = panels['tail_held']['x'][rule].numpy()
        ids = scope.data.pool(pairs, rule, True)
        scope.base.set_cues(tail, np.resize(ids, len(tail)))
    original, old_eval, offline = scope.profile.make_task(training[0], panels, pairs, aliases, 27)
    return training[0], original, old_eval, offline, aliases


def test_witness_opposite_corner_and_held_test(task):
    train_x, _, old_eval, offline, aliases = task
    witnesses, tests = scope.witness_pairs(old_eval, offline)
    for rule, witness, held in zip(offline['rules'], witnesses, tests, strict=True):
        novel = scope.data.pair_ids(old_eval['novel', rule][0])
        assert witness in novel and held in novel
        assert all(a != b for a, b in zip(divmod(witness, scope.WORDS), divmod(held, scope.WORDS), strict=True))
        assert offline['historical_counts'][witness] > 0 and offline['historical_counts'][held] == 0
    views = scope.evaluation_inputs(train_x, old_eval, offline, tests)
    assert views['stable', 0] is old_eval['stable', 0][0]
    for rule, held in zip(offline['rules'], tests, strict=True):
        words = views['test', rule]
        assert len(words) == 384 and (scope.data.pair_ids(words) == held).all()
        np.testing.assert_array_equal(scope.data.table_keys(words), scope.data.table_keys(old_eval['novel', rule][0]))
    a, b = [scope.evaluation_targets(views, old_eval, offline['rules'], aliases, i) for i in range(2)]
    for i, rule in enumerate(offline['rules']):
        broad, local = (a, b) if i == 0 else (b, a)
        assert broad['test', rule][:2] == ('broad', rule) and local['test', rule][:2] == ('local', 0)
        assert (broad['test', rule][2] != local['test', rule][2]).all()
    held = offline['held'].copy()
    held[tests[0]] = False
    with pytest.raises(ValueError):
        scope.witness_pairs(old_eval, dict(offline, held=held))


@pytest.mark.parametrize('dose', scope.DOSES)
def test_dose_keeps_taught_and_replays_exact_noise(task, dose):
    _, original, old_eval, offline, aliases = task
    witnesses, tests = scope.witness_pairs(old_eval, offline)
    mask, redraw = scope.noise_draw(offline)
    x, outcomes, steps, slots = scope.make_stream(original, offline, witnesses, tests, aliases, dose, mask, redraw)
    assert (steps + 1).tolist() == list(scope.WITNESS_STEPS[:dose])
    np.testing.assert_array_equal(scope.data.table_keys(x.numpy()), scope.data.table_keys(original[0].numpy()))
    keep = np.ones(mask.shape, dtype=bool)
    keep[steps[:, None], slots] = False
    torch.testing.assert_close(x[keep], original[0][keep], atol=0, rtol=0)
    for i, (y, clean, rules) in enumerate(outcomes):
        rng = np.random.default_rng(0)
        rng.bit_generator.state = offline['noise_state']
        expected, expected_mask = scope.data.corrupt(clean, rng)
        np.testing.assert_array_equal(mask, expected_mask)
        np.testing.assert_array_equal(y, expected)
        np.testing.assert_array_equal(y.numpy()[mask], redraw[mask])
        np.testing.assert_array_equal(y.numpy()[keep], original[1].numpy()[keep])
        np.testing.assert_array_equal(rules[steps, slots[:, i]], np.full(dose, offline['rules'][i]))
        assert not rules[steps, slots[:, 1 - i]].any()
    if not dose:
        for y, _, _ in outcomes:
            torch.testing.assert_close(y, original[1], atol=0, rtol=0)
    else:
        assert (outcomes[0][1][~keep] != outcomes[1][1][~keep]).all()


@pytest.mark.parametrize('dose', scope.DOSES)
def test_concordant_stream_reuses_inputs_and_noise(task, dose):
    train_x, original, old_eval, offline, aliases = task
    witnesses, tests = scope.witness_pairs(old_eval, offline)
    mask, redraw = scope.noise_draw(offline)
    crossed_x, _, crossed_steps, crossed_slots = scope.make_stream(
        original, offline, witnesses, tests, aliases, dose, mask, redraw)
    x, outcomes, steps, slots = scope.make_stream(
        original, offline, witnesses, tests, aliases, dose, mask, redraw, concordant=True)
    torch.testing.assert_close(x, crossed_x, atol=0, rtol=0)
    np.testing.assert_array_equal(steps, crossed_steps)
    np.testing.assert_array_equal(slots, crossed_slots)
    words = x.numpy()
    np.testing.assert_array_equal(scope.data.table_keys(words), scope.data.table_keys(original[0].numpy()))
    ids = scope.data.pair_ids(words)
    assert not np.isin(ids, tests).any()
    assert all(np.count_nonzero(ids == pair) == dose for pair in witnesses)
    views = scope.evaluation_inputs(train_x, old_eval, offline, tests)
    scope.base.check_table_disjoint(words, {key: (view, None) for key, view in views.items()})
    for orientation, (y, clean, rules) in enumerate(outcomes):
        expected_rules = offline['rule'].copy()
        expected_rules[steps[:, None], slots] = offline['rules'] if orientation == 0 else 0
        np.testing.assert_array_equal(rules, expected_rules)
        expected_clean = scope.data.select_rows(words, aliases, expected_rules)[1]
        np.testing.assert_array_equal(clean, expected_clean)
        rng = np.random.default_rng(0)
        rng.bit_generator.state = offline['noise_state']
        expected_y, expected_mask = scope.data.corrupt(expected_clean, rng)
        np.testing.assert_array_equal(mask, expected_mask)
        np.testing.assert_array_equal(y.numpy(), expected_y)
        if dose == 0:
            torch.testing.assert_close(y, original[1], atol=0, rtol=0)


def test_concordant_evaluation_preserves_views_and_group_keys(task):
    train_x, _, old_eval, offline, aliases = task
    _, tests = scope.witness_pairs(old_eval, offline)
    views = scope.evaluation_inputs(train_x, old_eval, offline, tests)
    for orientation, expected_panel in enumerate(('broad', 'local')):
        targets = scope.evaluation_targets(views, old_eval, offline['rules'], aliases, orientation, concordant=True)
        assert targets.keys() == views.keys()
        for key, words in views.items():
            panel, group_rule = key
            name, rule, clean = targets[key]
            if panel == 'test':
                assert name == expected_panel and rule == (group_rule if orientation == 0 else 0)
                np.testing.assert_array_equal(clean, scope.data.select_rows(words, aliases, rule)[1])
            else:
                assert (name, rule) == key
                assert words is old_eval[key][0] and clean is old_eval[key][1]


@pytest.mark.parametrize('same_action', (False, True))
@pytest.mark.parametrize('concordant', (False, True))
@pytest.mark.parametrize('dose', (0, 4))
def test_action_control_replays_labels_and_preserves_groups(task, same_action, concordant, dose):
    train_x, original, old_eval, offline, aliases = task
    groups = offline['rules']
    expected_actions = [groups[0], groups[0] if same_action else groups[1]]
    witnesses, tests = scope.witness_pairs(old_eval, offline)
    mask, redraw = scope.noise_draw(offline)
    x, outcomes, steps, slots = scope.make_stream(original, offline, witnesses, tests, aliases, dose,
                                                   mask, redraw, concordant=concordant, same_action=same_action)
    reference_x, _, reference_steps, reference_slots = scope.make_stream(
        original, offline, witnesses, tests, aliases, dose, mask, redraw, concordant=concordant)
    torch.testing.assert_close(x, reference_x, atol=0, rtol=0)
    np.testing.assert_array_equal(steps, reference_steps)
    np.testing.assert_array_equal(slots, reference_slots)
    views = scope.evaluation_inputs(train_x, old_eval, offline, tests)
    for orientation, (observed, clean, rules) in enumerate(outcomes):
        expected = offline['rule'].copy()
        expected[np.arange(scope.data.REVIEW)[:, None], offline['slots']] = expected_actions
        targets = scope.evaluation_targets(views, old_eval, groups, aliases, orientation,
                                           concordant=concordant, same_action=same_action)
        assert set(targets) == set(views)
        for group, (group_rule, action) in enumerate(zip(groups, expected_actions, strict=True)):
            broad = orientation == (0 if concordant else group)
            panel, rule = ('broad', action) if broad else ('local', 0)
            expected[steps, slots[:, group]] = rule
            for key, name, target_rule in ((('taught', group_rule), 'taught', action),
                                           (('test', group_rule), panel, rule)):
                assert targets[key][:2] == (name, target_rule)
                np.testing.assert_array_equal(targets[key][2], scope.data.select_rows(views[key], aliases, target_rule)[1])
        for key in views:
            if key[0] in ('stable', 'old_tail'):
                assert targets[key][:2] == key and targets[key][2] is old_eval[key][1]
        np.testing.assert_array_equal(rules, expected)
        np.testing.assert_array_equal(clean, scope.data.select_rows(x.numpy(), aliases, expected)[1])
        rng = np.random.default_rng(0)
        rng.bit_generator.state = offline['noise_state']
        expected_y, expected_mask = scope.data.corrupt(clean, rng)
        np.testing.assert_array_equal(expected_mask, mask)
        np.testing.assert_array_equal(observed.numpy(), expected_y)
        np.testing.assert_array_equal(observed.numpy()[mask], redraw[mask])


def test_routed_credit_isolates_actions_and_sign_split_features():
    h = torch.eye(scope.WIDTH)[:1]
    hidden = torch.cat((h, -h))
    credit = torch.tensor([.5, -.5])
    disagree = torch.ones(2, dtype=torch.bool)
    separate = scope.RoutedCredit(h)
    separate.update(hidden, torch.tensor([1, 2]), credit, disagree)
    queries = torch.cat((h, -h, -h, h, h))
    got = separate.scores(queries, torch.tensor([1, 2, 1, 2, 0]))
    torch.testing.assert_close(got['scope_action'], torch.tensor([.5, -.5, .5, -.5, 0.]))
    torch.testing.assert_close(got['scope_action_hidden'], torch.tensor([.5, -.5, -.5, .5, 0.]))
    torch.testing.assert_close(got['scope_action_relu'], torch.tensor([.5, -.5, 0., 0., 0.]))
    torch.testing.assert_close(got['scope_relu'], torch.tensor([.5, -.5, -.5, .5, .5]))
    torch.testing.assert_close(scope.signed_relu(hidden).norm(dim=-1), hidden.norm(dim=-1))
    collision = scope.RoutedCredit(h)
    collision.update(hidden, torch.tensor([1, 1]), credit, disagree)
    assert collision.scores(hidden, torch.tensor([1, 1]))['scope_action'].tolist() == [0., 0.]


def test_ridge_matches_direct_disagreement_only_solve():
    h = torch.eye(scope.WIDTH)[:3]
    h[1] = F.normalize(h[0] + h[1], dim=0)
    h[2] = h[0]
    h.requires_grad_()
    credit = torch.tensor([.5, -.25, 0.], requires_grad=True)
    disagree = torch.tensor([True, True, False])
    routed = scope.RoutedCredit(h)
    for batch in (slice(0, 1), slice(1, None)):
        routed.update(h[batch], torch.tensor([0, 1, 1])[batch], credit[batch], disagree[batch])
    rows = h.detach()[disagree].double()
    gram = torch.eye(scope.WIDTH, dtype=torch.float64) + rows.T @ rows
    rhs = rows.T @ credit.detach()[disagree].double()
    expected = torch.linalg.solve(gram, rhs)
    torch.testing.assert_close(routed.gram, gram, atol=0, rtol=0)
    torch.testing.assert_close(routed.rhs, rhs, atol=0, rtol=0)
    scores = routed.scores(h, torch.tensor([0, 1, 1]))['scope_ridge']
    torch.testing.assert_close(scores, h.detach().double() @ expected)
    assert not scores.requires_grad and not routed.ridge.requires_grad


def test_credit_uses_two_chosen_routes_and_dispatches_by_sign():
    hidden = torch.tensor([[4., 0., 0., 0.], [0., 4., 0., 0.], [0., 0., 4., 0.]], requires_grad=True)
    identity = torch.tensor([[0., 4., 0., 0.], [4., 0., 0., 0.], [0., 0., 4., 0.]], requires_grad=True)
    branches = torch.tensor([[[2., 0.], [0., 2.], [100., 0.], [0., 100.]]] * 3, requires_grad=True)
    credit, disagree, picks = scope.preupdate_credit(hidden, identity, branches, torch.zeros(3, dtype=torch.long))
    assert not credit.requires_grad and disagree.tolist() == [True, True, False]
    assert picks.tolist() == [[0, 1], [1, 0], [2, 2]]
    torch.testing.assert_close(credit, torch.tensor([1., -1., 0.]).tanh())
    selectors = dict(hidden=torch.eye(3), shuffled_hidden=torch.eye(3).flip(0), identity=torch.eye(3), function=torch.eye(3))
    state = {name: torch.zeros(3) for name in selectors}
    state['global'] = torch.zeros(())
    scope.accumulate(state, selectors, credit)
    torch.testing.assert_close(state['hidden'], credit)
    torch.testing.assert_close(state['shuffled_hidden'], credit.flip(0))
    assert state['global'].item() == 0.
    scores, use_hidden = scope.dispatch(hidden, identity, selectors['hidden'] @ state['hidden'])
    assert use_hidden.tolist() == [True, False, False] and scores.argmax(-1).tolist() == [0, 0, 2]


@pytest.mark.parametrize('concordant', (False, True))
def test_paired_trial_matches_dose_zero_and_preserves_model(task, monkeypatch, concordant):
    train_x, original, old_eval, offline, aliases = task
    model, _ = scope.profile.agg.fork(warmed(), 19, parts='k')
    # Give the frozen read a deterministic gradient through a blend of differing gains.
    with torch.no_grad():
        model.K.copy_(model.K.new_tensor([1., 0., -2., 1.])[:, None].expand_as(model.K))
        model.gate.head.weight.zero_()
        model.gate.head.bias.copy_(model.K.new_tensor([.2, 0., 0., 0.]))
        model.V.copy_(torch.eye(scope.data.COLORS, dtype=model.V.dtype))
        f, keys, _ = scope.profile.blend_inputs(model, original[0][0])
        model.W.copy_(torch.outer(f[0], keys[0, 0] - keys[0].mean(0)))
    model.requires_grad_(False)
    before = scope.qr.weights_hash(model)
    witnesses, tests = scope.witness_pairs(old_eval, offline)
    views = scope.evaluation_inputs(train_x, old_eval, offline, tests)
    targets = [scope.evaluation_targets(views, old_eval, offline['rules'], aliases, i, concordant=concordant)
               for i in range(2)]
    tables, audit = scope.selection_tables(model, train_x[:scope.qr.JOINT], 27, digest)
    for side, order in enumerate(audit['shuffle_orders']):
        torch.testing.assert_close(tables['shuffled_hidden'][side], tables['hidden'][side][order])
    cache = scope.evaluation_cache(model, tables, views)
    x, y = original[0][:2], original[1][:2]
    real_read = scope.profile.read_branches
    reads = []

    def read(model, words):
        reads.append(digest(words.numpy()))
        return real_read(model, words)

    monkeypatch.setattr(scope.profile, 'read_branches', read)
    monkeypatch.setattr(scope, 'MARKS', (0, 1, 2))
    curves, updates = scope.paired_trial(model, x, (y, y), tables, cache, targets, dict(world=27, dose=0), digest)
    assert reads == [digest(batch.numpy()) for batch in x]
    assert updates[0]['credit_positive'] == updates[0]['credit_negative'] == updates[0]['disagree_count'] == 0
    assert all(row['n'] == 384 for row in curves)
    assert {row['panel'] for row in curves} == {'broad', 'local', 'taught', 'stable', 'old_tail'}
    for orientation in range(2):
        rows = [row for row in curves if row['orientation'] == orientation and row['update'] == 2
                and row['arm'] == scope.HIDDEN and row['panel'] in ('broad', 'local')]
        assert len(rows) == 2
        by_group = {row['group_rule']: (row['panel'], row['rule']) for row in rows}
        expected = {}
        for group, rule in enumerate(offline['rules']):
            broad = orientation == (0 if concordant else group)
            expected[rule] = ('broad', rule) if broad else ('local', 0)
        assert by_group == expected
    old_arms = {*scope.HEADS, 'fixed_mean', *('scope_' + n for n in scope.SELECTORS)}
    assert {row['arm'] for row in curves} == old_arms
    rng_before = torch.random.get_rng_state()
    reads.clear()
    routed_curves, routed_updates = scope.paired_trial(
        model, x, (y, y), tables, cache, targets, dict(world=27, dose=0), digest, routed_credit=True)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert reads == [digest(batch.numpy()) for batch in x]
    assert [row for row in routed_curves if row['arm'] in old_arms] == curves
    assert {row['arm'] for row in routed_curves} - old_arms == {
        'scope_action', 'scope_action_hidden', 'scope_relu', 'scope_action_relu', 'scope_ridge'}
    for old, new in zip(updates, routed_updates, strict=True):
        assert {key: new[key] for key in old if not key.endswith('_seconds')} == {
            key: value for key, value in old.items() if not key.endswith('_seconds')}
        assert len(new['routed_state_sha256']) == 64
        assert new['routed_seconds'] >= new['ridge_solve_seconds'] >= 0
    prior, branches = real_read(model, x[0])
    calibrated = scope.profile.base_prior(prior, 'blend')
    heads, selectors = scope.batch_features(model, tables, x[0], prior)
    learner = scope.Learner(model)
    inputs = scope.profile.blend_inputs(model, x[0])
    reference = scope.profile.update_loss(model, prior, heads[scope.HIDDEN], learner.weights[scope.HIDDEN],
                                          scope.HIDDEN, y[0], inputs=inputs, calibrated=calibrated)
    expected_grad, = torch.autograd.grad(reference, learner.weights[scope.HIDDEN])
    credit, _, _, losses, _, _, _ = learner.update(model, prior, calibrated, heads, selectors, branches, inputs, y[0])
    assert not credit.any() and losses[scope.HIDDEN] == float(reference.detach())
    torch.testing.assert_close(learner.weights[scope.HIDDEN].grad, expected_grad, atol=0, rtol=0)
    assert torch.isfinite(expected_grad).all() and expected_grad.count_nonzero()
    torch.testing.assert_close(heads[scope.CONCAT], torch.cat((F.normalize(heads[scope.HIDDEN]),
                                                               F.normalize(heads[scope.IDENTITY])), dim=-1) / 2 ** .5)
    assert scope.qr.weights_hash(model) == before and all(p.grad is None for p in model.parameters())


def test_concordant_cli_is_opt_in():
    command = ['q42', '--worlds', '27']
    args = scope.parse_args(command)
    assert args.doses == (0, 1, 4, 16) and args.concordant is False
    assert not args.routed_credit and not args.same_action
    enabled = scope.parse_args([*command, '--concordant', '--routed-credit', '--same-action'])
    assert enabled.concordant and enabled.routed_credit and enabled.same_action
