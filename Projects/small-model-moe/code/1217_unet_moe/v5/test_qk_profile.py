from hashlib import sha256
from itertools import islice, permutations

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import qk_profile as study
from test_qk_aggregate import warmed
from test_qk_new_pairs import task_fixture


def test_offline_task_teaches_one_pair_and_holds_out_its_synonyms():
    training, panels, pairs, aliases = task_fixture()
    x = training[0]
    data, base = study.data, study.base
    seen = np.flatnonzero(~pairs['pair_held'].ravel())
    past = x[:study.qr.JOINT].numpy()
    base.set_cues(past, np.resize(seen, past.shape[:2]))
    for name, first_color in (('old_seen', 59), ('tail_held', 63)):
        panel = panels[name]
        panel_x = panel['x'].numpy()
        colors = islice(permutations(range(first_color, first_color + 8), 4), data.EVAL_ROWS)
        panel_x[..., 7:32:8] = np.array(list(colors))
        panel['pos'], panel['y'] = data.select_rows(panel_x, aliases, np.arange(4)[:, None])
    tail = panels['tail_held']['x'].numpy()
    for e in range(1, 4):
        base.set_cues(tail[e], np.resize(data.pool(pairs, e, True), data.EVAL_ROWS))
    saved = x.clone()
    stream, evaluation, offline = study.make_task(x, panels, pairs, aliases, 27)
    words, labels = (part.numpy() for part in stream)
    torch.testing.assert_close(x, saved, atol=0, rtol=0)
    np.testing.assert_array_equal(words[..., :42], x[study.qr.JOINT:, :, :42])
    np.testing.assert_array_equal(words[..., 44:], x[study.qr.JOINT:, :, 44:])
    ids = data.pair_ids(words)
    np.testing.assert_array_equal(ids, offline['pair'])
    mask = offline['rule'] != 0
    assert (mask.sum(1) == 2).all()
    assert np.all(ids[np.arange(data.REVIEW)[:, None], offline['slots']] == offline['taught'])
    assert np.isin(ids[~mask], offline['background']).all()
    replay = np.random.default_rng()
    replay.bit_generator.state = offline['noise_state']
    expected_clean = data.select_rows(words, aliases, offline['rule'])[1]
    expected_y, expected_redraw = data.corrupt(expected_clean, replay)
    np.testing.assert_array_equal(expected_y, labels)
    np.testing.assert_array_equal(expected_redraw, offline['redrawn'])
    for pair, rule in zip(offline['taught'], offline['rules'], strict=True):
        assert pairs['pair_e'].ravel()[pair] == 0 and not pairs['pair_held'].ravel()[pair]
        a, b = divmod(pair, study.WORDS)
        for panel, shared, balance in (('taught', 2, 384), ('novel', 0, 96), ('overlap', 1, 96)):
            inputs, clean = evaluation[panel, rule]
            keys, counts = np.unique(data.pair_ids(inputs), return_counts=True)
            first, second = np.divmod(keys, study.WORDS)
            assert np.all((first == a).astype(int) + (second == b) == shared)
            assert np.all(pairs['class_a'][first] == pairs['class_a'][a])
            assert np.all(pairs['class_b'][second] == pairs['class_b'][b])
            assert np.all(counts == balance)
            if panel != 'taught':
                assert not np.isin(keys, ids).any()
            np.testing.assert_array_equal(clean, data.select_rows(inputs, aliases, rule)[1])
        local_x, local_y = evaluation['novel_local', rule]
        assert local_x is evaluation['novel', rule][0]
        np.testing.assert_array_equal(local_y, data.select_rows(local_x, aliases, 0)[1])
    stable = data.pair_ids(evaluation['stable', 0][0])
    assert pairs['pair_held'].ravel()[stable].all() and not np.isin(stable, ids).any()
    for e in range(1, 4):
        np.testing.assert_array_equal(evaluation['old_tail', e][0], tail[e])
    broken = dict(panels, old_seen=dict(panels['old_seen']))
    broken['old_seen']['x'] = panels['old_seen']['x'].clone()
    broken['old_seen']['x'][0, 0] = x[-1, 0]
    bad_pos, bad_y = data.select_rows(broken['old_seen']['x'].numpy(), aliases, np.arange(4)[:, None])
    broken['old_seen'].update(pos=bad_pos, y=bad_y)
    with pytest.raises(AssertionError):
        study.make_task(x, broken, pairs, aliases, 27)


def test_history_queries_only_observed_pairs_and_shuffles_independent_sides():
    model, _ = study.agg.fork(warmed(), 19, parts='k')
    x = torch.zeros(study.qr.JOINT, study.data.BATCH, 45, dtype=torch.long)
    x[..., 42:44] = torch.tensor([71, 83])
    x[:, 1, 42:44] = torch.tensor([72, 85])
    x[:, 2:4, 42:44] = torch.tensor([71, 84])
    calls = []
    with torch.no_grad():
        model.gate.head.weight.zero_()
        model.gate.head.bias.copy_(torch.tensor([1., -1., 2., 0.]))
    hook = model.gate.register_forward_pre_hook(lambda module, args: calls.append(args[0].clone()))
    try:
        counts, tables, audit = study.history_profiles(model, x, 4, study.ARMS)
    finally:
        hook.remove()
    assert len(calls) == 1
    a, b = counts.ne(0).nonzero(as_tuple=True)
    torch.testing.assert_close(calls[0], model.A[a] * model.B[b])
    assert audit['history_gate_rows'] == 3
    assert counts[0, 0] == study.qr.JOINT * (study.data.BATCH - 3)
    expected = model.A.new_zeros(study.WORDS, study.WORDS, study.ROUTES)
    expected[a, b] = study.old_gate(model, a, b).detach().exp() - .25
    for i, grid in enumerate((expected, expected.transpose(0, 1))):
        rows = F.normalize(grid.flatten(1))
        torch.testing.assert_close(tables['function'][i], rows)
        torch.testing.assert_close(tables['shuffled'][i], rows[audit['shuffle_orders'][i]])
        assert not rows[3:].count_nonzero()
    generator = torch.Generator().manual_seed(4 + study.SHUFFLE_SEED)
    assert audit['shuffle_orders'] == [torch.randperm(study.WORDS, generator=generator).tolist() for _ in range(2)]
    prior = study.old_gate(model, *study.cue_ids(x[0]))
    for arm in study.ARMS[1:]:
        phi = study.features(model, tables, x[0], prior, arm)
        assert phi.shape == (study.data.BATCH, study.WIDTH) and not phi.requires_grad
        assert phi.norm(dim=1).le(1 + 1e-6).all()
    with pytest.raises(AssertionError):
        study.history_profiles(model, x[:-1], 4, ('function',))


def test_likelihood_gradient_is_full_batch_and_only_open_omits_public_factor():
    prior = torch.tensor([[2., 0., 1., -1.], [0., 2., 1., -1.]]).log_softmax(-1)
    phi = torch.arange(2 * study.WIDTH, dtype=torch.float32).view(2, -1) / study.WIDTH
    logits = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(19)).requires_grad_()
    y = torch.tensor([3, 8])
    teacher = study.base.teacher_targets(logits, y, 'likelihood')
    likelihood = logits.detach().softmax(-1)[torch.arange(2), :, y]
    torch.testing.assert_close(teacher, likelihood / likelihood.sum(1, keepdim=True))
    assert not teacher.requires_grad
    for arm in ('function', 'open'):
        w = torch.zeros(4, study.WIDTH, requires_grad=True)
        torch.testing.assert_close(study.gate_scores(prior, phi, w, arm), prior, atol=0, rtol=0)
        loss = study.update_loss(None, prior, phi, w, arm, y, teacher)
        grad, = torch.autograd.grad(loss, w)
        error = prior.exp() - teacher
        if arm != 'open':
            error *= prior[:, :1].exp()
        torch.testing.assert_close(grad, error.T @ phi / len(y))
    assert logits.grad is None


def test_single_reads_blended_k_and_adam_leaves_the_old_model_frozen():
    model, _ = study.agg.fork(warmed(), 19, parts='k')
    training, _, _, _ = task_fixture()
    x, y = training[0][0], training[1][0]
    with torch.no_grad():
        model.K.copy_(model.K.new_tensor([1., 0., -2., 1.])[:, None].expand_as(model.K))
        model.gate.head.weight.zero_()
        model.gate.head.bias.zero_()
        model.V.copy_(torch.eye(study.data.COLORS, dtype=model.V.dtype))
        inputs = study.blend_inputs(model, x)
        f, keys, _ = inputs
        # A change in the blended gain moves the target row's score relative to the mean.
        model.W.copy_(torch.outer(f[0], keys[0, 0] - keys[0].mean(0)))
    model.requires_grad_(False)
    prior, _ = study.read_branches(model, x)
    blended = study.blended_logits(model, inputs, prior)
    expected, _ = study.agg.predict(model, x, 'channels', 'k')
    torch.testing.assert_close(blended, expected, atol=0, rtol=0)
    weight = torch.nn.Parameter(torch.zeros(study.ROUTES, study.WIDTH, dtype=model.K.dtype))
    phi = torch.ones(len(x), study.WIDTH, dtype=model.K.dtype) / study.WIDTH ** .5
    optimizer = torch.optim.Adam([weight], lr=.03, betas=study.BETAS, eps=study.EPS, foreach=False)
    baseline = study.qr.weights_hash(model)
    loss = study.update_loss(model, prior, phi, weight, 'single', y, inputs=inputs)
    torch.testing.assert_close(loss, F.cross_entropy(expected, y))
    loss.backward()
    gradient = weight.grad.clone()
    assert torch.isfinite(gradient).all() and gradient.count_nonzero()
    optimizer.step()
    torch.testing.assert_close(weight, -.03 * gradient / (gradient.abs() + study.EPS))
    assert optimizer.state[weight]['step'].item() == 1
    assert study.qr.weights_hash(model) == baseline and all(p.grad is None for p in model.parameters())


def test_world_shares_current_teacher_and_novel_predictions(monkeypatch):
    model, _ = study.agg.fork(warmed(), 19, parts='k')
    training, panels, _, _ = task_fixture()
    source = panels['tail_held']
    words = source['x'][1].numpy()
    clean, local = source['y'][1], source['y'][0]
    evaluation = {('novel', 1): (words, clean), ('novel_local', 1): (words, local)}
    batches = training[0][-2:], training[1][-2:]
    original = study.read_branches
    calls = []

    def read(model, x):
        calls.append(len(x))
        return original(model, x)

    def digest(*arrays):
        return sha256(b''.join(array.tobytes() for array in arrays)).hexdigest()

    monkeypatch.setattr(study, 'read_branches', read)
    monkeypatch.setattr(study, 'MARKS', (0, 1, 2))
    arms, rates = ('freeze', 'function', 'identity', 'single'), (.03, .10)
    rows, audit = study.train_world(model, training[0][:study.qr.JOINT], batches, evaluation, 4, arms, rates, digest)
    assert calls == [384, 64, 64]
    assert len(rows['updates']) == 1 + 2 * 3 * 2
    assert len(audit['initial_reader_sha256']) == 1
    for panel in ('novel', 'novel_local'):
        initial = [row for row in rows['curves'] if row['panel'] == panel and row['update'] == 0]
        assert len(initial) == 7 and len({row['accuracy'] for row in initial}) == 1
        assert len({row['nll'] for row in initial}) == 1
    assert all(row['teacher_reads_per_example'] == 4 for row in rows['batch_cache'])
    assert all(row['adam_step'] == row['update'] for row in rows['updates'])
    assert all(row['uncached_forward_mac'] > row['cached_forward_mac'] for row in rows['updates'] if row['n'])
    assert study.parse_args(['profile', '--archive', 'q30cheap', '--worlds', '4', '--arms', 'function',
                             '--rates', '.03', '1']).rates == [.03, 1.]
    assert study.base.parse_args(['legacy', '--worlds', '4']).study == 'old'


def test_revise_cli_keeps_old_defaults_and_explicit_grid():
    command = ['profile', '--archive', 'q30cheap', '--worlds', '4']
    assert study.parse_args(command).arms == study.ARMS
    assert study.parse_args([*command, '--arms', 'single']).arms == ['single']
    revise = [*command, '--study', 'revise']
    assert study.parse_args(revise).arms == study.REVISE_ARMS
    assert study.parse_args([*revise, '--arms', 'identity__none', 'freeze']).arms == ['identity__none', 'freeze']
    for args in ([*command, '--arms', 'identity__none'], [*revise, '--arms', 'single']):
        with pytest.raises(SystemExit):
            study.parse_args(args)


def test_revise_calibration_preserves_hard_winner_and_uses_raw_public_scale():
    # Uniform smoothing rounds the tiny lead of route 1 away in float32.
    prior = torch.full((2, 4), -.0).log_softmax(-1)
    prior[0] = torch.tensor([-1.3602436780929565, -1.360243558883667, -1.4130418300628662, -1.4130418300628662])
    prior[1] = torch.tensor([-1., 2., 0., -2.]).log_softmax(-1)
    blended_prior = study.base_prior(prior, 'temper')
    assert (.9 * prior.double().exp() + .025).log().float()[0].argmax().item() == 0
    for method in study.METHODS:
        calibrated = study.base_prior(prior, method)
        torch.testing.assert_close(calibrated.argmax(-1), prior.argmax(-1), atol=0, rtol=0)
        if method != 'repair':
            assert (calibrated.topk(2).values.diff(dim=-1) < 0).all()
    torch.testing.assert_close(blended_prior.exp(), .9 * prior.exp() + .025)
    flat = study.base_prior(prior, 'flat')
    torch.testing.assert_close(flat.exp(), torch.tensor([[.1, .7, .1, .1]]).expand_as(prior))
    phi = torch.ones(2, study.WIDTH)
    weight = torch.full((study.ROUTES, study.WIDTH), .01)
    residual = F.linear(phi, weight)
    for method in ('temper', 'repair', 'both', 'flat', 'none', 'blend'):
        calibrated = study.base_prior(prior, method)
        got = study.gate_scores(prior, phi, weight, f'identity__{method}', calibrated=calibrated)
        scale = 1 if method == 'none' else prior[:, :1].exp()
        torch.testing.assert_close(got, calibrated + scale * residual)


def test_repair_credit_anchors_only_ineligible_examples():
    # Row 0 can be repaired. Row 1 already succeeds. In row 2 the likelihood winner misses.
    logits = torch.tensor([[[.1, .8, .1], [.8, .1, .1], [.2, .7, .1], [.3, .4, .3]],
                           [[.7, .2, .1], [.8, .1, .1], [.2, .7, .1], [.3, .4, .3]],
                           [[.1, .8, .1], [.4, .3, .3], [.45, .5, .05], [.3, .4, .3]]]).log().requires_grad_()
    prior = torch.tensor([3., 1., 0., 2.]).log_softmax(-1).expand(3, -1).requires_grad_()
    y = torch.zeros(3, dtype=torch.long)
    likelihood, eligible = study.repair_signal(prior, logits, y)
    assert eligible.tolist() == [True, False, False]
    for method in ('temper', 'repair', 'both', 'flat', 'none'):
        calibrated = study.base_prior(prior, method)
        credit = study.revise_credit(prior, calibrated, likelihood, eligible, method)
        assert not credit.requires_grad
        torch.testing.assert_close(credit[0], likelihood[0])
        if method == 'temper':
            torch.testing.assert_close(credit, likelihood, atol=0, rtol=0)
        else:
            anchor = prior.exp() if method == 'repair' else calibrated.softmax(-1)
            torch.testing.assert_close(credit[1:], anchor[1:], atol=0, rtol=0)


def test_revise_world_preserves_initial_hard_predictions_and_logs_credit():
    model, _ = study.agg.fork(warmed(), 19, parts='k')
    training, panels, _, _ = task_fixture()
    source = panels['tail_held']
    panel = {('novel', 1): (source['x'][1].numpy(), source['y'][1])}
    arms = ('freeze', *(f'identity__{method}' for method in study.METHODS))
    rows, _ = study.train_world(model, training[0][:study.qr.JOINT], (training[0][-1:], training[1][-1:]),
                                panel, 4, arms, (.03,), lambda *arrays: 'fixture', study='revise')
    initial = [row for row in rows['curves'] if row['update'] == 0]
    assert len(initial) == len(arms)
    for field in ('accuracy', 'nll', 'target_probability'):
        assert len({row[field] for row in initial}) == 1
    assert initial[0]['prior_0'] != next(row['prior_0'] for row in initial if row['arm'] == 'identity__temper')
    assert len(rows['batch_cache']) == 1 and rows['batch_cache'][0]['teacher_reads_per_example'] == 4
    by_arm = {row['arm']: row for row in rows['updates']}
    for method in study.METHODS:
        row = by_arm[f'identity__{method}']
        if method == 'blend':
            assert row['repair_eligible'] is row['teacher_non_old_mass'] is None
        else:
            assert 0 <= row['repair_eligible'] <= study.data.BATCH
            assert 0 <= row['teacher_non_old_mass'] <= 1


def test_post_training_profiles_use_visible_features_and_report_ties():
    model, _ = study.agg.fork(warmed(), 19, parts='k')
    training, _, _, _ = task_fixture()
    with torch.no_grad():
        model.gate.head.weight.zero_()
        model.gate.head.bias.copy_(model.K.new_tensor([2., 1., 0., -1.]))
    mappings = [dict(world=4, panel=panel, rule=rule, pair=pair, past_count=count)
                for panel, rule, pair, count in (('taught', 2, 0, 8), ('taught', 3, 13, 9),
                                                 ('overlap', 2, 2, 0), ('novel', 3, 26, 0))]
    offline = dict(taught=[0, 13], rules=[2, 3])
    past = training[0][:study.qr.JOINT]
    history, _, _ = study.history_profiles(model, past, 4, ('identity__both',))
    rows, _ = study.profile_diagnostics(model, past, mappings, offline, 4,
                                       ('identity__both', 'identity__flat', 'scores__temper'))
    assert len(rows) == 2 * len(mappings)
    assert all(row['old_top1'] == 0 and row['old_log_gap'] == pytest.approx(1) for row in rows)
    identity = {row['panel']: row for row in rows if row['representation'] == 'identity'}
    assert identity['overlap']['dot_1'] == pytest.approx(.5)
    assert identity['overlap']['dot_2'] == 0 and identity['overlap']['correct_match'] is True
    assert identity['novel']['correct_match'] is None and identity['novel']['match_score'] == .5
    scores = [row for row in rows if row['representation'] == 'scores' and row['panel'] in ('novel', 'overlap')]
    assert all(row['dot_1'] == row['dot_2'] and row['match_score'] == .5 for row in scores)
    checked, _, _ = study.history_profiles(model, past, 4, ('identity__flat',))
    torch.testing.assert_close(checked, history, atol=0, rtol=0)
