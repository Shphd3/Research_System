import numpy as np
import pytest
import torch

import qk_aggregate as agg
import qk_aggregate_run as run
import qk_report as report
import qk_run as qr
from test_qk_aggregate import warmed
from test_qk_core import batch


def test_schedule_reuses_qk_ramp_and_review_freeze():
    cfg = dict(warm=dict(q=.02, v=.01), arm=dict(q=[0., .05, .05, .05], a=.036, v=.004,
                                                  ramp=.4, review='freeze_q'))
    original = run.native_schedule(cfg)
    assert original == run.update_schedule(cfg, .05, .036, .004)
    schedule = run.update_schedule(cfg, .03, .036, .004)
    assert len(schedule) == run.data.MIX + run.data.REVIEW
    assert schedule[0] == schedule[95] == dict(lr_q=(0., .03 * .4, .03 * .4, .03 * .4), lr_c=.036, lr_v=.004)
    assert schedule[96]['lr_q'] == [0., .03, .03, .03]
    assert schedule[run.data.MIX - 1]['lr_q'] == [0., .03, .03, .03]
    assert schedule[run.data.MIX] == schedule[-1] == dict(lr_q=0., lr_c=.036, lr_v=.004)
    expected = {panel: (qr.OLD_STEPS if panel == 'old_seen' else qr.BOUNDARIES) for panel in qr.PANELS}
    for panel, steps in expected.items():
        assert tuple(step for step in range(1, run.data.STEPS + 1) if panel in run.evaluation_panels(step)) == steps
    assert run.evaluation_panels(run.data.WARM) == qr.PANELS


def test_policy_specific_warm_point_and_joint_worst_function_enter_acceptance():
    points = {(step, panel, e): dict(n=run.data.EVAL_ROWS, accuracy=1., risk=.02, nll=report.ENTROPY + .02,
                                    attn_acc=1., attn_mass=.9)
              for step in qr.OLD_STEPS for panel in run.evaluation_panels(step) for e in range(4)}
    hits = np.ones((4, run.data.EVAL_ROWS), dtype=bool)
    correct = {(step, panel): hits for step in qr.BOUNDARIES for panel in qr.PANELS}
    passing = run.acceptance(points, correct)
    assert passing['strict'] and passing['confirm_k'] == 36
    assert passing['answer_count_at_k'] == (run.data.WARM + 36) * run.data.BATCH
    poor_start = dict(points)
    key = run.data.WARM, 'old_seen', 0
    poor_start[key] = dict(points[key], risk=report.WARM_R + .01)
    failing = run.acceptance(poor_start, correct)
    assert not failing['warm_ok'] and not failing['strict']
    assert failing['tail_only_confirm_k'] == 36 and failing['restricted_k'] == run.data.MIX
    bad_joint = dict(points)
    key = qr.JOINT, 'old_seen', 2
    bad_joint[key] = dict(points[key], accuracy=report.TAIL_ACC - .01)
    failing = run.acceptance(bad_joint, correct)
    assert failing['hit'] and failing['tail_post_ok'] and not failing['joint_ok'] and not failing['strict']


def test_combined_panel_scores_match_functionwise_expected_risk_and_confidence():
    model, _ = agg.fork(warmed(), 19)
    x, y = batch()
    panel = dict(x=x.reshape(4, -1, x.shape[-1]), y=y.reshape(4, -1).numpy(), pos=(y % 4).reshape(4, -1).numpy())
    for read in ('hard', 'scores', 'attention', 'probability', 'uniform'):
        rows, correct = run.score_panel(model, panel, read)
        for e, row in enumerate(rows):
            with torch.no_grad():
                logits, attention = agg.predict(model, panel['x'][e], read)
            clean, pos = panel['y'][e], panel['pos'][e]
            expected = run.data.expected_nll(logits.double().numpy(), clean).mean()
            probability = logits.double().softmax(-1).numpy()
            np.testing.assert_allclose(row['nll'], expected, rtol=0, atol=1e-13)
            np.testing.assert_allclose(row['risk'], expected - report.ENTROPY, rtol=0, atol=1e-13)
            np.testing.assert_allclose(row['confidence'], probability.max(-1).mean(), rtol=0, atol=1e-13)
            np.testing.assert_allclose(row['attn_mass'], attention.double().numpy()[np.arange(len(pos)), pos].mean(),
                                       rtol=0, atol=1e-13)
            np.testing.assert_array_equal(correct[e], logits.argmax(-1).numpy() == clean)
            assert row['n'] == len(clean)


def test_fork_is_exact_and_kinit_keeps_public_weights_and_fresh_state():
    warm = warmed()
    fork, _ = agg.fork(warm, 19, prior_tables=(warm.A * .9, warm.B * 1.1))
    baseline, baseline_state = run.new_arm(warm, fork, 19, 'prob')
    standard, _ = run.new_arm(warm, fork, 19, 'konly')
    changed, changed_state = run.new_arm(warm, fork, 19, 'kinit')
    again, _ = run.new_arm(warm, fork, 19, 'kinit')
    assert qr.weights_hash(baseline) == qr.weights_hash(standard) == qr.weights_hash(fork)
    assert qr.weights_hash(changed) == qr.weights_hash(again) != qr.weights_hash(fork)
    torch.testing.assert_close(changed.K[0], fork.K[0], atol=0, rtol=0)
    torch.testing.assert_close(changed_state.state_dict(), baseline_state.state_dict(), atol=0, rtol=0)
    split, _ = run.new_arm(warm, fork, 19, 'vonly')
    counts = run.parameter_counts(split, 'none', 'split', 'probability')
    assert counts['trainable_qk_params'] == 0 and counts['trainable_value_params'] == 3 * 16 * 16
    assert run.forward_mac(fork, 'probability', diagnostic=True) - run.forward_mac(fork, 'probability', diagnostic=False) == 16
    assert run.forward_mac(fork, 'probability', diagnostic=True) - run.forward_mac(fork, 'attention', diagnostic=True) == 3 * 4 * 16


def test_new_source_dataset_mappings():
    assert run.DATASETS == dict(q11b='v5a2', q12c='v5b2', q16a='v5c3',
                                q17sym='v5sym', q17dir='v5dir', q17rnd='v5rnd',
                                q20a='v5d4', q20sym='v5sym4', q20dir='v5dir4', q20rnd='v5rnd4',
                                q21a='v5e5', q22a='v5f6', q24a='v5e5')


def test_qk_initializations_match_the_seeded_fork_and_public_warm_score():
    warm = warmed().float()
    tables = warm.A.detach() * .9, warm.B.detach() * 1.1
    cfg = dict(seed=173201, arm=dict(mode='gain', spec=agg.SPEC),
               condition_init_sha256=run.st.prior.condition_hash(*tables))
    fork, fork_state = qr.start_arm(warm, cfg, prior_tables=tables)
    seed = cfg['seed'] + 700000
    x, y = batch()
    panel = dict(x=x.reshape(4, -1, x.shape[-1]), y=y.reshape(4, -1).numpy(),
                 pos=(y % 4).reshape(4, -1).numpy())
    public, _ = run.score_panel(fork, panel, 'pick0')
    default, default_state = run.new_arm(warm, fork, seed, 'prob')
    assert qr.weights_hash(default) == qr.weights_hash(fork)
    torch.testing.assert_close(default_state.state_dict(), fork_state.state_dict(), atol=0, rtol=0)

    kinit, _ = run.new_arm(warm, fork, seed, 'kinit')
    for name in ('prob', 'expected', 'channels', 'attention', 'scores'):
        identity, state = run.new_arm(warm, fork, seed, name, init='identity')
        weak, weak_state = run.new_arm(warm, fork, seed, name, init='weak')
        for model in (identity, weak):
            for key, tensor in fork.state_dict().items():
                current = model.state_dict()[key]
                if key in ('Q', 'K'):
                    current, tensor = current[0], tensor[0]
                torch.testing.assert_close(current, tensor, atol=0, rtol=0)
        for tensor in (identity.Q, identity.K):
            torch.testing.assert_close(tensor, torch.ones_like(tensor), atol=0, rtol=0)
        torch.testing.assert_close(weak.Q[1:], 1. + fork.Q[1:], atol=0, rtol=0)
        torch.testing.assert_close(weak.K[1:], 1. + kinit.K[1:], atol=0, rtol=0)
        for optimizer in (state, weak_state):
            torch.testing.assert_close(optimizer.state_dict(), fork_state.state_dict(), atol=0, rtol=0)
        for read in run.ARMS[name][3]:
            rows, _ = run.score_panel(identity, panel, read)
            np.testing.assert_allclose([rows[0][key] for key in ('accuracy', 'risk')],
                                       [public[0][key] for key in ('accuracy', 'risk')], atol=5e-6, rtol=0)


@pytest.mark.parametrize('init', run.CUE_INITIALIZATIONS)
def test_cue_init_preserves_native_gain_paths_and_training_accounting(init):
    warm = warmed()
    seed = 873301
    fork, _ = agg.fork(warm, seed)
    rng_state = torch.random.get_rng_state()
    for name in ('prob', 'qonly', 'kinit'):
        native, native_state = run.new_arm(warm, fork, seed, name)
        explicit, _ = run.new_arm(warm, fork, seed, name, init='native')
        arm, state = run.new_arm(warm, fork, seed, name, init=init)
        repeated, _ = run.new_arm(warm, fork, seed, name, init=init)
        assert qr.weights_hash(native) == qr.weights_hash(explicit)
        assert qr.weights_hash(arm) == qr.weights_hash(repeated) != qr.weights_hash(native)
        for field in native.state_dict().keys() - {'A', 'B'}:
            torch.testing.assert_close(arm.state_dict()[field], native.state_dict()[field], rtol=0, atol=0)
        torch.testing.assert_close(state.state_dict(), native_state.state_dict(), rtol=0, atol=0)
        read, parts, value, _ = run.ARMS[name]
        assert run.parameter_counts(arm, parts, value, read) == run.parameter_counts(native, parts, value, read)
        assert run.forward_mac(arm, read, diagnostic=False) == run.forward_mac(native, read, diagnostic=False)
        assert run.cue_setup_mac(native, 'native') == 0
        width, rows = arm.B.shape[1], arm.B.shape[0]
        qr_mac = 4 * width * (width + 1) * (width - 1) // 3
        expected = {'bothperm': 0, 'rightperm': 0, 'bothrot': qr_mac + 2 * rows * width**2,
                    'rightrot': qr_mac + rows * width**2}[init]
        assert run.cue_setup_mac(arm, init) == expected
    assert torch.equal(torch.random.get_rng_state(), rng_state)


@pytest.mark.parametrize('init', run.CUE_INITIALIZATIONS)
def test_cue_init_preserves_synonym_geometry_and_controls_reversal(init):
    warm = warmed().double()
    seed = 19
    table = warm.A.detach()
    fork, _ = agg.fork(warm, seed, prior_tables=(table, table))
    arm, _ = run.new_arm(warm, fork, seed, 'qonly', init=init)
    both = init.startswith('both')
    for transformed in (arm.A, arm.B):
        torch.testing.assert_close(transformed @ transformed.T, table @ table.T, atol=1e-10, rtol=1e-10)
    left_right = arm.A @ arm.B.T
    if both:
        torch.testing.assert_close(left_right, table @ table.T, atol=1e-10, rtol=1e-10)
    else:
        torch.testing.assert_close(arm.A, table, atol=0, rtol=0)
        assert not torch.allclose(left_right, table @ table.T)
    forward = arm.A[0] * arm.B[1]
    reverse = arm.A[1] * arm.B[0]
    if both:
        torch.testing.assert_close(forward, reverse, atol=0, rtol=0)
    else:
        assert not torch.allclose(forward, reverse)
    if init.endswith('perm'):
        width = table.shape[1]
        rng = torch.Generator(device='cpu').manual_seed(seed + 2_000_119)
        order = torch.randperm(width, generator=rng, device='cpu')
        permutation = torch.empty_like(order)
        permutation[order] = order.roll(1)
        assert not (permutation == torch.arange(width)).any()
        torch.testing.assert_close(arm.B, table[:, permutation], atol=0, rtol=0)
    else:
        rng = torch.Generator(device='cpu').manual_seed(seed + 2_000_119)
        width = table.shape[1]
        q, r = torch.linalg.qr(torch.randn((width, width), generator=rng, device='cpu', dtype=table.dtype))
        signed_q = q * torch.where(r.diagonal() < 0, -1, 1)
        torch.testing.assert_close(arm.B, table @ signed_q, atol=0, rtol=0)


@pytest.mark.parametrize('init', run.CUE_INITIALIZATIONS)
def test_cue_init_keeps_public_read_and_gate_uses_visible_cues(init):
    warm = warmed()
    seed = 19
    fork, _ = agg.fork(warm, seed)
    arm, _ = run.new_arm(warm, fork, seed, 'kinit', init=init)
    with torch.no_grad():
        for model in (fork, arm):
            head = model.gate.head
            head.weight.zero_()
            head.bias.copy_(head.bias.new_tensor([4., 0., 0., 0.]))
    x, _ = batch()
    native_gate = agg.latent._inputs(fork, x, None)[0]
    new_gate = agg.latent._inputs(arm, x, None)[0]
    assert not native_gate.argmax(-1).any()
    torch.testing.assert_close(new_gate.argmax(-1), native_gate.argmax(-1), atol=0, rtol=0)
    torch.testing.assert_close(agg.predict(arm, x, 'hard', 'k'), agg.predict(fork, x, 'pick0'), atol=0, rtol=0)
    with torch.no_grad():
        arm.gate.head.weight[1].fill_(.25)
    changed = x.clone()
    changed[:, 44] += 1
    expected = arm.gate(arm.A[x[:, 42] - 71] * arm.B[x[:, 43] - 83]).log_softmax(-1)
    torch.testing.assert_close(agg.latent._inputs(arm, changed, None)[0], expected, atol=0, rtol=0)


@pytest.mark.parametrize('init', run.CUE_INITIALIZATIONS)
def test_cue_init_requires_explicit_supported_training_arms(init):
    run.validate_initialization('train', ['prob', 'qonly', 'kinit'], init)
    for operation, arms in (('train', None), ('intervene', None), ('intervene', ['qonly']),
                            ('train', ['konly']), ('train', ['prob', 'vonly']), ('train', ['channels'])):
        with pytest.raises(AssertionError, match='explicit --arms'):
            run.validate_initialization(operation, arms, init)
    with pytest.raises(AssertionError):
        run.new_arm(None, None, 19, 'vonly', init=init)
    run.validate_initialization('train', None, 'native')
    run.validate_initialization('intervene', None, 'native')
    run.validate_initialization('train', ['channels'], 'identity')
    with pytest.raises(AssertionError):
        run.validate_initialization('train', ['kinit'], 'weak')


@pytest.mark.parametrize('write', ['private', 'both', 'rotated', 'mass'])
def test_selective_write_requires_explicit_single_side_training_arms(write):
    for arms in (['qonly'], ['kinit'], ['qonly', 'kinit']):
        run.validate_write('train', arms, write)
    for operation, arms in (('train', None), ('train', ['konly']), ('train', ['kinit', 'prob']),
                            ('intervene', None), ('intervene', ['qonly'])):
        with pytest.raises(AssertionError, match='explicit --arms'):
            run.validate_write(operation, arms, write)
    run.validate_write('train', None, 'all')
    run.validate_write('intervene', None, 'all')
    with pytest.raises(AssertionError):
        run.validate_write('train', ['qonly'], 'unknown')


@pytest.mark.parametrize('init', agg.W_INITIALIZATIONS)
def test_private_match_requires_explicit_supported_training_arms(init):
    assert init in run.INITIALIZATIONS
    for arms in (['qonly'], ['kinit'], ['qonly', 'kinit']):
        run.validate_initialization('train', arms, init)
    for operation, arms in (('train', None), ('train', []), ('train', ['qonly', 'prob']),
                            ('train', ['konly']), ('intervene', ['qonly'])):
        with pytest.raises(AssertionError, match='explicit --arms'):
            run.validate_initialization(operation, arms, init)


@pytest.mark.parametrize('name', ['qonly', 'kinit'])
def test_private_match_exact_initial_predictions_cost_and_checkpoint(tmp_path, name):
    warm = warmed().float()
    fork, fork_state = agg.fork(warm, 19)
    x, _ = batch()
    panels = {'old_seen': {'x': x.reshape(4, -1, x.shape[-1])}}
    baseline, _ = run.new_arm(warm, fork, 19, name, init='wbase')
    native, _ = run.new_arm(warm, fork, 19, name)
    read, parts, value, _ = run.ARMS[name]
    original = run.parameter_counts(native, parts, value, read)
    rng = torch.random.get_rng_state()
    hashes = set()
    initializations = tuple(init for init in agg.W_INITIALIZATIONS if init != 'wblank')
    for init in initializations:
        model, state = run.new_arm(warm, fork, 19, name, init=init)
        assert not getattr(model, parts.upper())[1:].count_nonzero()
        assert 'Wprivate' in dict(model.named_buffers()) and 'Wprivate' not in dict(model.named_parameters())
        torch.testing.assert_close(model.W, fork.W, atol=0, rtol=0)
        torch.testing.assert_close(state.state_dict(), fork_state.state_dict(), atol=0, rtol=0)
        run.verify_private_match_start(model, fork, panels, parts)
        torch.testing.assert_close(agg.predict(model, x, 'probability', parts),
                                   agg.predict(baseline, x, 'probability', parts), atol=0, rtol=0)
        assert run.parameter_counts(model, parts, value, read) == dict(
            original, stored_params=original['stored_params'] + model.W.numel())
        for policy in ('hard', 'pick0', read):
            assert run.forward_mac(model, policy, diagnostic=False) == run.forward_mac(native, policy, diagnostic=False)
        path = tmp_path / f'{init}.pt'
        stamp = run.checkpoint(path, model, state, {'init': init}, run.data.WARM)
        saved = torch.load(path, weights_only=True)
        repeated, _ = run.new_arm(warm, fork, 19, name, init=init)
        assert qr.weights_hash(repeated) == stamp
        repeated.load_state_dict(saved['model'], strict=True)
        assert qr.weights_hash(repeated) == stamp == saved['weights_sha256'] == saved['canonical_sha256']
        hashes.add(stamp)
    assert len(hashes) == len(initializations)
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_private_match_permutations_ranks_and_energy():
    warm = warmed()
    fork, _ = agg.fork(warm, 19)
    models = {init: run.new_arm(warm, fork, 19, 'qonly', init=init)[0]
              for init in agg.W_INITIALIZATIONS if init != 'wblank'}
    W = fork.W
    torch.testing.assert_close(models['wbase'].Wprivate, W, atol=0, rtol=0)
    spectrum = torch.linalg.svdvals(W)
    for init, model in models.items():
        torch.testing.assert_close(model.Wprivate.norm(), W.norm())
        if init in ('wperm', 'wsign'):
            torch.testing.assert_close(torch.linalg.svdvals(model.Wprivate), spectrum)
    rng = torch.Generator(device='cpu').manual_seed(models['wperm'].private_match_settings['w_seed'])
    rows, columns = (torch.randperm(size, generator=rng) for size in W.shape)
    torch.testing.assert_close(models['wperm'].Wprivate, W[rows[:, None], columns], atol=0, rtol=0)
    top = models['wtop4'].Wprivate
    torch.testing.assert_close(models['wtop4perm'].Wprivate, top[rows[:, None], columns], atol=0, rtol=0)
    assert torch.linalg.matrix_rank(top) == 4
    assert torch.linalg.matrix_rank(models['wdrop4'].Wprivate) == warm.width - 4
    retained = float(spectrum[:4].square().sum() / spectrum.square().sum())
    for init in ('wtop4', 'wtop4perm', 'wdrop4'):
        fraction = models[init].private_match_settings['w_energy_fraction_kept']
        assert fraction == pytest.approx(1 - retained if init == 'wdrop4' else retained)


def test_free_lr_requires_matched_private_training_options():
    for init in agg.W_INITIALIZATIONS:
        for write in ('all', 'both'):
            run.validate_free_lr('train', ['qonly', 'kinit'], init, write, .03, .02)
    run.validate_free_lr('intervene', None, 'native', 'all', 0., 0.)
    for operation, arms, init, write, lr, free_lr in (
        ('intervene', None, 'wbase', 'all', .03, .02),
        ('train', None, 'wbase', 'all', .03, .02),
        ('train', ['prob'], 'wbase', 'all', .03, .02),
        ('train', ['qonly'], 'native', 'all', .03, .02),
        ('train', ['qonly'], 'wbase', 'private', .03, .02),
        ('train', ['kinit'], 'wperm', 'both', 0., .02),
        ('train', ['qonly'], 'wblank', 'all', .03, 0.),
        *(('train', ['qonly'], 'wbase', 'all', .03, rate) for rate in (-.01, float('nan'), float('inf'))),
    ):
        with pytest.raises(AssertionError):
            run.validate_free_lr(operation, arms, init, write, lr, free_lr)


@pytest.mark.parametrize('name', ['qonly', 'kinit'])
@pytest.mark.parametrize('init', ['wbase', 'wblank'])
def test_free_match_budget_initial_identity_and_strict_resume(tmp_path, name, init):
    warm = warmed()
    fork, _ = agg.fork(warm, 19)
    x, y = batch()
    model, state = run.new_arm(warm, fork, 19, name, init=init, free_lr=.02)
    baseline, _ = run.new_arm(warm, fork, 19, name, init='wbase')
    read, parts, value, _ = run.ARMS[name]
    panels = {'old_seen': {'x': x.reshape(4, -1, x.shape[-1])}}
    run.verify_private_match_start(model, fork, panels, parts)
    old = run.parameter_counts(baseline, parts, value, read)
    current = run.parameter_counts(model, parts, value, read)
    dense = 3 * 32 * 24
    frozen = old['trainable_qk_params'] if init == 'wblank' else 0
    assert current['params'] == old['params'] + dense
    assert current['stored_params'] == old['stored_params'] + dense == sum(t.numel() for t in model.state_dict().values())
    assert current['trainable_condition_params'] == old['trainable_condition_params']
    assert current['trainable_params'] == model.budget()['trainable_parameters'] == old['trainable_params'] + dense - frozen
    assert current['trainable_d_params'] == dense and current['nonfunctional_private_gain_slots'] == frozen
    for policy, reads in (('hard', 1), ('pick0', 1), ('probability', 4)):
        assert run.forward_mac(model, policy, diagnostic=False) == (
            run.forward_mac(baseline, policy, diagnostic=False) + reads * (32 * 24 + 4 * 24))
    options = dict(rates=agg.RATES, read=read, parts=parts, write='both')
    agg.step(model, state, x, y, **options)
    path = tmp_path / 'joint.pt'
    stamp = run.checkpoint(path, model, state, dict(init=init, free_lr=.02), run.qr.JOINT)
    saved = torch.load(path, weights_only=True)
    restored, restored_state = run.new_arm(warm, fork, 19, name, init=init, free_lr=.02)
    restored.load_state_dict(saved['model'], strict=True)
    restored_state.load_state_dict(saved['optimizer'], strict=True)
    assert qr.weights_hash(restored) == saved['weights_sha256'] == stamp
    assert qr.weights_hash(restored, canonical=True) == saved['canonical_sha256']
    torch.testing.assert_close(restored_state.state_dict(), state.state_dict(), atol=0, rtol=0)
    expected = agg.step(model, state, x, y.roll(1), **options)
    actual = agg.step(restored, restored_state, x, y.roll(1), **options)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert qr.weights_hash(restored) == qr.weights_hash(model)
    torch.testing.assert_close(restored_state.state_dict(), state.state_dict(), atol=0, rtol=0)
