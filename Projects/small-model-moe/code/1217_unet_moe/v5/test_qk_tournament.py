from copy import deepcopy

import numpy as np
import pytest
import torch

import qk_tournament as t
from test_qk_core import batch


RATES = dict(lr_q=(0., .08, .08, .08), lr_c=.036, lr_v=.004)


def same(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.fixture
def fork():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        warm = t.qr.core.Head(32, 32, dtype=torch.float32)
    tables = warm.A.detach() + .3, warm.B.detach() - .4
    return warm, t.afree_fork(warm, 700073, tables)


def stream(x, y, step):
    group = torch.arange(len(x)) % 4
    return tuple(field.unsqueeze(0).expand(step, *field.shape) for field in (x, y, group, group.roll(1)))


@pytest.mark.parametrize('mode', t.MODES)
def test_start_is_exact_on_common_public_path(fork, mode):
    warm, afree = fork
    model, adam = t.start(warm, afree, 700073, mode)
    x, _ = batch()
    initial = t.direct.prior.condition_hash(afree.A, afree.B)
    t.verify_start(model, afree, {'old_seen': {'x': x.reshape(4, -1, x.shape[-1])}}, mode, initial)
    model.verify_base(warm)
    assert all(not value.any() for value in adam.buffers())
    assert model.A.data_ptr() != afree.A.data_ptr()
    if mode == 'four':
        same(model.state_dict(), afree.state_dict())
        assert not torch.equal(model.Q[0], model.Q[1])
    elif mode in t.NEAR_K:
        original, _ = t.ar.new_arm(warm, afree, 700073, 'kinit', init='native')
        same(model.state_dict(), original.state_dict())
        assert not torch.equal(model.K[1:], torch.ones_like(model.K[1:]))
    else:
        same((model.Q, model.K), (torch.ones_like(model.Q), torch.ones_like(model.K)))


@pytest.mark.parametrize('mode', tuple(mode for mode in t.MODES if mode != 'kclean'))
def test_training_matches_native_and_deploys_only_hard(fork, mode):
    warm, afree = fork
    model, adam = t.start(warm, afree, 700073, mode)
    reference, reference_adam = deepcopy(model), deepcopy(adam)
    feedback = t.make_feedback(model, mode)
    x, y = batch()
    step = t.data.WARM + 1
    training = stream(x, y, step)
    row, _ = t.update(model, adam, mode, feedback, training, step, RATES)
    read, parts, _, write = t.DESIGNS[mode]
    if mode == 'four':
        expected = t.gain.step(reference, reference_adam, x, y, **RATES)
    elif mode in t.CHANNEL_FEEDBACK:
        history = (t.clock.TrainingFeedback('none', feedback.probe_mac) if mode == 'zsingle'
                   else t.clock.fb.RecentFeedback('recent', 'cpu', feedback.probe_mac))
        expected = t.clock.fb.step(reference, reference_adam, x, y, rates=RATES, number=step, feedback=history)
    else:
        expected = t.agg.step(reference, reference_adam, x, y, rates=RATES, read=read, parts=parts, write=write)
    assert row['loss'] == float(expected['loss']) and row['condition_steps'] == 1
    assert row['qk_steps'] == [0, 1, 1, 1] and row['value_steps'] == 1
    same(model.state_dict(), reference.state_dict())
    same(adam.state_dict(), reference_adam.state_dict())
    if mode in t.NEAR_K:
        same(model.Q, afree.Q)
    else:
        same(model.Q if parts == 'k' else model.Q[:1], torch.ones_like(model.Q if parts == 'k' else model.Q[:1]))
    same(model.K[0], afree.K[0])
    same(t.hard(model, x, mode), t.agg.predict(model, x, 'hard', parts))
    budget = t.parameter_budget(model, mode, dict(q=.08, a=.036, v=.004))
    _, hard_ops = t.direct.compute.profile(lambda: t.hard(model, x, mode))
    with torch.no_grad():
        _, train_ops = t.direct.compute.profile(lambda: t.agg._read(model, x, read, parts, 'native'))
    assert hard_ops['mac'] == len(x) * budget['forward_mac_per_example']
    assert train_ops['mac'] == len(x) * budget['train_forward_mac_per_example']
    gains = 56 if mode == 'four' else 24
    assert budget['nominal_active_train_params'] - budget['nominal_active_params'] == 3 * gains
    assert budget['trainable_params'] == 3 * gains + model.budget()['condition_parameters'] + model.V.numel()
    assert budget['stored_params'] == sum(value.numel() for value in model.state_dict().values())
    assert t.parameter_budget(model, mode, dict(q=0., a=0., v=0.))['trainable_params'] == 0


@pytest.mark.parametrize(('mode', 'name', 'init', 'write'), (
    ('kguard', 'kanswer', 'identity', 'guard'), ('knear', 'kinit', 'native', 'both'),
))
def test_q30_four_read_guard_matches_original(fork, single_cpu_thread, mode, name, init, write):
    warm, afree = fork
    model, adam = t.start(warm, afree, 700073, mode)
    reference, ref_adam = t.ar.new_arm(warm, afree, 700073, name, init=init)
    same(model.state_dict(), reference.state_dict())
    same(adam.state_dict(), ref_adam.state_dict())
    assert t.make_feedback(model, mode) is None
    x, y = batch()
    x = x.clone()
    x[:, 42] = 71 + torch.arange(len(x)) % 2
    training = stream(x, y, t.data.WARM + 3)
    for k, case in enumerate(('native', 'mixed', 'none'), 1):
        if case != 'native':
            for reader in (model, reference):
                t.direct.compute.force_prior(reader, x, case)
        before = adam.condition_steps.item(), adam.qk_steps.tolist()
        row, _ = t.update(model, adam, mode, None, training, t.data.WARM + k, RATES)
        expected = t.agg.step(reference, ref_adam, x, y, rates=RATES, read='probability',
                              parts='k', value='shared', write=write)
        assert row['loss'] == float(expected['loss'])
        assert row['admitted'] == expected['admitted']
        assert row['errors'] is None and row['probed'] == row['recoverable'] == row['extra_forward_mac'] == 0
        assert row['value_steps'] == k
        if case == 'mixed':
            assert row['admitted'] == len(x) // 2
            assert row['condition_steps'] == before[0] + 1
        elif case == 'none':
            assert row['admitted'] == 0
            assert (row['condition_steps'], row['qk_steps']) == before
        same(model.state_dict(), reference.state_dict())
        same(adam.state_dict(), ref_adam.state_dict())


def test_kguard_nests_fourk_when_all_rows_are_admitted(fork, single_cpu_thread):
    warm, afree = fork
    guarded, guarded_adam = t.start(warm, afree, 700073, 'kguard')
    unguarded, unguarded_adam = t.start(warm, afree, 700073, 'fourk')
    x, y = batch()
    step = t.data.WARM + 1
    training = stream(x, y, step)
    for reader in (guarded, unguarded):
        t.direct.compute.force_prior(reader, x, 'all')
    actual, _ = t.update(guarded, guarded_adam, 'kguard', None, training, step, RATES)
    expected, _ = t.update(unguarded, unguarded_adam, 'fourk', None, training, step, RATES)
    assert actual == expected and actual['admitted'] == len(x)
    same(guarded.state_dict(), unguarded.state_dict())
    same(guarded_adam.state_dict(), unguarded_adam.state_dict())


@pytest.mark.parametrize('case', ('all', 'mixed', 'none'))
def test_kclean_changes_only_first_condition_credit(fork, single_cpu_thread, case):
    warm, afree = fork
    model, adam = t.start(warm, afree, 700073, 'kclean')
    guard, guard_adam = t.start(warm, afree, 700073, 'kguard')
    same(model.state_dict(), guard.state_dict())
    x, y = batch()
    x = x.clone()
    x[:, 42] = 71 + torch.arange(len(x)) % 2
    step = t.data.WARM + 1
    training = stream(x, y, step + 1)
    for reader in (model, guard):
        t.direct.compute.force_prior(reader, x, case)
    router = t.clock.smooth.router_snapshot(model)
    row, _ = t.update(model, adam, 'kclean', None, training, step, RATES)
    expected, _ = t.update(guard, guard_adam, 'kguard', None, training, step, RATES)
    assert row == expected and row['value_steps'] == 1
    assert row['admitted'] == {'all': len(x), 'mixed': len(x) // 2, 'none': 0}[case]
    assert row['condition_steps'] == int(case != 'none')
    same((model.Q, model.K, model.V), (guard.Q, guard.K, guard.V))
    same(t.clock.smooth.router_snapshot(model), router)
    for name, value in adam.state_dict().items():
        if name.startswith(('A_', 'B_', 'gate_weight_', 'gate_bias_')):
            assert not value.count_nonzero()
        else:
            same(value, guard_adam.state_dict()[name])
    assert all(not model.get_parameter(name)._backward_hooks for name in t.clock.ROUTER)
    # Compare update two from the same post-intervention state.
    t.direct.compute.force_prior(model, x, 'all')
    reference, state = deepcopy((model, adam))
    second, _ = t.update(model, adam, 'kclean', None, training, step + 1, RATES)
    expected, _ = t.update(reference, state, 'kguard', None, training, step + 1, RATES)
    assert second == expected and second['condition_steps'] == row['condition_steps'] + 1
    same(model.state_dict(), reference.state_dict())
    same(adam.state_dict(), state.state_dict())


def test_knearfree_uses_knear_fork_and_ignores_public_mask(fork, single_cpu_thread):
    warm, afree = fork
    near, near_adam = t.start(warm, afree, 700073, 'knear')
    free, free_adam = t.start(warm, afree, 700073, 'knearfree')
    same(near.state_dict(), free.state_dict())
    same(near_adam.state_dict(), free_adam.state_dict())
    initial_k = free.K.detach().clone()
    x, y = batch()
    step = t.data.WARM + 1
    training = stream(x, y, step)
    for reader in (near, free):
        t.direct.compute.force_prior(reader, x, 'none')
    left, _ = t.update(near, near_adam, 'knear', None, training, step, RATES)
    right, _ = t.update(free, free_adam, 'knearfree', None, training, step, RATES)
    assert left['admitted'] == left['condition_steps'] == 0
    assert right['admitted'] == len(x) and right['condition_steps'] == 1
    assert left['loss'] == right['loss'] and left['value_steps'] == right['value_steps'] == 1
    same(near.V, free.V)
    same(near.K, initial_k)
    assert not torch.equal(free.K, initial_k)


def test_q67_prefix_and_shadow_isolation(fork):
    warm, afree = fork
    models = {mode: t.start(warm, afree, 700073, mode) for mode in ('single', 'recent')}
    reference, adam = t.ar.new_arm(warm, afree, 700073, 'kblend', init='identity')
    scratch = deepcopy(reference)
    probe_mac = t.ar.forward_mac(reference, 'probability', diagnostic=False)
    native = t.clock.fb.RecentFeedback('recent', 'cpu', probe_mac)
    feedback = {mode: t.make_feedback(model, mode) for mode, (model, _) in models.items()}
    shadows = {mode: {policy: t.clock.GateShadow(model, alpha) for policy, alpha in t.clock.ALPHAS.items()}
               for mode, (model, _) in models.items()}
    x, y = batch()
    training = stream(x, y, t.data.WARM + t.clock.FIRST_PROBE)
    for k in (1, 2, t.clock.FIRST_PROBE - 1):
        step = t.data.WARM + k
        expected, _, _ = t.clock.replay.update(reference, adam, native, training[:2], step, RATES)
        for mode, (model, state) in models.items():
            before = state.condition_steps.item()
            row, _ = t.update(model, state, mode, feedback[mode], training, step, RATES)
            assert all(value == expected[key] for key, value in row.items() if key != 'errors')
            for shadow in shadows[mode].values():
                shadow.advance(before, row['condition_steps'])
                t.clock.deploy(scratch, model, shadow)
                t.hard(scratch, x, mode)
            same(model.state_dict(), reference.state_dict())
            same(state.state_dict(), adam.state_dict())
    for policy in t.clock.ALPHAS:
        same(shadows['single'][policy].tensors, shadows['recent'][policy].tensors)
    same(feedback['recent'].recent.exposures, native.exposures)
    same(feedback['recent'].recent.recent_bits, native.recent_bits)


@pytest.mark.parametrize('mode', ('single', 'zsingle'))
def test_guard_skip_advances_value_but_not_shadow(fork, mode):
    warm, afree = fork
    model, adam = t.start(warm, afree, 700073, mode)
    x, y = batch()
    step = t.data.WARM + 1
    training = stream(x, y, step + 1)
    feedback = t.make_feedback(model, mode)
    shadow = t.clock.GateShadow(model, .1)
    t.update(model, adam, mode, feedback, training, step, RATES)
    shadow.advance(0, 1)
    saved = deepcopy(shadow.tensors)
    t.direct.compute.force_prior(model, x, 'none')
    row, _ = t.update(model, adam, mode, feedback, training, step + 1, RATES)
    assert row['admitted'] == 0 and row['condition_steps'] == 1 and row['value_steps'] == 2
    assert shadow.advance(1, row['condition_steps']) == 0. and shadow.updates == 1
    same(shadow.tensors, saved)


def test_costs_at_both_inclusive_cutoffs_and_full(fork):
    _, model = fork
    shadows = {key: t.clock.GateShadow(model, alpha) for key, alpha in t.clock.ALPHAS.items()}
    shadow = shadows['event']
    shadow.init_seconds = {'router': 1.}
    shadow.seconds = [{'router': n} for n in (2., 0., 4.)]
    shadow.updates = 2
    trace = [dict(replay_seconds=10., probed=i, recoverable=int(i > 0), extra_forward_mac=100 * i,
                  gate_write=int(i != 1)) for i in range(3)]
    row = t.costs(1, 2, trace, 'event', shadows, (100., 500), (7, 80, 120, 5.), 3)
    assert row['seconds_at_k'] == 118. and row['seconds_at_terminal_review_k'] == 128.
    assert row['seconds_full'] == 142.
    assert row['forward_mac_at_terminal_review_k'] == 580 + 2 * t.data.BATCH * 3 + 100
    assert row['total_supervision_events_at_terminal_review_k'] == (t.data.WARM + 2) * t.data.BATCH + 8
    assert row['ema_updates_at_terminal_review_k'] == 1 and row['ema_updates_full'] == 2
    live = t.costs(1, 2, trace, 'live', shadows, (100., 500), (7, 80, 120, 5.), 3)
    assert live['seconds_at_terminal_review_k'] == 125. and live['ema_updates_full'] == 0
    assert live['forward_mac_full'] == row['forward_mac_full']


def test_hard_metrics_use_the_original_panels_and_capping():
    points = {(step, panel, e): dict(n=t.data.EVAL_ROWS, accuracy=1., risk=0., nll=t.report.ENTROPY,
                                     attn_acc=1., attn_mass=1.)
              for step in t.qr.OLD_STEPS for panel in t.ar.evaluation_panels(step) for e in range(4)}
    hits = {(step, panel): np.ones((4, t.data.EVAL_ROWS), dtype=bool)
            for step in t.qr.BOUNDARIES for panel in t.qr.PANELS}
    assert t.direct.quality(points, hits)['terminal_review_k'] == 36
    points[t.qr.JOINT + 1, 'old_seen', 1]['accuracy'] = 0.
    row = t.direct.quality(points, hits)
    assert row['restricted_k'] == 36 and row['terminal_review_k'] == t.data.MIX
    assert not row['terminal_review'] and row['old_held_post_accuracy'] == 1.


def test_recipe_and_source_contract():
    arms = [dict(label=mode, mode=mode, q=.08, a=.036, v=.004) for mode in t.MODES]
    assert t.validate_recipe(arms) == arms
    for bad in ([], [arms[0], arms[0]], [dict(arms[0], q=[.08])], [dict(arms[0], q=True)],
                [dict(arms[0], a=float('nan'))], [dict(arms[0], v=-1.)], [dict(arms[0], mode='shared')]):
        with pytest.raises(AssertionError):
            t.validate_recipe(bad)
    for label in ('shared', 'q66s0'):
        entry = dict(label=label, d=32, c=32, ramp=1, review='normal', prior=dict(kind='causal'))
        assert t.source_arm(dict(arms=[entry]), label) == entry
        with pytest.raises(AssertionError):
            t.source_arm(dict(arms=[dict(entry, review='freeze_q')]), label)


@pytest.fixture(scope='module')
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize('mode', t.MODES)
def test_train_arm_saves_both_endpoints_and_deployments(tmp_path, monkeypatch, fork, single_cpu_thread, mode):
    import universal as u

    warm, afree = fork
    model, adam = t.start(warm, afree, 700073, mode)
    x, y = batch()
    training = stream(x, y, t.data.STEPS)
    width = t.data.EVAL_ROWS
    groups = torch.arange(4)[:, None].expand(4, width)
    panel = dict(x=x[:4, None, :].expand(4, width, x.shape[-1]),
                 y=y[:4, None].expand_as(groups).numpy(), pos=(y[:4, None].expand_as(groups) % 4).numpy(),
                 e=groups, perm=groups)
    panels = dict.fromkeys(t.qr.PANELS, panel)
    initial_router = t.clock.smooth.router_snapshot(model)
    t.verify_start(model, afree, panels, mode, t.direct.prior.condition_hash(afree.A, afree.B))
    arm = dict(label=mode, mode=mode, q=.08, a=.036, v=.004)
    cfg = dict(arm=dict(ramp=1, review='normal'), warm=dict(q=.08, v=.004))
    dest = tmp_path / mode
    native_update = t.update
    native_steps = 4
    router_writes = {}

    def update_prefix(live, state, name, feedback, train, step, rates):
        if step <= t.data.WARM + native_steps:
            if mode in t.Q30_ARMS and step == t.data.WARM + native_steps:
                t.direct.compute.force_prior(live, x, 'none')
            before = state.condition_steps.item()
            row, elapsed = native_update(live, state, name, feedback, train, step, rates)
            after = state.condition_steps.item()
            assert after - before in (0, 1)
            if after > before:
                router_writes[step] = t.clock.smooth.router_snapshot(live)
            return row, elapsed
        return dict(loss=1., admitted=len(x), qk_steps=state.qk_steps.tolist(),
                    condition_steps=state.condition_steps.item(), value_steps=state.value_steps.item(),
                    errors=0 if feedback is not None else None, probed=0, recoverable=0, extra_forward_mac=0), 0.

    monkeypatch.setattr(t, 'update', update_prefix)
    warm_targets = t.data.WARM * t.data.BATCH
    warm_mac = warm_targets * warm.budget()['forward_mac_per_example']
    prior_forward = warm_targets * t.data.PAIR_WORDS * warm.cond_width
    rows, curves = t.train_arm(u, dest, model, adam, dict(world=73, label=mode, mode=mode), arm, cfg,
                               training, panels, (2., warm_mac), (warm_targets, prior_forward, 3 * prior_forward, 3.), None)
    assert [row['policy'] for row in rows] == list(t.POLICIES)
    expected_points = {(policy, step, name, e) for policy in t.POLICIES for step in t.qr.OLD_STEPS
                       for name in t.ar.evaluation_panels(step) for e in range(4)}
    assert {row['inference'] for row in curves} == {'hard'}
    assert len(curves) == len(expected_points)
    assert {(row['policy'], row['step'], row['panel'], row['e']) for row in curves} == expected_points
    final_router = t.clock.smooth.router_snapshot(model)
    assert any(not torch.equal(initial_router[key], final_router[key]) for key in t.clock.smooth.HEAD)
    evidence = u.read(dest / 'evidence.json')
    for step, name in t.ar.ENDPOINTS.items():
        path, shadow_path = dest / f'{name}.pt', dest / f'{name}_shadow.pt'
        live = torch.load(path, map_location='cpu', weights_only=True)
        shadow = torch.load(shadow_path, map_location='cpu', weights_only=True)
        stamp = evidence['endpoints'][name]
        assert live['step'] == live['data_cursor'] == shadow['step'] == step
        assert live['tokens'] == step * t.data.BATCH
        assert live['config']['identity']['label'] == mode
        same(live['model'], model.state_dict())
        same(live['optimizer'], adam.state_dict())
        assert live['weights_sha256'] == shadow['live_sha256'] == stamp['live_sha256'] == t.qr.weights_hash(model)
        assert shadow['live_file_sha256'] == stamp['live_file_sha256'] == u.sha(path)
        assert shadow['adam_sha256'] == stamp['adam_sha256'] == t.clock.smooth.tensor_hash(u.digest, live['optimizer'])
        assert stamp['shadow_file_sha256'] == u.sha(shadow_path)
        assert shadow['policies'] == stamp['policies']
        assert shadow['overlays'].keys() == t.clock.ALPHAS.keys()
        for row in rows:
            policy = row['policy']
            scratch = deepcopy(model)
            scratch.load_state_dict(live['model'], strict=True)
            overlay_hash = None
            if policy != 'live':
                overlay = shadow['overlays'][policy]
                expected = {key: value.clone() for key, value in initial_router.items()}
                for write_step, snapshot in router_writes.items():
                    if write_step <= step:
                        for key, value in expected.items():
                            value.lerp_(snapshot[key], t.clock.ALPHAS[policy])
                same(overlay, expected)
                t.clock.smooth.install(scratch, overlay)
                overlay_hash = t.clock.smooth.tensor_hash(u.digest, overlay)
            assert row[f'{name}_overlay_sha256'] == shadow['policies'][policy]['overlay_sha256'] == overlay_hash
            assert row[f'{name}_weights_sha256'] == shadow['policies'][policy]['weights_sha256'] == t.qr.weights_hash(scratch)

    with np.load(dest / 'updates.npz', allow_pickle=False) as trace:
        np.testing.assert_array_equal(trace['step'], np.arange(t.data.WARM + 1, t.data.STEPS + 1))
        np.testing.assert_array_equal(trace['step'][trace['gate_write'] == 1], list(router_writes))
        np.testing.assert_array_equal(trace['condition_steps'], trace['gate_write'].cumsum())
        assert trace['condition_steps'][-1] == len(router_writes)
        assert trace['value_steps'][-1] == native_steps
        if mode in t.Q30_ARMS:
            assert trace['admitted'][native_steps - 1] == trace['gate_write'][native_steps - 1] == 0
            assert 'errors' not in trace.files
        assert not trace['probed'].any()
        update_seconds = trace['replay_seconds'].tolist()
        ema_seconds = {policy: trace[f'{policy}_ema_seconds'].tolist() for policy in t.clock.ALPHAS}
        for policy in t.clock.ALPHAS:
            assert not trace[f'{policy}_ema_seconds'][trace['gate_write'] == 0].any()
    for row in rows:
        policy = row['policy']
        assert row['tail_review_n'] == 3 * width
        for suffix, stop in (('at_k', row['restricted_k']), ('at_terminal_review_k', row['terminal_review_k']),
                             ('full', t.data.MIX + t.data.REVIEW)):
            writes = sum(step <= t.data.WARM + stop for step in router_writes)
            update_time = sum(update_seconds[:stop])
            ema_time = 0.
            if policy != 'live':
                ema_time = evidence['ema_init_seconds'][policy] + sum(ema_seconds[policy][:stop])
            assert row[f'gate_writes_{suffix}'] == writes
            assert row[f'ema_updates_{suffix}'] == (writes if policy != 'live' else 0)
            assert row[f'update_seconds_{suffix}'] == update_time
            assert row[f'ema_seconds_{suffix}'] == ema_time
            assert row[f'seconds_{suffix}'] == 5. + update_time + ema_time
            assert row[f'forward_mac_{suffix}'] == warm_mac + prior_forward + stop * t.data.BATCH * row['train_forward_mac_per_example']
            assert row[f'total_supervision_events_{suffix}'] == 2 * warm_targets + stop * t.data.BATCH
