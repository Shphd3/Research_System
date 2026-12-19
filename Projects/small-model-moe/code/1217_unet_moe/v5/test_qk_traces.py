import pytest
import torch
from torch.nn import functional as F

import qk_traces as traces
from test_qk_core import batch
from test_qk_tournament import fork, single_cpu_thread, stream


def recipe(mode):
    return dict(label=mode, mode=mode, q=.08, a=.036, v=.004)


def config():
    return dict(arm=dict(ramp=1, review='normal'), warm=dict(q=.08, v=.004))


def start(warm, afree, mode):
    if mode in traces.tournament.MODES:
        return traces.tournament.start(warm, afree, 700073, mode)
    return traces.direct.start(warm, mode, (afree.A, afree.B))


def test_recipe_preserves_mixed_order_and_accepts_tied_rates():
    arms = [recipe(mode) for mode in traces.MODES]
    assert traces.validate_recipe(arms) == arms
    tied = dict(recipe('tied'), q=[0., .08, .06, .04])
    assert traces.validate_recipe([tied]) == [tied]
    with pytest.raises(AssertionError):
        traces.validate_recipe([recipe('four'), dict(recipe('shared'), label='four')])
    with pytest.raises(AssertionError):
        traces.validate_recipe([dict(recipe('single'), q=tied['q'])])


@pytest.mark.parametrize('mode', ('kguard', 'knear'))
@pytest.mark.parametrize(('q', 'a', 'v'), ((.08, .036, .004), (.05, .024, .004)))
def test_four_read_guard_accepts_original_and_tuned_rates(mode, q, a, v):
    arm = dict(recipe(mode), q=q, a=a, v=v)
    assert traces.tournament.validate_recipe([arm]) == [arm]
    assert traces.validate_recipe([arm]) == [arm]
    assert traces.schedule_for(arm, config())[0] == dict(lr_q=(0., q, q, q), lr_c=a, lr_v=v)


def test_channel_identity_has_exact_zero_gate_gradient(fork, single_cpu_thread):
    warm, afree = fork
    model, _ = start(warm, afree, 'single')
    x, y = batch()
    _, logits, _, _ = traces.agg._read(model, x, 'channels', 'k', 'native')
    grad = torch.autograd.grad(F.cross_entropy(logits, y),
                               tuple(model.get_parameter(name) for name in traces.clock.ROUTER))
    assert all(not part.count_nonzero() for part in grad)


@pytest.mark.parametrize('mode', traces.MODES)
def test_four_real_steps_preserve_profile_parity_and_measure_onset(fork, single_cpu_thread, mode):
    import universal as u

    warm, afree = fork
    model, adam = start(warm, afree, mode)
    x, y = batch()
    training = stream(x, y, traces.data.WARM + 4)
    condition = traces.direct.prior.condition_hash(afree.A, afree.B)
    panels = {'old_seen': {'x': x.reshape(4, -1, x.shape[-1])}}
    assert traces.verify_start(model, warm, afree, panels, mode, condition) <= traces.WARM_ATOL
    rows, profiles, budget = traces.replay(u.digest, recipe(mode), config(), model, adam, training, updates=4)
    assert [row['k'] for row in rows] == list(range(5))
    masks_condition = mode in traces.GUARDED and mode != 'kprotect'
    if masks_condition:
        writes = [int(row['admitted'] > 0) for row in rows[1:]]
        assert [row['condition_write'] for row in rows[1:]] == writes
        assert rows[-1]['condition_steps'] == sum(writes)
    else:
        assert [row['condition_steps'] for row in rows] == list(range(5))
    assert [row['value_steps'] for row in rows] == list(range(5))
    for previous, row, profile in zip(rows[:-1], rows[1:], profiles['steps'], strict=True):
        for key in ('model_sha256', 'adam_sha256'):
            assert previous[f'{key}_after'] == row[f'{key}_before'] == profile['update']['before'][key]
            assert row[f'{key}_after'] == profile['update']['after'][key]
        assert row['batch_update_mac'] == row['batch_forward_mac'] + row['batch_backward_mac']
        assert row['batch_backward_mac'] > 0
        assert row['batch_forward_mac'] == len(x) * budget['train_forward_mac_per_example']
        assert sum(profile['update']['mac_by_operator'].values()) == row['batch_update_mac']
        assert profile['update']['shapes']
    assert profiles['t0']['selected']['mac'] == len(x) * budget['infer_mac_per_example']
    first = traces.onset(rows)
    expected_write = (next((row['k'] for row in rows[1:] if row['admitted']), None)
                      if masks_condition else 1)
    assert first['first_condition_write_k'] == expected_write
    if mode in traces.tournament.NEAR_K:
        assert rows[0]['private_k_pairwise_max_abs'] > 0
    if mode in ('single', 'recent', 'guardfree'):
        assert not rows[1]['condition_changed']
        assert rows[1]['private_k_pairwise_max_abs'] > 0
        assert 2 <= first['first_condition_changed_k'] <= 4
    elif mode in traces.direct.MODES:
        assert rows[1]['delta_max_A'] == rows[1]['delta_max_B'] == 0
        assert first['first_delta_max_U_k'] == 1
        assert rows[1]['gate_hard_flips'] is None
    if mode == 'tied':
        assert rows[1]['active_stored_train_params'] == budget['stored_params']
        assert budget['nominal_active_train_params'] < budget['stored_params']


@pytest.mark.parametrize('mode', ('kguard', 'knear', 'kclean', *traces.tournament.Q76_WRITES))
def test_four_read_guard_profiles_full_zero_and_partial_admission(fork, single_cpu_thread, mode):
    from copy import deepcopy

    import universal as u

    warm, afree = fork
    model, adam = start(warm, afree, mode)
    x, y = batch()
    x = x.clone()
    x[:, 42] = 71 + torch.arange(len(x)) % 2
    step = traces.data.WARM + 1
    training = stream(x, y, step)
    rates = traces.schedule_for(recipe(mode), config())[0]
    original = traces.stamps(u.digest, model, adam)
    ordinary_model, ordinary_adam = deepcopy((model, adam))
    traces.compute.force_prior(ordinary_model, x, 'all')
    rows, profiles, _ = traces.replay(u.digest, recipe(mode), config(), ordinary_model, ordinary_adam,
                                      training, updates=1)
    assert mode in traces.GUARDED
    if mode in traces.tournament.Q76_WRITES:
        assert 'first_credit' not in profiles
    ordinary = profiles['steps'][0]
    assert rows[1]['admitted'] == len(x) and rows[1]['condition_write'] == 1
    for case, admitted in (('none', 0), ('mixed', len(x) // 2)):
        measured = traces.guard_profile(u.digest, model, adam, None, mode, training, step,
                                        rates, ordinary['update'], case=case)
        assert measured['admitted'] == admitted
        condition_advances = admitted > 0 or mode == 'kprotect'
        k_advances = admitted > 0 or mode == 'gprotect'
        assert measured['condition_write'] == measured['condition_steps'] == int(condition_advances)
        assert measured['qk_steps'] == [0] + [int(k_advances)] * 3
        assert measured['value_steps'] == 1
        assert measured['forward'] == ordinary['forward']
        assert measured['mac'] == measured['forward']['mac'] + measured['backward_mac']
        assert measured['backward_mac'] > 0 and measured['shapes']
        assert measured['delta_vs_real_update_mac'] == measured['mac'] - ordinary['update']['mac']
        assert measured['before']['adam_sha256'] == original['adam_sha256']
        assert measured['after']['adam_sha256'] != original['adam_sha256']
    assert traces.stamps(u.digest, model, adam) == original


def test_first_credit_is_read_only_and_kclean_preserves_matrix_profile(fork, single_cpu_thread):
    import universal as u

    warm, afree = fork
    x, y = batch()
    step = traces.data.WARM + 1
    training = stream(x, y, step)
    first = {}
    for mode in traces.FIRST_CREDIT_MODES:
        model, adam = start(warm, afree, mode)
        traces.compute.force_prior(model, x, 'all')
        before = traces.stamps(u.digest, model, adam)
        expected = traces.first_credit(model, mode, traces.compute.batch_at(training, step))
        assert traces.stamps(u.digest, model, adam) == before
        rows, profiles, _ = traces.replay(u.digest, recipe(mode), config(), model, adam, training, updates=1)
        assert profiles['first_credit'] == expected
        assert expected['fp32']['admitted'] == rows[1]['admitted'] == len(x)
        first[mode] = rows[1], profiles['steps'][0]
        for precision in ('fp32', 'fp64'):
            credit = expected[precision]
            if mode in ('kguard', 'kclean'):
                assert credit['logits_interroute_max'] == credit['log_y_interroute_max'] == 0.
                assert credit['analytic_posterior_difference_abs_max'] == credit['analytic_gate_grad_abs_max'] == 0.
            else:
                assert credit['logits_interroute_max'] > 0. and credit['log_y_interroute_max'] > 0.
                assert credit['analytic_posterior_difference_abs_max'] > 0.
                assert credit['analytic_gate_grad_abs_max'] > 0.
                assert max(credit['native_condition_grad_abs_max'].values()) > 0.
    cleaned, clean_profile = first['kclean']
    guarded, guard_profile = first['kguard']
    assert cleaned['loss'] == guarded['loss'] and not cleaned['condition_changed']
    assert cleaned['condition_steps'] == guarded['condition_steps'] == 1
    assert clean_profile['forward'] == guard_profile['forward']
    for key in ('mac', 'mac_by_operator', 'shapes'):
        assert clean_profile['update'][key] == guard_profile['update'][key]


def test_first_credit_uses_the_actual_admission_rule(fork, single_cpu_thread):
    warm, afree = fork
    x, y = batch()
    batch_fields = (x, y, None, None)
    for mode, count in (('knear', 0), ('knearfree', len(x))):
        model, _ = start(warm, afree, mode)
        traces.compute.force_prior(model, x, 'none')
        audit = traces.first_credit(model, mode, batch_fields)
        for precision in ('fp32', 'fp64'):
            credit = audit[precision]
            assert credit['below_public_cut'] == 0 and credit['admitted'] == count
            assert (credit['analytic_gate_grad_abs_max'] > 0.) == bool(count)
            assert (max(credit['native_condition_grad_abs_max'].values()) > 0.) == bool(count)


def test_zero_admission_and_paid_probe_increment(fork, single_cpu_thread):
    import universal as u

    warm, afree = fork
    model, adam = start(warm, afree, 'recent')
    x, y = batch()
    step = traces.data.WARM + 1
    training = stream(x, y, step)
    rates = traces.schedule_for(recipe('recent'), config())[0]
    feedback = traces.tournament.make_feedback(model, 'recent')
    original = traces.stamps(u.digest, model, adam)
    _, ordinary = traces.compute.profile(lambda: traces.training_forward(model, 'recent', traces.compute.batch_at(training, step)))
    forced = traces.guard_profile(u.digest, model, adam, feedback, 'recent', training, step, rates, ordinary)
    assert forced['admitted'] == 0 and forced['mac'] >= ordinary['mac']
    probes = traces.probe_profiles(u.digest, model, adam, x, rates)
    paid = {case['probed']: case['extra_mac'] for case in probes['cases']}
    assert list(paid) == [0, 1, 2, 12, len(x)]
    assert paid == {count: count * probes['probe_mac_per_example'] for count in paid}
    baseline = probes['cases'][0]
    for case in probes['cases']:
        assert case['before'] == baseline['before']
        assert case['before'] != case['after']
        assert case['mac'] - baseline['mac'] == case['extra_mac']
    assert traces.stamps(u.digest, model, adam) == original


def test_mixed_cli_validates_sealed_warm_state_and_exports_profiles(tmp_path, monkeypatch, fork, single_cpu_thread):
    import csv
    from copy import deepcopy

    import numpy as np
    import universal as u

    data, qr, core = traces.data, traces.qr, traces.core
    assert torch.get_num_threads() == 1
    monkeypatch.setattr(u, 'ROOT', tmp_path)
    monkeypatch.setattr(torch, 'set_num_interop_threads', lambda count: None)
    monkeypatch.setattr(torch, 'use_deterministic_algorithms', lambda enabled: None)

    def access(u, out, role, relative):
        path = out / f'access_{role}.json'
        u.save(path, dict(asset=u.registry_id(relative)))
        return path.name, u.sha(path)

    monkeypatch.setattr(traces.direct, 'access', access)
    # The fixture exercises the CLI with a shared source and no fitted prior.
    monkeypatch.setattr(traces.tournament, 'source_arm', lambda setup, label: setup['arms'][0])

    world, seed = 73, 73
    warm, _ = fork
    x, y = batch()
    words = x.numpy().astype(np.uint8)
    targets = y.numpy().astype(np.uint8)
    train_shape = (data.STEPS, data.BATCH)
    group = np.zeros(train_shape, dtype=np.uint8)
    group[data.WARM:data.WARM + data.MIX] = np.arange(data.BATCH) % 4
    arrays = dict(train_x=np.broadcast_to(words, (*train_shape, 45)),
                  train_y=np.broadcast_to(targets, train_shape), train_e=group, train_perm=group,
                  train_idx=np.arange(data.STEPS * data.BATCH).reshape(train_shape))
    panel_shape = (4, data.EVAL_ROWS)
    panel_words = np.broadcast_to(words[:4, None, :], (*panel_shape, 45))
    panel_targets = np.broadcast_to(targets[:4, None], panel_shape)
    panel_group = np.broadcast_to(np.arange(4, dtype=np.uint8)[:, None], panel_shape)
    for name in qr.PANELS:
        arrays.update({name + '_' + key: value for key, value in dict(
            x=panel_words, y=panel_targets, pos=panel_targets % 4, e=panel_group, perm=panel_group).items()})
    dataset_rel = 'inputs/fixture_data'
    dataset = tmp_path / dataset_rel
    dataset.mkdir(parents=True)
    data_file = f'w{world}.npz'
    np.savez_compressed(dataset / data_file, **arrays)
    data_sha = u.sha(dataset / data_file)
    dataset_id = u.registry_id(dataset_rel)
    u.seal(dataset, dict(id=dataset_id, kind='v5_qk_evidence', span=45, batch=data.BATCH,
                         warm=data.WARM, mix=data.MIX, review=data.REVIEW, eval_rows=data.EVAL_ROWS,
                         noise=data.NOISE, worlds=[world], records=[dict(world=world, file=data_file, sha=data_sha)]))
    dataset_sha = u.sha(dataset / 'manifest.json')
    training, _, stream_sha = qr.read_world(dataset / data_file, data_sha, u)

    source_rel = 'v5/fixture_run'
    source = tmp_path / source_rel
    label = 'fixture_shared'
    folder = source / 'train' / f'w{world}_{label}'
    folder.mkdir(parents=True)
    warm_rates = dict(q=.08, v=.004)
    source_arm = dict(label=label, mode='shared', d=32, c=32, q=.08, a=0., v=.004, ramp=1, review='normal')
    setup = dict(data='fixture_data', worlds=[world], seed_offset=0, warm=warm_rates, arms=[source_arm])
    u.save(source / 'config.json', setup)
    model, adam = deepcopy(warm), core.AdamState(warm)
    rates = qr.learning_rates(1, warm_rates, source_arm)
    first_loss = float(traces.core_update(model, adam, traces.compute.batch_at(training, 1), rates)['loss'])
    warm_sha = qr.weights_hash(model, canonical=True)
    member = 'warm.pt'
    warm_config = dict(world=world, seed=seed, mode='shared', d=32, c=32, warm=warm_rates,
                       stream_sha256=stream_sha)
    qr.checkpoint(source / member, model, adam, data.WARM, warm_config, lambda name, payload: torch.save(payload, name))
    warm_stamp = traces.stamps(u.digest, model, adam)

    cfg = dict(world=world, seed=seed, data=setup['data'], data_manifest_sha256=dataset_sha,
               data_file_sha256=data_sha, stream_sha256=stream_sha, arm=source_arm, warm=warm_rates,
               warm_checkpoint=member, warm_sha256=warm_sha)
    u.save(folder / 'config.json', cfg)
    checkpoints = {}
    for number, name in traces.ar.ENDPOINTS.items():
        path = folder / f'{name}.pt'
        qr.checkpoint(path, model, adam, number, cfg, lambda name, payload: torch.save(payload, name))
        checkpoints[name] = dict(weights_sha256=warm_stamp['model_sha256'], canonical_sha256=warm_sha,
                                 file_sha256=u.sha(path))
    steps = np.arange(1, data.STEPS + 1)
    np.savez_compressed(folder / 'updates.npz', step=steps, tokens=steps * data.BATCH,
                        step_seconds=np.zeros(data.STEPS), loss=np.full(data.STEPS, first_loss),
                        lr_q=np.tile([.08, 0., 0., 0.], (data.STEPS, 1)), lr_c=np.zeros(data.STEPS),
                        lr_v=np.full(data.STEPS, .004))
    u.save(folder / 'metrics.json', dict(config=cfg, checkpoints=checkpoints, step=data.STEPS,
                                        tokens=data.STEPS * data.BATCH, budget=model.budget(),
                                        warm=dict(file=member, warm_sha256=warm_sha), warm_step_seconds=0.,
                                        main_step_seconds=0., logical_step_seconds=0.))
    record = dict(world=world, label=label, dir=folder.name, stream_sha256=stream_sha, warm_sha256=warm_sha,
                  **checkpoints)
    u.seal(source, dict(id=u.registry_id(source_rel), kind='v5_qk_run', data_asset=dataset_id,
                        data_manifest_sha256=dataset_sha, records=[record], steps=data.STEPS,
                        tokens_per_arm=data.STEPS * data.BATCH, panel_order=qr.PANELS,
                        old_seen_steps=qr.OLD_STEPS, other_panel_steps=qr.BOUNDARIES))

    recipes = [recipe('direct_k'), recipe('recent')]
    recipe_path = tmp_path / 'recipe.json'
    u.save(recipe_path, recipes)
    args = ['mixed_trace', '--source', 'fixture_run', '--label', label, '--worlds', str(world),
            '--recipe', str(recipe_path), '--threads', '1']
    out = traces.main(args)
    with (out / 'summary.csv').open(newline='') as handle:
        summary = list(csv.DictReader(handle))
    assert [row['mode'] for row in summary] == ['direct_k', 'recent']
    profiles = u.read(out / 'profiles.json')[str(world)]
    assert profiles['warm']['warmed']['update']['before'] == warm_stamp
    assert profiles['warm']['original_first']['archive_first_loss'] == first_loss
    for row in summary:
        arm = profiles['arms'][row['label']]
        assert len(arm['steps']) == traces.STEPS
        assert arm['steps'][0]['update']['before']['model_sha256'] == row['fork_sha256']
        assert int(row['fourth_update_mac']) == arm['steps'][3]['update']['mac']
        assert all(left['update']['after'] == right['update']['before']
                   for left, right in zip(arm['steps'][:-1], arm['steps'][1:], strict=True))
    assert profiles['arms']['recent']['zero_admitted']['admitted'] == 0
    assert [case['probed'] for case in profiles['arms']['recent']['feedback_probes']['cases']] == [0, 1, 2, 12, 64]
    manifest = u.read(out / 'manifest.json')
    assert manifest['inputs']['source']['files'][member] == u.sha(source / member)
    assert manifest['inputs']['dataset']['sha256'] == dataset_sha
    u.check_files(out, manifest['files'])
    with pytest.raises(FileExistsError):
        traces.main(args)
    u.check_files(out, manifest['files'])
