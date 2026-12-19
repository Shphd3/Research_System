"""Audit early router changes and executed matrix MACs in sealed CPU replays."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch

import qk_direct as direct
import qk_feedback_cost as feedback_cost
import qk_tournament as tournament


qr, data, core, ar, report = direct.qr, direct.data, direct.core, direct.ar, direct.report
compute, clock, agg = direct.compute, tournament.clock, tournament.agg
MODES = (*tournament.MODES, *direct.MODES)
GUARDED = tuple(mode for mode, (_, _, _, write) in tournament.DESIGNS.items()
                if write in ('guard', 'both') or mode in tournament.Q76_WRITES)
FIRST_CREDIT_MODES = ('kguard', 'kclean', 'knear', 'knearfree')
STEPS = 8
CONDITION = ('A', 'B', 'gate.head.weight', 'gate.head.bias', 'U')
DELTA_FIELDS = tuple('delta_max_' + name.replace('.', '_') for name in CONDITION)
WARM_ATOL = 2e-5


def validate_recipe(arms):
    assert isinstance(arms, list) and arms
    labels = set()
    for arm in arms:
        mode, label = arm['mode'], arm['label']
        assert mode in MODES and label not in labels
        validator = tournament.validate_recipe if mode in tournament.MODES else direct.validate_recipe
        validator([arm])
        labels.add(label)
    return arms


def schedule_for(arm, cfg):
    if arm['mode'] in tournament.MODES:
        return ar.update_schedule(cfg, arm['q'], arm['a'], arm['v'])[:STEPS]
    recipe = dict(cfg['arm'], **arm)
    return [qr.learning_rates(step, cfg['warm'], recipe)
            for step in range(data.WARM + 1, data.WARM + STEPS + 1)]


def stamps(digest, model, adam):
    return dict(model_sha256=qr.weights_hash(model),
                adam_sha256=direct.smooth.tensor_hash(digest, adam.state_dict()))


@torch.no_grad()
def snapshot(model, mode):
    names = clock.ROUTER if mode in tournament.MODES else direct.CONDITION
    return {name: model.get_parameter(name).detach().clone() for name in names}


@torch.no_grad()
def output_grid(model, mode):
    if mode in tournament.MODES:
        return qr.gate_grid(model)
    return ((model.A[:, None] * model.B[None]) @ model.U).numpy()


@torch.no_grad()
def changes(model, mode, before, initial_grid):
    after = snapshot(model, mode)
    grid = output_grid(model, mode)
    delta = {field: float((after[name].double() - before[name].double()).abs().max()) if name in after else None
             for field, name in zip(DELTA_FIELDS, CONDITION, strict=True)}
    gain = mode in tournament.MODES
    private_k = model.K.detach()[1:].double() if gain else None
    separation = float((private_k[:, None] - private_k[None, :]).abs().max()) if gain else None
    return dict(**delta, condition_changed=any(value > 0 for value in delta.values() if value is not None),
                private_k_pairwise_max_abs=separation,
                router_grid_mean_abs_shift=float(np.abs(grid.astype(np.float64) - initial_grid).mean()),
                gate_hard_flips=int(np.count_nonzero(grid.argmax(-1) != initial_grid.argmax(-1))) if gain else None)


def onset(rows):
    fields = (*DELTA_FIELDS, 'condition_changed', 'condition_write', 'private_k_pairwise_max_abs',
              'router_grid_mean_abs_shift', 'gate_hard_flips')
    return {f'first_{field}_k': next((row['k'] for row in rows if row['k'] > 0 and row[field]), None)
            for field in fields}


def measure_update(call, model, adam, feedback, digest):
    """Profile a copy and keep the identical uninstrumented update on the replay."""
    shadow, state, history = deepcopy((model, adam, feedback))
    before = stamps(digest, model, adam)
    assert before == stamps(digest, shadow, state)
    measured, ops = compute.profile(lambda: call(shadow, state, history))
    control = call(model, adam, feedback)
    torch.testing.assert_close(measured, control, atol=0, rtol=0)
    after = stamps(digest, model, adam)
    assert after == stamps(digest, shadow, state)
    if feedback is not None and feedback.recent is not None:
        for name in ('exposures', 'recent_bits'):
            torch.testing.assert_close(getattr(history.recent, name), getattr(feedback.recent, name), atol=0, rtol=0)
    return control, dict(**ops, before=before, after=after)


def core_update(model, adam, batch, rates):
    return qr.update_batch(model, adam, *batch, rates, step_fn=core.step)[0]


def step_update(model, adam, feedback, mode, training, step, rates):
    if mode in tournament.MODES:
        return tournament.update(model, adam, mode, feedback, training, step, rates)[0]
    result = core_update(model, adam, compute.batch_at(training, step), rates)
    return dict(loss=float(result['loss']), admitted=None, errors=None, qk_steps=result['qk_steps'].tolist(),
                condition_steps=result['condition_steps'].item(), value_steps=result['value_steps'].item(),
                probed=0, recoverable=0, extra_forward_mac=0)


def training_forward(model, mode, batch):
    x, _, group, _ = batch
    if mode == 'four':
        return agg.latent.predict_all(model, x)
    if mode in tournament.MODES:
        read, parts, _, _ = tournament.DESIGNS[mode]
        return agg._read(model, x, read, parts, 'native')
    return model._predict(x, group if mode == 'tied' else None)


def hard(model, x, mode):
    if mode in tournament.MODES:
        return tournament.hard(model, x, mode)
    return core.evaluate(model, x)


@torch.no_grad()
def verify_start(model, warmed, afree, panels, mode, condition_sha):
    if mode not in tournament.MODES:
        direct.verify_start(model, warmed, panels, condition_sha)
        return 0.
    tournament.verify_start(model, afree, panels, mode, condition_sha)
    maximum = 0.
    for panel in panels.values():
        for x in panel['x']:
            actual, expected = hard(model, x, mode), core.evaluate(warmed, x)
            torch.testing.assert_close(actual, expected, atol=WARM_ATOL, rtol=0)
            maximum = max(maximum, *(float((a - b).abs().max()) for a, b in zip(actual, expected, strict=True)))
    return maximum


def parameter_budget(model, mode, arm, schedule):
    if mode in tournament.MODES:
        reference = tournament.parameter_budget(model, mode, arm)
        train_active = reference['nominal_active_train_params']
        forward = reference['train_forward_mac_per_example']
    else:
        reference = direct.parameter_budget(model, schedule)
        train_active = reference['nominal_active_params']
        forward = reference['forward_mac_per_example']
    stored = sum(t.numel() for t in model.state_dict().values())
    assert stored == reference['stored_params']
    return dict(stored_params=stored, logical_params=reference['logical_params'],
                nominal_active_train_params=train_active, nominal_active_params=reference['nominal_active_params'],
                trainable_params=reference['trainable_params'], qk_adam_groups=reference['qk_adam_groups'],
                train_forward_mac_per_example=forward, infer_mac_per_example=reference['forward_mac_per_example'])


@torch.no_grad()
def inference_profiles(model, x, mode, budget):
    native, ops = compute.profile(lambda: hard(model, x, mode))
    result = dict(native=ops, selected=ops, selected_path='native_one_read')
    if mode in tournament.MODES:
        _, parts, _, _ = tournament.DESIGNS[mode]
        selected, sparse = compute.profile(lambda: agg.predict(model, x, 'hard', parts))
        torch.testing.assert_close(native, selected, atol=0, rtol=0)
        result.update(selected=sparse, selected_path='aggregate_gather_one_route')
    assert result['selected']['mac'] == len(x) * budget['infer_mac_per_example']
    return result


def credit_at_precision(model, x, y, write, dtype):
    """Measure native condition credit before any intervention or optimizer step."""
    reader = deepcopy(model).to(dtype=dtype)
    log_gate, logits, _, _ = agg._read(reader, x, 'probability', 'k', 'native')
    target = y[:, None, None].expand(-1, logits.shape[1], 1)
    log_y = logits.log_softmax(-1).gather(-1, target).squeeze(-1)
    joint = log_gate + log_y
    log_prior = log_gate.detach()
    public_below_cut = log_prior[:, 0].exp() < agg.PUBLIC_WRITE_CUT
    admit = torch.ones_like(public_below_cut) if write == 'all' else public_below_cut
    admitted = int(admit.sum())
    if admitted == len(x):
        objective = -joint.logsumexp(1).mean()
    else:
        # log_y has no path to condition parameters. The other masked term
        # in the native write objective therefore contributes zero here.
        credit = joint.detach().softmax(1) * admit[:, None]
        objective = -(credit * log_gate).sum(1).mean()
    parameters = tuple(reader.get_parameter(name) for name in clock.ROUTER)
    gradients = torch.autograd.grad(objective, parameters)
    with torch.no_grad():
        relative = log_y.double() - log_y[:, :1].double()
        prior = log_prior.double()
        residual = prior.softmax(1) - (prior + relative).softmax(1)
        gate_gradient = residual * admit[:, None] / len(x)
        return dict(admitted=admitted, below_public_cut=int(public_below_cut.sum()),
                    logits_interroute_max=float((logits.amax(1) - logits.amin(1)).abs().max()),
                    log_y_interroute_max=float((log_y.amax(1) - log_y.amin(1)).abs().max()),
                    native_condition_grad_abs_max={name: float(grad.abs().max())
                                                   for name, grad in zip(clock.ROUTER, gradients, strict=True)},
                    analytic_posterior_difference_abs_max=float(residual.abs().max()),
                    analytic_gate_grad_abs_max=float(gate_gradient.abs().max()))


def first_credit(model, mode, batch):
    x, y, _, _ = batch
    _, _, _, write = tournament.DESIGNS[mode]
    return dict(step=data.WARM + 1, examples=len(x), write=write, condition_override=(mode == 'kclean'),
                fp32=credit_at_precision(model, x, y, write, torch.float32),
                fp64=credit_at_precision(model, x, y, write, torch.float64))


def guard_profile(digest, model, adam, feedback, mode, training, step, rates, ordinary, *, case='none'):
    """Measure a native guard branch on a disposable copy of the fork."""
    model, adam, feedback = deepcopy((model, adam, feedback))
    batch = compute.batch_at(training, step)
    compute.force_prior(model, batch[0], case)
    condition_before = adam.condition_steps.item()
    qk_before = adam.qk_steps.tolist()
    value_before = adam.value_steps.item()
    prediction, forward = compute.profile(lambda: training_forward(model, mode, batch))
    expected_qk = qk_before
    if case == 'none' and mode == 'gprotect':
        # Gate-only protection retains K eligibility from the full batch.
        with torch.no_grad():
            log_gate, logits, _, _ = prediction
            targets = batch[1][:, None, None].expand(-1, logits.shape[1], 1)
            log_y = logits.log_softmax(-1).gather(-1, targets).squeeze(-1)
            load = (log_gate + log_y).softmax(-1).sum(0)
            lr_q = torch.as_tensor(rates['lr_q'], device=load.device, dtype=torch.float64)
            advancing = (load > 0) & (lr_q != 0.)
            advancing[0] = False
            expected_qk = [old + advance for old, advance in zip(qk_before, advancing.tolist(), strict=True)]
    result, ops = measure_update(lambda m, a, h: step_update(m, a, h, mode, training, step, rates),
                                 model, adam, feedback, digest)
    admitted = result['admitted']
    assert result['probed'] == result['recoverable'] == result['extra_forward_mac'] == 0
    if case == 'none':
        assert admitted == 0 and result['qk_steps'] == expected_qk
    else:
        assert 0 < admitted < len(batch[0])
    condition_write = result['condition_steps'] - condition_before
    assert condition_write == int((admitted > 0 or mode == 'kprotect') and rates['lr_c'] != 0.)
    assert result['value_steps'] - value_before == int(rates['lr_v'] != 0.)
    return dict(**ops, **result, step=step, forced_public=case == 'none', admission_case=case,
                condition_write=condition_write, forward=forward, backward_mac=ops['mac'] - forward['mac'],
                delta_vs_real_update_mac=ops['mac'] - ordinary['mac'])


def probe_profiles(digest, model, adam, x, rates):
    """Calibrate paid reads at the late trigger with fixed selected rows."""
    model, adam = deepcopy((model, adam))
    compute.force_prior(model, x, 'all')
    before = stamps(digest, model, adam)
    probe_mac = ar.forward_mac(model, 'probability', diagnostic=False)
    with torch.no_grad():
        _, branches, _, _ = agg._read(model, x, 'probability', 'k', 'native')
        observed = branches[:, 0].argmax(-1)

    def measure(count):
        reader, state = deepcopy((model, adam))
        mask = torch.arange(len(x)) < count
        selector = SimpleNamespace(mode='rescue', probe_mac=probe_mac, recent=None,
                                   observe=lambda x, correct, step: mask)

        def call(reader, state, selector):
            return clock.fb.step(reader, state, x, observed, rates=rates,
                                 number=data.WARM + clock.FIRST_PROBE, feedback=selector)

        result, ops = measure_update(call, reader, state, selector, digest)
        assert result['feedback']['probed'] == result['feedback']['recoverable'] == count
        return result['feedback'], ops

    zero_metrics, baseline = measure(0)
    result = feedback_cost.profile_probes(model, adam, x, rates, baseline['mac'])
    for case in result['cases']:
        count = case['probed']
        metrics, measured = (zero_metrics, baseline) if count == 0 else measure(count)
        assert {key: measured[key] for key in ('mac', 'mac_by_operator', 'shapes')} == {
            key: case[key] for key in ('mac', 'mac_by_operator', 'shapes')}
        assert measured['mac'] - baseline['mac'] == metrics['extra_forward_mac'] == case['extra_mac']
        case.update(before=measured['before'], after=measured['after'])
    metrics, measured = measure(2)
    extra = measured['mac'] - baseline['mac']
    assert extra == metrics['extra_forward_mac'] == 2 * result['probe_mac_per_example']
    result['cases'].append(dict(measured, probed=2, recoverable=2, extra_mac=extra))
    result['cases'].sort(key=lambda case: case['probed'])
    assert before == stamps(digest, model, adam)
    return result


def replay(digest, arm, cfg, model, adam, training, *, updates=STEPS, archived=None):
    mode = arm['mode']
    schedule = schedule_for(arm, cfg)
    budget = parameter_budget(model, mode, arm, schedule)
    feedback = tournament.make_feedback(model, mode)
    initial = snapshot(model, mode)
    grid = output_grid(model, mode)
    first = compute.batch_at(training, data.WARM + 1)
    initial_stamp = stamps(digest, model, adam)
    profiles = dict(steps=[])
    if mode in FIRST_CREDIT_MODES:
        profiles['first_credit'] = first_credit(model, mode, first)
    profiles['t0'] = inference_profiles(model, first[0], mode, budget)
    initial_change = changes(model, mode, initial, grid)
    rows = [dict(k=0, step=data.WARM, loss=None, admitted=None, errors=None, probed=0, recoverable=0, extra_forward_mac=0,
                 condition_steps=adam.condition_steps.item(), value_steps=adam.value_steps.item(),
                 qk_steps=json.dumps(adam.qk_steps.tolist()), condition_write=0, **initial_change,
                 **{f'{key}_{when}': value for when in ('before', 'after') for key, value in initial_stamp.items()},
                 batch_forward_mac=None, batch_backward_mac=None, batch_update_mac=None, active_stored_train_params=None)]
    for k, rates in enumerate(schedule[:updates], 1):
        step = data.WARM + k
        batch = compute.batch_at(training, step)
        before = snapshot(model, mode)
        old_clock = adam.condition_steps.item()
        _, forward = compute.profile(lambda: training_forward(model, mode, batch))
        assert forward['mac'] == len(batch[0]) * budget['train_forward_mac_per_example']
        row, ops = measure_update(lambda m, a, h: step_update(m, a, h, mode, training, step, rates),
                                  model, adam, feedback, digest)
        assert math.isfinite(row['loss']) and row['condition_steps'] == adam.condition_steps.item()
        assert row['probed'] == row['recoverable'] == row['extra_forward_mac'] == 0
        if archived is not None:
            assert row['loss'] == archived[step - 1]
        active_stored = budget['nominal_active_train_params']
        if mode == 'tied':
            active_stored += (batch[2].unique().numel() - 1) * (model.Q[0].numel() + model.K[0].numel())
        backward = ops['mac'] - forward['mac']
        assert backward >= 0
        row['qk_steps'] = json.dumps(row['qk_steps'])
        rows.append(dict(k=k, step=step, **row, condition_write=row['condition_steps'] - old_clock,
                         **changes(model, mode, before, grid),
                         **{f'{key}_{when}': value for when in ('before', 'after') for key, value in ops[when].items()},
                         batch_forward_mac=forward['mac'], batch_backward_mac=backward,
                         batch_update_mac=ops['mac'], active_stored_train_params=active_stored))
        profiles['steps'].append(dict(k=k, step=step, forward=forward, update=ops, backward_mac=backward))
    profiles['last_hard'] = inference_profiles(model, first[0], mode, budget)
    return rows, profiles, budget


def warm_profiles(digest, source, raw, warmed, training):
    cfg = raw['cfg']
    first = compute.profile_warm(raw, training, warmed)
    saved = torch.load(source.file(cfg['warm_checkpoint']), map_location='cpu', weights_only=True)
    model = deepcopy(warmed)
    adam = core.AdamState(model)
    adam.load_state_dict(saved['optimizer'], strict=True)
    batch = compute.batch_at(training, data.WARM)
    rates = qr.learning_rates(data.WARM, cfg['warm'], cfg['arm'])
    _, forward = compute.profile(lambda: training_forward(model, 'shared', batch))
    assert forward['mac'] == len(batch[0]) * warmed.budget()['forward_mac_per_example']
    result, ops = measure_update(lambda m, a, h: core_update(m, a, batch, rates), model, adam, None, digest)
    return dict(original_first=first, warmed=dict(step=data.WARM, loss=float(result['loss']), forward=forward,
                                                   update=ops, backward_mac=ops['mac'] - forward['mac']))


def world_run(u, source, dataset, setup, record, item, arms, recipe_sha):
    world = record['world']
    assert item['file'] == f'w{world}.npz' and item['sha'] == dataset.manifest['files'][item['file']]
    training, panels, stream = qr.read_world(dataset.file(item['file']), item['sha'], u)
    raw = compute.raw_arm(source, record, None, setup, dataset, item, stream, u)
    cfg = raw['cfg']
    warmed = compute.warm_head(source, cfg)
    tables, prior_sha = direct.load_condition(source, cfg, warmed, training)
    condition_sha = direct.prior.condition_hash(*tables)
    seed = cfg['seed'] + 700000
    afree = tournament.afree_fork(warmed, seed, tables)
    afree_sha = qr.weights_hash(afree)
    src_arm = cfg['arm']
    if src_arm['mode'] == 'gain' and src_arm['spec'] == agg.SPEC:
        assert afree_sha == cfg['fork_weight_sha256']
    warm = warm_profiles(u.digest, source, raw, warmed, training)
    identity = dict(world=world, source=source.root.name, source_label=record['label'], data=cfg['data'],
                    source_manifest_sha256=source.sha, data_manifest_sha256=dataset.sha, stream_sha256=stream,
                    data_sha256=item['sha'], warm_sha256=cfg['warm_sha256'], prior_sha256=prior_sha,
                    warm_file_sha256=source.used[cfg['warm_checkpoint']], condition_sha256=condition_sha,
                    recipe_sha256=recipe_sha)
    profiles, details, summary = {}, [], []
    for arm in arms:
        mode = arm['mode']
        torch.manual_seed(seed)
        if mode in tournament.MODES:
            model, adam = tournament.start(warmed, afree, seed, mode)
        else:
            model, adam = direct.start(warmed, mode, tables)
        warm_error = verify_start(model, warmed, afree, panels, mode, condition_sha)
        fork_sha = qr.weights_hash(model)
        matched = (tournament.is_native_replay(arm, cfg, fork_sha) if mode in tournament.MODES
                   else direct.replay_matches(arm, src_arm))
        if matched:
            assert fork_sha == cfg['fork_weight_sha256']
        key = dict(**identity, **arm, fork_sha256=fork_sha)
        rows, profile, budget = replay(u.digest, arm, cfg, model, adam, training,
                                        archived=raw['losses'] if matched else None)
        zero = partial = probes = None
        if mode in GUARDED:
            # The counterfactual starts at the original fork, alongside mix update 1.
            start_model, start_adam = tournament.start(warmed, afree, seed, mode)
            history = tournament.make_feedback(start_model, mode)
            step = data.WARM + 1
            rates = schedule_for(arm, cfg)[0]
            ordinary = profile['steps'][0]['update']
            zero = guard_profile(u.digest, start_model, start_adam, history, mode, training, step, rates, ordinary)
            if tournament.DESIGNS[mode][0] == 'probability':
                partial = guard_profile(u.digest, start_model, start_adam, history, mode, training, step,
                                        rates, ordinary, case='mixed')
                assert zero['forward'] == partial['forward'] == profile['steps'][0]['forward']
            if mode == 'recent':
                probes = probe_profiles(u.digest, model, adam, training[0][data.WARM + clock.FIRST_PROBE - 1], rates)
        details.extend(dict(**key, **row) for row in rows)
        aux_targets, aux_forward, aux_train, aux_seconds = raw['prior']
        summary.append(dict(**key, **budget, **onset(rows), t0_max_abs_vs_warm=warm_error,
                            archived_losses_matched=matched, replayed_updates=STEPS,
                            archive_first_main_loss=float(raw['losses'][data.WARM]), first_loss=rows[1]['loss'],
                            warm_train_matmul_mac_per_batch=warm['warmed']['update']['mac'],
                            first_update_mac=rows[1]['batch_update_mac'], fourth_update_mac=rows[4]['batch_update_mac'],
                            prefix_update_mac=sum(row['batch_update_mac'] for row in rows[1:]),
                            zero_admit_update_mac=zero['mac'] if zero is not None else None,
                            probe_forward_mac_per_example=probes['probe_mac_per_example'] if probes is not None else None,
                            native_hard_mac_per_batch=profile['t0']['native']['mac'],
                            selected_hard_mac_per_batch=profile['t0']['selected']['mac'],
                            aux_targets=aux_targets, aux_forward_mac=aux_forward,
                            aux_train_matmul_mac=aux_train, aux_seconds=aux_seconds))
        profiles[arm['label']] = dict(identity=key, **profile, zero_admitted=zero,
                                      partial_admitted=partial, feedback_probes=probes)
    return details, summary, dict(identity=identity, warm=warm, arms=profiles)


def run(args):
    import universal as u
    import util

    assert all(name.isidentifier() for name in (args.name, args.source, args.label))
    assert args.worlds and len(args.worlds) == len(set(args.worlds)) and args.threads > 0
    recipe = args.recipe.resolve()
    contents = recipe.read_bytes()
    recipe_sha = sha256(contents).hexdigest()
    arms = validate_recipe(json.loads(contents))
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    source_rel = 'v5/' + args.source
    source_receipt = direct.access(u, out, 'source', source_rel)
    discovery = direct.dose.st.Archive(u, source_rel, 'v5_qk_run')
    setup = u.read(discovery.file('config.json'))
    qr.validate_config(setup)
    tournament.source_arm(setup, args.label)
    dataset_rel = 'inputs/' + setup['data']
    receipts = dict((source_receipt, direct.access(u, out, 'dataset', dataset_rel)))
    source, dataset = direct.dose.open_archives(u, source_rel, dataset_rel)
    assert source.sha == discovery.sha
    source.file('config.json')
    manifest = source.manifest
    assert (manifest['steps'], manifest['tokens_per_arm']) == (data.STEPS, data.STEPS * data.BATCH)
    assert manifest['panel_order'] == list(qr.PANELS)
    assert manifest['old_seen_steps'] == list(qr.OLD_STEPS) and manifest['other_panel_steps'] == list(qr.BOUNDARIES)
    worlds = set(args.worlds)
    assert worlds <= set(setup['worlds']) & set(dataset.manifest['worlds'])
    records = compute.side.indexed([r for r in manifest['records'] if r['label'] == args.label and r['world'] in worlds],
                                   lambda row: row['world'], worlds)
    items = compute.side.indexed([r for r in dataset.manifest['records'] if r['world'] in worlds],
                                 lambda row: row['world'], worlds)
    replay_module = clock.replay
    r = replay_module.r
    modules = (*feedback_cost.source_modules(u, util), sys.modules[__name__], tournament, direct, clock, clock.drift,
               clock.online, clock.smooth, clock.base, direct.dose, replay_module, r, r.cache, r.credit,
               r.credit.s, r.profile, sys.modules['syn_report'])
    paths, hashes = direct.dose.sc.copy_sources(out, u, tuple(dict.fromkeys(modules)))
    for path in (Path(__file__).with_name('test_qk_traces.py').resolve(), u.REPO / 'tools/check_assets.py'):
        assert path.name not in hashes
        paths.append(path)
        hashes[path.name] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    with (out / 'src' / 'recipe.json').open('xb') as handle:
        handle.write(contents)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    trace_rows, summaries, profiles = [], [], {}
    for world in args.worlds:
        rows, summary, profile = world_run(u, source, dataset, setup, records[world], items[world], arms, recipe_sha)
        trace_rows.extend(rows)
        summaries.extend(summary)
        profiles[str(world)] = profile
    report.write_csv(out / 'onset.csv', trace_rows)
    report.write_csv(out / 'summary.csv', summaries)
    u.save(out / 'profiles.json', profiles)
    inputs = dict(source=source.finish(), dataset=dataset.finish())
    u.save(out / 'inputs.json', inputs)
    schema = dict(onset='One row per fork and completed mix update. k=0 is the original fork. Loss is the observed-batch objective before the update. A blank onset means no event in the observed prefix or an inapplicable quantity.',
                  router='Per-tensor maximum absolute FP64 difference between consecutive stored values. The 144-pair output shift is relative to the fork. Use gate probabilities for Gain and U modulation for shared, tied and direct_k. Hard flips only apply to Gain. Private K separation is maximum absolute component difference across the three private gain vectors.',
                  params='Nominal active parameters follow the original logical budgets. Tied has one logical bank in both paths. The active stored training count for tied includes the distinct bank slots addressed by the current batch. Gain logical counts include the frozen factors and stored counts include the cached matcher.',
                  mac='ATen mm, addmm and bmm matrix MACs from qk_compute.profile. Forward uses the original read, with no loss matrix operations. Backward is the profiled update less forward. Scalar operations, optimizer arithmetic and instrumentation are outside the matrix count. No extrapolation to full, k or terminal_k costs.',
                  inference='Profile one batch with the original hard path and verify aggregate sparse gather for Gain. Shared, tied and direct_k already execute one read. At t0 both Gain paths equal the merged warm public path exactly and match the original factored warm computation within atol=2e-5.',
                  guard='Forced zero and partial admission cases use copies of the original fork and the first mixed batch. The four-read guards mask writes on the full batch and retain the full-batch V gradient. Forward and update traces are measured per case.',
                  first_credit='On copies of the initial fork, use the first real mixed batch to measure native uncorrected FP32 and FP64 condition gradients before Adam. Analytic credit subtracts the public log likelihood before adding the log prior. The gate gradient applies the write mask and divides by full batch size. This diagnostic is outside the update profile.',
                  feedback='The original first eight updates have no recent probes. Late calibration uses actual stream words at the first eligible tick and disposable forced selections and recoverable labels, on a copy of the step-eight state. Counts and MAC increments depend on the number of paid probes. These cases do not advance the replay.',
                  warm='Original first update checks archived warm loss. Warmed profile applies the final warm batch and warm rates to a disposable copy of the archived warmed weights and Adam. Auxiliary costs are separately read from the verified prior ledger.')
    u.save(out / 'schema.json', schema)
    settings = dict(options=dict(vars(args), recipe=str(recipe)), command=[sys.executable, *sys.argv],
                    source_config=setup, recipe=arms, recipe_sha256=recipe_sha, device='cpu', dtype='float32',
                    torch=str(torch.__version__), numpy=np.__version__, python=sys.version, deterministic=True,
                    threads=args.threads, interop_threads=1, mix_updates=STEPS, schema=schema)
    u.save(out / 'settings.json', settings)
    direct.dose.sc.verify_sources(out, u, paths, hashes)
    assert u.sha(recipe) == u.sha(out / 'src' / 'recipe.json') == recipe_sha
    u.check_files(out, receipts)
    u.seal(out, dict(kind='v5_qk_traces', inputs=inputs, sources=hashes, settings=settings,
                     access_sha256=receipts, recipe_sha256=recipe_sha))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--source', required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--worlds', nargs='+', type=int, required=True)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=1)
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
