"""Replay Q15 read interventions or train paired arms from a verified Q12 fork."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
import math
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qk_aggregate as agg
import qk_data as data
import qk_report as report
import qk_run as qr
import syn_confirm as sc
import syn_transfer as st


DATASETS = {
    'q11b': 'v5a2', 'q12c': 'v5b2', 'q16a': 'v5c3',
    'q17sym': 'v5sym', 'q17dir': 'v5dir', 'q17rnd': 'v5rnd',
    'q20a': 'v5d4', 'q20sym': 'v5sym4', 'q20dir': 'v5dir4', 'q20rnd': 'v5rnd4',
    'q21a': 'v5e5', 'q22a': 'v5f6', 'q24a': 'v5e5',
}
SOURCE_DATASETS = dict(DATASETS, q27a='v5f6', q30a='v5g7', q49a='v5g8', q51a='v5g9',
                       q54a='v5h0', q57a='v5h1', q58a='v5h2', q62a='v5h3')
FEEDBACK_MODES = ('none', 'rescue', 'posterior', 'cycle', 'error', 'audit',
                  'moved', 'sampled', 'recent', 'recent_prior', 'recent_late')
CUE_INITIALIZATIONS = ('bothperm', 'rightperm', 'bothrot', 'rightrot')
INITIALIZATIONS = ('native', 'identity', 'weak', *CUE_INITIALIZATIONS, *agg.W_INITIALIZATIONS)
W_INIT_ARMS = frozenset(('qonly', 'kinit'))
NON_NATIVE_ARMS = frozenset(('prob', 'expected', 'channels', 'attention', 'scores'))
CUE_INIT_ARMS = frozenset(('qonly', 'kinit', 'prob'))
CUE_INIT_SEED_OFFSET = 2_000_119
# Each tuple holds the training read, Q/K parts, value path and reported reads.
ARMS = {
    'prob': ('probability', 'qk', 'shared', ('probability', 'hard')),
    'channels': ('channels', 'qk', 'shared', ('channels',)),
    'scores': ('scores', 'qk', 'shared', ('scores',)),
    'attention': ('attention', 'qk', 'shared', ('attention',)),
    'expected': ('expected', 'qk', 'shared', ('hard', 'probability')),
    'qonly': ('probability', 'q', 'shared', ('hard',)),
    'konly': ('probability', 'k', 'shared', ('hard',)),
    'vonly': ('probability', 'none', 'split', ('hard',)),
    'qkvs': ('probability', 'qk', 'split', ('hard',)),
    'qkvf': ('probability', 'qk', 'frozen', ('hard',)),
    'kinit': ('probability', 'k', 'shared', ('hard',)),
}
DEFAULT_ARMS = tuple(name for name in ARMS if name != 'kinit')
ONE_SIDE_ARMS = {
    part + suffix: (read, part, 'shared', deploy)
    for part in ('q', 'k')
    for suffix, read, deploy in (
        ('blend', 'channels', ('channels', 'hard')),
        ('score', 'scores', ('scores', 'hard')),
        ('attention', 'attention', ('attention', 'hard')),
        ('answer', 'probability', ('hard', 'probability')),
    )
}
ARMS.update(ONE_SIDE_ARMS)
ONE_SIDE_WRITE_ARMS = frozenset(('qblend', 'kblend', 'qanswer', 'kanswer'))
ENDPOINTS = {qr.JOINT: 'joint', data.STEPS: 'final'}
INTERVENTIONS = {
    **{read: (read, 'qk', 'native') for read in agg.READS},
    'hard_cycle': ('hard', 'qk', 'cycle'),
    'probability_cycle': ('probability', 'qk', 'cycle'),
    'hard_qonly': ('hard', 'q', 'native'),
    'hard_konly': ('hard', 'k', 'native'),
    'hard_warm_v': ('hard', 'qk', 'native'),
}
INTERVENTION_PANELS = ('old_seen', 'old_held', 'tail_held')


def evaluation_panels(step):
    if step in qr.BOUNDARIES:
        return qr.PANELS
    return ('old_seen',) if step in qr.OLD_STEPS else ()


def update_schedule(cfg, lr, gate_lr, v_lr):
    arm = dict(cfg['arm'], q=[0., lr, lr, lr], a=gate_lr, v=v_lr)
    return [qr.learning_rates(step, cfg['warm'], arm) for step in range(data.WARM + 1, data.STEPS + 1)]


def native_schedule(cfg):
    return [qr.learning_rates(step, cfg['warm'], cfg['arm']) for step in range(data.WARM + 1, data.STEPS + 1)]


@torch.no_grad()
def score_panel(model, panel, read, parts='qk', gate_action='native'):
    """Read all four functions in one call and reduce their metrics in FP64."""
    clean, pos = panel['y'], panel['pos']
    logits, attention = agg.predict(model, panel['x'].flatten(0, 1), read, parts, gate_action)
    scores = logits.double().numpy().reshape(*clean.shape, data.COLORS)
    weights = attention.double().numpy().reshape(*pos.shape, 4)
    assert np.isfinite(scores).all() and np.isfinite(weights).all()
    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(-1), 1., rtol=0, atol=8 * torch.finfo(attention.dtype).eps)
    pred, attn_pred = scores.argmax(-1), weights.argmax(-1)
    correct = pred == clean
    nll = data.expected_nll(scores.reshape(-1, data.COLORS), clean.reshape(-1)).reshape(clean.shape)
    mass = np.take_along_axis(weights, pos[..., None], axis=-1).squeeze(-1)
    log_p = scores - np.logaddexp.reduce(scores, axis=-1, keepdims=True)
    confidence = np.exp(log_p.max(-1))
    target_prob = np.exp(np.take_along_axis(log_p, clean[..., None], axis=-1).squeeze(-1))
    rows = []
    for e in range(4):
        mean_nll = float(nll[e].mean())
        rows.append(dict(n=len(clean[e]), accuracy=float(correct[e].mean()),
                         attn_acc=float((attn_pred[e] == pos[e]).mean()), attn_mass=float(mass[e].mean()),
                         nll=mean_nll, risk=mean_nll - report.ENTROPY,
                         confidence=float(confidence[e].mean()), target_probability=float(target_prob[e].mean())))
    return rows, correct


def acceptance(points, correct):
    result = report.run_metrics(points, correct)
    joint_ok = (result['tail_joint_worst_risk'] <= report.TAIL_R
                and result['tail_joint_worst_accuracy'] >= report.TAIL_ACC)
    strict = joint_ok and all(result[key] for key in ('warm_ok', 'hit', 'gate_mix', 'gate_post', 'tail_post_ok'))
    return dict(**result, joint_ok=joint_ok, strict=strict, miss=not result['hit'],
                answer_count_at_k=(data.WARM + result['restricted_k']) * data.BATCH)


def forward_mac(model, read, *, diagnostic):
    """Count dense matrix MACs per example for the implemented aggregation."""
    router = model.gate.head.weight.numel()
    match, value = agg.MATCH_MAC, 4 * data.COLORS
    if isinstance(model, agg.FreeMatch):
        assert read in ('hard', 'pick0', 'probability')
        match += agg.MATCH_MAC
    if read in ('hard', 'pick0'):
        return router + match + value
    if read == 'channels':
        return router + 4 * (32 + 24) + match + value
    if read in ('scores', 'attention'):
        return router + 4 * match + 4 * 4 + value
    return router + 4 * (match + value) + (4 * 4 if diagnostic else 0)


def parameter_counts(model, parts, value, read):
    budget = model.budget()
    private_qk = sum(getattr(model, name)[1:].numel() for name in ('Q', 'K') if name.lower() in parts and parts != 'none')
    if value == 'split':
        train_v = model.private_value.numel()
    else:
        train_v = model.V.numel() if value == 'shared' else 0
    condition = budget['condition_parameters'] if read not in ('hard', 'pick0', 'uniform') else 0
    extra_storage, details = 0, {}
    if isinstance(model, agg.FreeMatch):
        private_qk = budget['qk_trainable_parameters']
        details = dict(trainable_d_params=budget['d_trainable_parameters'],
                       nonfunctional_private_gain_slots=budget['nonfunctional_private_gain_slots'],
                       d_mac_per_route=budget['d_mac_per_route'])
    elif hasattr(model, 'Wprivate'):
        extra_storage = model.Wprivate.numel()
    return dict(params=budget['effective_parameters'], stored_params=budget['stored_parameters'] + extra_storage,
                trainable_params=private_qk + train_v + condition, trainable_qk_params=private_qk,
                trainable_value_params=train_v, trainable_condition_params=condition, **details)


def archived_endpoint(source, prefix, cfg, record, step, model):
    name = ENDPOINTS[step]
    path = source.file(f'{prefix}/{name}.pt')
    stamp = record[name]
    assert source.used[f'{prefix}/{name}.pt'] == stamp['file_sha256']
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['config'] == cfg and saved['step'] == saved['data_cursor'] == step
    assert saved['tokens'] == step * data.BATCH
    restored = deepcopy(model)
    restored.load_state_dict(saved['model'], strict=True)
    assert qr.weights_hash(restored) == saved['weights_sha256'] == stamp['weights_sha256']
    assert qr.weights_hash(restored, canonical=True) == saved['canonical_sha256'] == stamp['canonical_sha256']
    return restored, saved


def verify_hard_endpoint(model, panels, snapshots, step):
    for name in qr.PANELS:
        panel = panels[name]
        for key in ('y', 'pos'):
            np.testing.assert_array_equal(panel[key], snapshots[f'{name}_{key}'])
        i, = np.flatnonzero(snapshots[f'{name}_steps'] == step)
        # The archived hard path used one function per call and its original arithmetic.
        _, actual = qr.score_panel(model, panel, evaluate_fn=st.gain.evaluate)
        for key, values in actual.items():
            np.testing.assert_array_equal(values, snapshots[f'{name}_{key}'][i],
                                          err_msg=f'{name} {step} {key}')


def intervene(source, prefix, cfg, record, forked, warmed, panels, identity):
    rows = []
    recorded = report.read_metrics(source.file(f'{prefix}/metrics.csv'))
    with np.load(source.file(f'{prefix}/snapshots.npz'), allow_pickle=False) as snapshots:
        report.recount(snapshots, recorded)
        for step, name in ENDPOINTS.items():
            model, saved = archived_endpoint(source, prefix, cfg, record, step, forked)
            verify_hard_endpoint(model, panels, snapshots, step)
            fingerprint = saved['weights_sha256']
            warm_v = deepcopy(model)
            with torch.no_grad():
                warm_v.V.copy_(warmed.V)
            for condition, (read, parts, action) in INTERVENTIONS.items():
                reader = warm_v if condition == 'hard_warm_v' else model
                for panel in INTERVENTION_PANELS:
                    points, _ = score_panel(reader, panels[panel], read, parts, action)
                    for e, row in enumerate(points):
                        rows.append(dict(**identity, step=step, stage=name, checkpoint_sha256=fingerprint,
                                         condition=condition, read=read, parts=parts, gate_action=action,
                                         panel=panel, e=e, forward_mac=forward_mac(reader, read, diagnostic=True), **row))
            assert qr.weights_hash(model) == fingerprint
    return rows


def validate_initialization(operation, explicit_arms, init):
    if explicit_arms and not ONE_SIDE_ARMS.keys().isdisjoint(explicit_arms):
        assert operation == 'train' and init in ('native', 'identity'), (
            'One-sided readout arms require train with --init native or identity')
        if init == 'identity':
            assert set(explicit_arms) <= NON_NATIVE_ARMS | ONE_SIDE_ARMS.keys(), (
                '--init identity requires explicit arms that support identity initialization')
        return
    if init in agg.W_INITIALIZATIONS:
        assert operation == 'train' and explicit_arms and W_INIT_ARMS.issuperset(explicit_arms), (
            'Private matcher initialization requires train with explicit --arms from qonly, kinit')
    elif init in CUE_INITIALIZATIONS:
        assert operation == 'train' and explicit_arms and CUE_INIT_ARMS.issuperset(explicit_arms), (
            'Cue table initialization requires train with explicit --arms from qonly, kinit, prob')
    elif init != 'native':
        assert operation == 'train' and explicit_arms and NON_NATIVE_ARMS.issuperset(explicit_arms), (
            '--init identity and weak require train with explicit --arms from prob, expected, channels, attention, scores')


def validate_write(operation, explicit_arms, write):
    assert write in agg.WRITES
    if write in agg.ONE_SIDE_WRITES:
        assert operation == 'train' and explicit_arms and ONE_SIDE_WRITE_ARMS.issuperset(explicit_arms), (
            '--write guard, offset and gain_only require train with explicit --arms from qblend, kblend, qanswer, kanswer')
    elif write != 'all':
        assert operation == 'train' and explicit_arms and set(explicit_arms) <= {'qonly', 'kinit'}, (
            '--write requires train with explicit --arms from qonly, kinit')


def validate_feedback(operation, arms, init, write, feedback):
    if feedback != 'none':
        assert (operation, tuple(arms or ()), init, write) == ('train', ('kblend',), 'identity', 'guard'), (
            '--feedback requires --operation train --arms kblend --init identity --write guard')


def validate_free_lr(operation, arms, init, write, lr, free_lr):
    assert math.isfinite(free_lr) and free_lr >= 0
    assert init != 'wblank' or free_lr > 0, 'wblank requires positive --free-lr'
    if free_lr > 0:
        assert (operation == 'train' and arms and W_INIT_ARMS.issuperset(arms)
                and init in agg.W_INITIALIZATIONS and write in ('both', 'all') and lr > 0), (
            '--free-lr requires train with a W initialization, explicit qonly or kinit arms, write all or both, and positive --lr')


def cue_setup_mac(model, init):
    """Nominal setup MACs for explicit Householder QR and table products."""
    if init not in ('bothrot', 'rightrot'):
        return 0
    width = model.B.shape[1]
    rows = model.B.shape[0] + (model.A.shape[0] if init == 'bothrot' else 0)
    # Per reflector, count a dot product and rank-one update for each trailing
    # column in both the factorization and explicit Q formation.
    qr_mac = 4 * sum(size * (size - 1) for size in range(1, width + 1))
    return qr_mac + rows * width**2


@torch.no_grad()
def transform_cue_tables(model, seed, init):
    rng = torch.Generator(device='cpu').manual_seed(seed + CUE_INIT_SEED_OFFSET)
    width = model.B.shape[1]
    tables = (model.A, model.B) if init.startswith('both') else (model.B,)
    if init.endswith('perm'):
        order = torch.randperm(width, generator=rng, device='cpu')
        permutation = torch.empty_like(order)
        permutation[order] = order.roll(1)
        for table in tables:
            table.copy_(table.index_select(1, permutation.to(table.device)))
    else:
        noise = torch.randn((width, width), generator=rng, device='cpu', dtype=model.B.dtype)
        rotation, triangular = torch.linalg.qr(noise)
        rotation = rotation * (1 - 2 * (triangular.diagonal() < 0).to(rotation.dtype))
        for table in tables:
            table.copy_(table @ rotation.to(table))


def new_arm(warmed, forked, seed, name, *, init='native', free_lr=0.):
    if name in ONE_SIDE_ARMS or init in (*CUE_INITIALIZATIONS, *agg.W_INITIALIZATIONS):
        validate_initialization('train', (name,), init)
    assert init != 'wblank' or free_lr > 0
    if free_lr != 0:
        assert init in agg.W_INITIALIZATIONS
    _, parts, value, _ = ARMS[name]
    model, state = agg.fork(warmed, seed, prior_tables=(forked.A, forked.B), parts=parts, value=value,
                            free_lr=free_lr)
    state_dict = model.state_dict()
    for key, tensor in forked.state_dict().items():
        torch.testing.assert_close(state_dict[key], tensor, atol=0, rtol=0)
    if value == 'split':
        assert not model.private_value.count_nonzero()
    if init in agg.W_INITIALIZATIONS:
        model.private_match_settings = agg.install_private_match(model, init, parts, seed)
    elif init == 'identity':
        with torch.no_grad():
            model.Q[1:].fill_(1.)
            model.K[1:].fill_(1.)
    elif name == 'kinit' or (name in ONE_SIDE_ARMS and parts == 'k') or init == 'weak':
        rng = torch.Generator(device='cpu').manual_seed(seed)
        # Skip the native Q draws and use the next draws of the same local stream.
        torch.randn(model.Q[1:].shape, generator=rng, dtype=model.Q.dtype, device='cpu')
        noise = torch.randn(model.K[1:].shape, generator=rng, dtype=model.K.dtype, device='cpu')
        with torch.no_grad():
            model.K[1:].copy_(agg.SPEC['jitter'] * noise)
            if init == 'weak':
                model.Q[1:].add_(1.)
                model.K[1:].add_(1.)
    if init in CUE_INITIALIZATIONS:
        transform_cue_tables(model, seed, init)
    return model, state


@torch.no_grad()
def verify_private_match_start(model, forked, panels, parts):
    """Check every initial route against a zero-gain W baseline on all four functions."""
    baseline = deepcopy(model)
    baseline.Wprivate.copy_(forked.W)
    for panel in panels.values():
        x = panel['x'].flatten(0, 1)
        actual = agg._read(model, x, 'probability', parts, 'native')[:3]
        expected = agg._read(baseline, x, 'probability', parts, 'native')[:3]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        public = agg.predict(forked, x, 'pick0')
        torch.testing.assert_close((actual[1][:, 0], actual[2][:, 0]), public)
        if not actual[0].argmax(-1).any():
            torch.testing.assert_close(agg.predict(model, x, 'hard', parts), public)


def checkpoint(path, model, state, cfg, step):
    fingerprint = qr.weights_hash(model)
    torch.save(dict(config=cfg, step=step, data_cursor=step, tokens=step * data.BATCH,
                    model=model.state_dict(), optimizer=state.state_dict(), rng=torch.random.get_rng_state(),
                    weights_sha256=fingerprint, canonical_sha256=qr.weights_hash(model, canonical=True)), path)
    return fingerprint


def train_arm(out, u, name, source, prefix, cfg, record, warmed, forked, training, panels,
              schedule, archive_losses, warm_seconds, prior_seconds, identity, *, init='native', write='all', free_lr=0.,
              feedback='none'):
    validate_write('train', (name,), write)
    read, parts, value, deploy = ARMS[name]
    if init in agg.W_INITIALIZATIONS:
        assert write in ('all', 'both')
        deploy = ('hard', 'hard_cycle', 'pick0')
    seed = cfg['seed'] + 700000
    torch.manual_seed(seed)
    model, state = new_arm(warmed, forked, seed, name, init=init, free_lr=free_lr)
    fork_sha = qr.weights_hash(model)
    feedback_state, reference = None, None
    reference_stamps = {}
    if feedback != 'none':
        import qk_feedback

        probe_mac = forward_mac(model, 'probability', diagnostic=False)
        if feedback in qk_feedback.MATCHED_MODES:
            base_mac = forward_mac(model, read, diagnostic=False)
            reference = qk_feedback.MatchedFeedback(feedback, model, state, seed, probe_mac, base_mac)
            feedback_state = reference.history
        else:
            history_type = qk_feedback.RecentFeedback if feedback in qk_feedback.RECENT_MODES else qk_feedback.Feedback
            feedback_state = history_type(feedback, model.Q.device, probe_mac)
    setup = (dict(cue_init_seed=seed + CUE_INIT_SEED_OFFSET, setup_mac=cue_setup_mac(model, init))
             if init in CUE_INITIALIZATIONS else {})
    if init in agg.W_INITIALIZATIONS:
        verify_private_match_start(model, forked, panels, parts)
        setup = dict(model.private_match_settings, w_initial_routes_verified=True)
        if free_lr > 0:
            setup['free_lr'] = free_lr
    write_settings = dict(write=write) if write != 'all' else {}
    exact = (init == 'native' and name == 'prob' and cfg['arm']['spec'] == agg.SPEC
             and schedule == native_schedule(cfg))
    arm_dir = out / f'w{cfg["world"]}' / name
    arm_dir.mkdir(parents=True)
    settings = dict(identity=identity, source_config=cfg, arm=name, training_read=read, parts=parts, value=value,
                    init=init,
                    evaluation_reads=list(deploy), primary_read=deploy[0], seed=seed, fork_sha256=fork_sha,
                    source_fork_sha256=cfg['fork_weight_sha256'], exact_replay_required=exact, **setup, **write_settings)
    u.save(arm_dir / 'config.json', settings)
    points = {policy: {} for policy in deploy}
    correct = {policy: {} for policy in deploy}
    curves, trace, stamps = [], [], {}

    def measure(step):
        for panel in evaluation_panels(step):
            for policy in deploy:
                policy_read, action = ('hard', 'cycle') if policy == 'hard_cycle' else (policy, 'native')
                rows, hits = score_panel(model, panels[panel], policy_read, parts, action)
                for e, row in enumerate(rows):
                    points[policy][step, panel, e] = row
                    curves.append(dict(**identity, arm=name, init=init, train_read=read, inference=policy, step=step,
                                       tokens=step * data.BATCH, panel=panel, e=e, **row))
                if step in qr.BOUNDARIES:
                    correct[policy][step, panel] = hits

    measure(data.WARM)
    if init == 'identity':
        public, _ = score_panel(forked, panels['old_seen'], 'pick0')
        fields = ('accuracy', 'risk')
        expected = [public[0][field] for field in fields]
        for policy in deploy:
            e0 = points[policy][data.WARM, 'old_seen', 0]
            np.testing.assert_allclose([e0[field] for field in fields], expected, rtol=0, atol=5e-6,
                                       err_msg=f"Identity warm E0 differs from public for world {cfg['world']}, {name}/{policy}")
    for step, rates in enumerate(schedule, data.WARM + 1):
        x, y = training[0][step - 1], training[1][step - 1]
        started = perf_counter()
        if reference is not None:
            update = reference.step(model, state, x, y, rates=rates, number=step)
        elif feedback_state is None:
            update = agg.step(model, state, x, y, rates=rates, read=read, parts=parts, value=value, write=write)
        else:
            update = qk_feedback.step(model, state, x, y, rates=rates, number=step, feedback=feedback_state)
        elapsed = perf_counter() - started
        loss = float(update['loss'])
        assert math.isfinite(loss), (name, step, loss)
        q_rates = np.broadcast_to(rates['lr_q'], (4,)).copy()
        if parts == 'none' or (free_lr > 0 and model.blank_match):
            q_rates[:] = 0.
        private_steps = state.private_value_steps.tolist() if value == 'split' else None
        trace.append(dict(step=step, loss=loss, seconds=elapsed, lr_q=q_rates.tolist(), lr_c=rates['lr_c'],
                          lr_v=rates['lr_v'] if value == 'shared' else 0.,
                          lr_private_v=rates['lr_v'] if value == 'split' else 0., qk_steps=state.qk_steps.tolist(),
                          condition_steps=int(state.condition_steps.item()), value_steps=int(state.value_steps.item()),
                          private_value_steps=private_steps, loads=update['loads'].tolist(),
                          gate_loads=update['gate_loads'].tolist(), responsibility_mass=update['responsibility_mass'].tolist()))
        if write != 'all':
            trace[-1].update(admitted=update['admitted'], assigned_load=update['assigned_load'].tolist())
        if feedback_state is not None:
            trace[-1].update(update['feedback'])
        if free_lr > 0:
            trace[-1].update({key: update[key].tolist() for key in ('lr_D', 'D_steps', 'D_grad_norm', 'D_delta_norm')})
        if exact:
            assert loss == archive_losses[step - 1], (cfg['world'], name, step, loss, archive_losses[step - 1])
        measure(step)
        if step in ENDPOINTS:
            endpoint = ENDPOINTS[step]
            stamp = checkpoint(arm_dir / f'{endpoint}.pt', model, state, settings, step)
            stamps[endpoint] = stamp
            if reference is not None:
                reference_stamps[f'reference_{endpoint}_sha256'] = qr.weights_hash(reference.model)
            if exact:
                _, saved = archived_endpoint(source, prefix, cfg, record, step, model)
                assert stamp == saved['weights_sha256']
                torch.testing.assert_close(model.state_dict(), saved['model'], atol=0, rtol=0)
                torch.testing.assert_close(state.state_dict(), saved['optimizer'], atol=0, rtol=0)
    report.write_csv(arm_dir / 'updates.csv', trace)
    mix_seconds = sum(row['seconds'] for row in trace[:data.MIX])
    review_seconds = sum(row['seconds'] for row in trace[data.MIX:])
    mac = forward_mac(model, read, diagnostic=False)
    runs, retention = [], []
    for policy in deploy:
        key = dict(**identity, arm=name, init=init, train_read=read, inference=policy,
                   primary=policy == deploy[0], parts=parts, value=value, **write_settings)
        metrics = acceptance(points[policy], correct[policy])
        runs.append(dict(**key, **metrics, **parameter_counts(model, parts, value, read),
                         fork_sha256=fork_sha, joint_sha256=stamps['joint'], final_sha256=stamps['final'],
                         exact_source_replay=exact,
                         forward_mac=forward_mac(model, 'hard' if policy == 'hard_cycle' else policy, diagnostic=True),
                         train_forward_mac_per_example=mac, mix_forward_mac=mac * data.MIX * data.BATCH,
                         main_forward_mac=mac * (data.MIX + data.REVIEW) * data.BATCH,
                         warm_seconds=warm_seconds, prior_seconds=prior_seconds, mix_seconds=mix_seconds,
                         review_seconds=review_seconds, main_seconds=mix_seconds + review_seconds,
                         logical_seconds_with_prior=warm_seconds + prior_seconds + mix_seconds + review_seconds,
                         main_tokens_per_second=(data.MIX + data.REVIEW) * data.BATCH / (mix_seconds + review_seconds),
                         **setup))
        if reference is not None:
            runs[-1].update(reference.accounting(trace), **reference_stamps)
        elif feedback_state is not None:
            runs[-1].update(qk_feedback.accounting(feedback_state, trace, mac))
        retention.extend(report.detail_rows(key, points[policy], correct[policy]))
    return runs, curves, retention


def process_world(out, options, world, record, item, source_cfg, source_sha, dataset_sha):
    import universal as u

    source_name, label = options['source'], options['label']
    source = st.Archive(u, 'v5/' + source_name, 'v5_qk_run')
    dataset = st.Archive(u, 'inputs/' + source_cfg['data'], 'v5_qk_evidence')
    assert (source.sha, dataset.sha) == (source_sha, dataset_sha)
    assert record['dir'] == f'w{world}_{label}'
    prefix = 'train/' + record['dir']
    cfg = u.read(source.file(f'{prefix}/config.json'))
    archived = u.read(source.file(f'{prefix}/metrics.json'))
    source_arm, = (arm for arm in source_cfg['arms'] if arm['label'] == label)
    assert cfg == archived['config'] and cfg['world'] == world and cfg['arm'] == source_arm
    assert cfg['seed'] == world + source_cfg['seed_offset'] and cfg['warm'] == source_cfg['warm']
    assert cfg['data'] == source_cfg['data'] and cfg['data_manifest_sha256'] == dataset.sha
    assert cfg['warm_sha256'] == record['warm_sha256'] and archived['step'] == data.STEPS
    assert archived['tokens'] == data.STEPS * data.BATCH
    assert all(archived['checkpoints'][name] == record[name] for name in ENDPOINTS.values())
    assert item['file'] == f'w{world}.npz' and item['sha'] == dataset.manifest['files'][item['file']] == cfg['data_file_sha256']
    training, panels, stream = qr.read_world(dataset.file(item['file']), item['sha'], u)
    assert stream == record['stream_sha256'] == cfg['stream_sha256']
    forked, _ = st.load_fork(source, cfg, training)
    with torch.random.fork_rng(devices=[]):
        warmed = st.core.Head(source_arm['d'], source_arm['c'], device='cpu', dtype=torch.float32)
    warm = torch.load(source.file(cfg['warm_checkpoint']), map_location='cpu', weights_only=True)
    warmed.load_state_dict(warm['model'], strict=True)
    assert qr.weights_hash(warmed, canonical=True) == cfg['warm_sha256']
    identity = dict(source=source_name, label=label, data=cfg['data'], world=world,
                    stream_sha256=stream, data_sha256=item['sha'], warm_sha256=cfg['warm_sha256'],
                    prior_sha256=cfg['prior_checkpoint_sha256'])
    if options['operation'] == 'intervene':
        tables = {'interventions': intervene(source, prefix, cfg, record, forked, warmed, panels, identity)}
    else:
        # An archived protection rule may identify the source fork. All Q15 training uses the bare recipe.
        assert {key: value for key, value in forked.spec.items() if key != 'write'} == agg.SPEC
        schedule = update_schedule(cfg, options['lr'], options['gate_lr'], options['v_lr'])
        with np.load(source.file(f'{prefix}/updates.npz'), allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['step'], np.arange(1, data.STEPS + 1))
            np.testing.assert_array_equal(archive['tokens'], archive['step'] * data.BATCH)
            losses = archive['loss']
            warm_seconds = float(archive['step_seconds'][:data.WARM].sum(dtype=np.float64))
        prior_seconds = archived['prior']['step_seconds']
        tables = dict(runs=[], curves=[], retention=[])
        for name in options['arms']:
            result = train_arm(out, u, name, source, prefix, cfg, record, warmed, forked, training, panels,
                               schedule, losses, warm_seconds, prior_seconds, identity, init=options['init'],
                               **{key: options[key] for key in ('write', 'free_lr', 'feedback') if key in options})
            for key, rows in zip(tables, result, strict=True):
                tables[key].extend(rows)
    return tables, dict(source=source.finish(), dataset=dataset.finish())


def run(args):
    import universal as u
    import util

    assert args.name.isidentifier() and args.label.isidentifier()
    assert args.worlds and len(args.worlds) == len(set(args.worlds)) and args.workers > 0
    assert all(math.isfinite(rate) and rate >= 0 for rate in (args.lr, args.gate_lr, args.v_lr))
    assert args.operation == 'train' or args.arms is None
    arms = DEFAULT_ARMS if args.arms is None else tuple(args.arms)
    assert len(arms) == len(set(arms)) and set(arms) <= ARMS.keys()
    validate_initialization(args.operation, args.arms, args.init)
    write = getattr(args, 'write', 'all')
    validate_write(args.operation, args.arms, write)
    feedback = getattr(args, 'feedback', 'none')
    validate_feedback(args.operation, args.arms, args.init, write, feedback)
    if args.init in agg.W_INITIALIZATIONS:
        assert write in ('all', 'both'), 'Private matcher initialization supports --write all or both'
    free_lr = getattr(args, 'free_lr', 0.)
    validate_free_lr(args.operation, args.arms, args.init, write, args.lr, free_lr)
    one_side = [name for name in arms if name in ONE_SIDE_ARMS]
    options = {key: value for key, value in vars(args).items() if key not in ('write', 'free_lr', 'feedback')}
    feedback_sources = ()
    if feedback != 'none':
        import qk_feedback

        options['feedback'] = feedback
        feedback_sources = (qk_feedback,)
    if free_lr > 0:
        options['free_lr'] = free_lr
    options['arms'] = arms if args.operation == 'train' else ()
    if write != 'all':
        options['write'] = write
    source_rel, data_rel = 'v5/' + args.source, 'inputs/' + SOURCE_DATASETS[args.source]
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    flags = [field for rel in (source_rel, data_rel) for field in ('--asset', u.registry_id(rel))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    source = st.Archive(u, source_rel, 'v5_qk_run')
    dataset = st.Archive(u, data_rel, 'v5_qk_evidence')
    assert source.manifest['data_asset'] == dataset.manifest['id']
    assert source.manifest['data_manifest_sha256'] == dataset.sha
    fields = ('span', 'batch', 'warm', 'mix', 'review', 'eval_rows', 'noise')
    assert tuple(dataset.manifest[key] for key in fields) == (45, data.BATCH, data.WARM, data.MIX, data.REVIEW,
                                                             data.EVAL_ROWS, data.NOISE)
    cfg = u.read(source.file('config.json'))
    assert cfg['data'] == SOURCE_DATASETS[args.source]
    records = {row['world']: row for row in source.manifest['records'] if row['label'] == args.label}
    items = {row['world']: row for row in dataset.manifest['records']}
    assert len(records) == sum(row['label'] == args.label for row in source.manifest['records'])
    assert len(items) == len(dataset.manifest['records'])
    assert set(args.worlds) <= records.keys() & items.keys() & set(cfg['worlds'])
    prefix_bank = sys.modules[st.latent.PrefixRouter.__module__]
    paths, hashes = sc.copy_sources(out, u, (sys.modules[__name__], agg, st, qr, report, data, st.core,
                                            st.gain, st.latent, st.prior, prefix_bank, prefix_bank.learn,
                                            sys.modules[st.TopKSAE.__module__], u, util, *feedback_sources))
    settings = dict(options=options, command=[sys.executable, *sys.argv], torch=str(torch.__version__),
                    numpy=np.__version__, worker_threads=1, deterministic=True, source_config=cfg,
                    schedule='Reuse the source ramp and review freeze schedule with the requested private QK, gate and V rates. Public Q/K has zero LR.',
                    evaluation='All panels at post-fork warm, joint and final. Old-seen at the remaining original old_seen steps. Report each policy independently.',
                    thresholds=dict(warm_accuracy=report.BASE_ACC, warm_risk=report.WARM_R,
                                    protection_margin=report.PROTECTION_MARGIN, tail_accuracy=report.TAIL_ACC,
                                    tail_risk=report.TAIL_R, streak=report.STREAK, mix_grid=report.MIX_GRID,
                                    review_grid=report.REVIEW_GRID, target_entropy=report.ENTROPY),
                    mac='Main-stage forward matrix MACs, including mixtures of row scores or attention and inference diagnostic attention. Exclude optimizer, backward, pointwise operations, and warm/prior compute.',
                    kinit='Draw private K at zero center and Q12c jitter from the same seeded local generator after the native Q draw. Q is unit during reads.',
                    strict='Original warm, hit, mix and review protection, plus final tail pass and joint worst tail thresholds.')
    if one_side:
        settings['one_sided_readout'] = dict(
            arms={name: dict(training_read=read, parts=parts, value=value, primary_read=deploy[0],
                             evaluation_reads=list(deploy))
                  for name in one_side for read, parts, value, deploy in (ARMS[name],)},
            write=write, init=args.init,
            start='Native Q and K forks match qonly and kinit respectively. Identity sets all gains to one.',
            scope='One private gain side is updated. The other side uses unit gains in every read. All arms share frozen W and a trainable shared V.',
            equivalence='With the other gain side fixed, each row score is linear in the active gain. Mixing gains and mixing row scores therefore agree up to floating-point arithmetic.',
        )
    if write in agg.ONE_SIDE_WRITES:
        settings['selective_write'] = dict(
            mode=write, public_cut=agg.PUBLIC_WRITE_CUT, rotated_shift=agg.WRITE_ROLL,
            rule='Admit rows with detached visible public prior below the cut. Offset rolls the mask within the batch. Guard and offset apply it to private gains, gate and cue tables. Gain_only applies it to private gains. Condition Adam pauses when its mask admits zero rows.',
            objective='Channels differentiates masked per-example CE from one fused read and computes no answer posterior. Probability uses masked answer-posterior credit. Both use the full batch denominator and give shared V the ordinary full-batch gradient.',
            trace='Assigned load sums detached route mass over admitted rows before scheduled LR and clock decisions. Responsibility mass sums the same route mass over all rows. Route mass is the prefix prior for channels and the answer posterior for probability. Loads count the corresponding argmax. The trace records scheduled condition LR and actual Adam clocks.',
        )
    elif write != 'all':
        settings['selective_write'] = dict(
            mode=write, public_cut=agg.PUBLIC_WRITE_CUT, rotated_shift=agg.WRITE_ROLL,
            mass_cut=agg.EXPERT_WRITE_MASS,
            rule='Private admits rows with detached visible public prior below the cut. Rotated rolls that mask within the batch. Both also masks gate and cue-table credit, and pauses condition Adam on zero admissions. Mass keeps full gradients and skips experts below the mass cut.',
            objective='Original full-batch mixture loss and V gradient. Masked posterior credit uses the original full-batch denominator.',
            trace='Admitted is the number of admitted rows, or the full batch for mass. Assigned load sums detached posterior over admitted rows before mass or LR skipping. QK steps record actual Adam clock advances.',
        )
    if args.init in CUE_INITIALIZATIONS:
        settings['cue_initialization'] = dict(
            mode=args.init, seed_offset=CUE_INIT_SEED_OFFSET,
            tables=['A', 'B'] if args.init.startswith('both') else ['B'],
            permutation='CPU randperm defines one coordinate cycle via T[order] = order.roll(1); apply columns T.',
            rotation='CPU QR of an independent standard normal square matrix. Multiply Q columns by the sign of diag(R), with zero positive. Right-multiply each selected table by the same Q.',
            scope='Transform the selected gate input tables once after fork verification and native gain initialization. The tables continue training with the original schedule.',
            setup_mac='Logged per arm. Permutation is an index gather with zero MACs. Rotation counts nominal Householder trailing-column updates for QR and explicit Q, plus one dense table product per transformed table. Excludes scalar work and main-stage MAC totals.',
        )
    if args.init in agg.W_INITIALIZATIONS:
        settings['private_match'] = dict(
            mode=args.init, seed_offset=agg.W_SEED_OFFSET,
            start='Zero active private gains after strict warm-fork verification. Public uses W. Each private route uses the same frozen Wprivate.',
            permutation='Independent row and column permutations from the same seed for wperm and wtop4perm.',
            spectrum='FP64 SVD. Retain or remove the leading four directions, match the original Frobenius norm, and cast to model dtype. Log the retained fraction of squared Frobenius norm before renormalizing.',
            sign='Independent random signs on Q rows for qonly or K columns for kinit.',
            scope='Count the additional matrix in stored elements. One-off SVD, reconstruction and other setup are excluded from main-stage MACs and update timing.',
        )
    if free_lr > 0:
        settings['free_match'] = dict(
            rate=free_lr, shape=[3, 32, 24],
            scores='Add f^T D_e key before attention softmax with unscaled query and key features. Public executes the same products with a fixed zero D.',
            schedule='Use the fixed free LR on steps with nonzero scheduled private QK LR and positive assigned posterior mass. The private D clocks count those steps independently. Both masks D credit using the original batch denominator.',
            blank='Wprivate is zero and all private gain updates are disabled. The D schedule still uses the source QK eligibility.',
            mac_per_executed_route=agg.MATCH_MAC,
        )
    if feedback != 'none':
        settings['feedback'] = qk_feedback.settings(feedback)
    u.save(out / 'settings.json', settings)
    workers = min(args.workers, len(args.worlds))
    finished = {}
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context('spawn'), initializer=qr.cpu_setup) as pool:
        futures = {pool.submit(process_world, out, options, world, records[world], items[world], cfg,
                               source.sha, dataset.sha): world for world in args.worlds}
        for future in as_completed(futures):
            world = futures[future]
            try:
                finished[world] = future.result()
            except Exception as error:
                progress.write(json.dumps(dict(world=world, status='failed', error=repr(error))) + '\n')
                raise
            progress.write(json.dumps(dict(world=world, status='complete')) + '\n')
    tables = {}
    for world in args.worlds:
        results, inputs = finished[world]
        for key, rows in results.items():
            tables.setdefault(key, []).extend(rows)
        for archive, key in ((source, 'source'), (dataset, 'dataset')):
            assert inputs[key]['path'] == str(archive.path) and inputs[key]['sha256'] == archive.sha
            for name, digest in inputs[key]['files'].items():
                assert archive.manifest['files'][name] == digest
                archive.used[name] = digest
    for key, rows in tables.items():
        report.write_csv(out / f'{key}.csv', rows)
    inputs = dict(source=source.finish(), dataset=dataset.finish())
    u.save(out / 'inputs.json', inputs)
    sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == receipt_sha
    u.seal(out, dict(kind='v5_qk_aggregate', config=options, inputs=inputs, sources=hashes,
                     access_sha256=receipt_sha, worlds=args.worlds, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--source', choices=SOURCE_DATASETS, required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--operation', choices=('intervene', 'train'), required=True)
    parser.add_argument('--arms', choices=ARMS, nargs='+')
    parser.add_argument('--init', choices=INITIALIZATIONS, default='native')
    parser.add_argument('--write', choices=agg.WRITES, default='all')
    parser.add_argument('--lr', type=float, default=.03)
    parser.add_argument('--free-lr', type=float, default=0.)
    parser.add_argument('--gate-lr', type=float, default=.036)
    parser.add_argument('--v-lr', type=float, default=.004)
    parser.add_argument('--feedback', choices=FEEDBACK_MODES, default='none')
    return parser.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
