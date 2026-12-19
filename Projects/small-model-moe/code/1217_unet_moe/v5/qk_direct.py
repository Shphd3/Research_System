"""Compare continuous key modulation with shared and tied query modulation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import csv
from hashlib import sha256
import json
import math
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

import qk_dose as dose
import qk_online as online


qr, data, report, prior = dose.qr, dose.data, dose.report, dose.prior
core, ar = qr.core, dose.ar
compute, smooth = online.qc.c, online.smooth
MODES = ('shared', 'tied', 'direct_k')
CONDITION = ('A', 'B', 'U')
ALPHAS = {'event': online.ALPHA, 'slow': .03}
POLICIES = ('live', *ALPHAS)


class DirectK(core.Head):
    """One attention read with a visible-cue gain on the 24 key features."""

    def __init__(self, warmed):
        nn.Module.__init__(self)
        self.mode, self.width, self.cond_width = 'shared', warmed.width, warmed.cond_width
        for name in ('A', 'B', 'Q', 'K', 'V'):
            self.register_parameter(name, nn.Parameter(getattr(warmed, name).detach().clone()))
        self.U = nn.Parameter(warmed.U.new_zeros(self.cond_width, 24))

    def _predict(self, x, group):
        f, keys, colors, a, b = core.cue_features(x, self.Q.dtype)
        gain = 1 + (self.A[a] * self.B[b]) @ self.U
        query = torch.bmm(f.unsqueeze(1), self.Q.expand(len(x), -1, -1))
        row_keys = torch.bmm(keys * gain.unsqueeze(1), self.K.expand(len(x), -1, -1))
        scores = torch.bmm(row_keys, query.transpose(1, 2)).squeeze(-1) / math.sqrt(self.width)
        attention = scores.softmax(dim=1)
        logits = torch.bmm(attention.unsqueeze(1), self.V[colors]).squeeze(1)
        return logits, attention

    def budget(self):
        budget = super().budget()
        budget['forward_mac_per_example'] -= (32 - 24) * self.cond_width
        return budget


def validate_recipe(arms):
    assert isinstance(arms, list) and arms
    labels = set()
    for arm in arms:
        assert arm.keys() == {'label', 'mode', 'q', 'a', 'v'}
        label, mode = arm['label'], arm['mode']
        assert label.isidentifier() and label not in labels and mode in MODES
        labels.add(label)
        q = arm['q']
        if isinstance(q, list):
            assert mode == 'tied' and len(q) == 4
        rates = (*q, arm['a'], arm['v']) if isinstance(q, list) else (q, arm['a'], arm['v'])
        assert all(type(rate) in (int, float) and math.isfinite(rate) and rate >= 0 for rate in rates)
    return arms


@torch.no_grad()
def start(warmed, mode, tables):
    if mode == 'direct_k':
        model = DirectK(warmed)
        adam = core.AdamState(model)
    else:
        model, adam = core.fork(warmed, mode)
    model.A.copy_(tables[0])
    model.B.copy_(tables[1])
    return model, adam


def load_condition(source, cfg, warmed, training):
    spec = cfg['arm']
    initial = warmed.A, warmed.B
    if 'prior' not in spec:
        return initial, None
    name = cfg['prior_checkpoint']
    saved = torch.load(source.file(name), map_location='cpu', weights_only=True)
    assert source.used[name] == cfg['prior_checkpoint_sha256']
    recipe = spec['prior']
    metadata = saved['config']
    expected = dict(world=cfg['world'], seed=cfg['seed'], d=spec['d'], c=spec['c'], prior=recipe,
                    warm_sha256=cfg['warm_sha256'], stream_sha256=cfg['stream_sha256'])
    assert all(metadata[key] == value for key, value in expected.items())
    prompts = training[0][:data.WARM, :, 42:44]
    assert metadata['prompt_sha256'] == source.u.digest(prompts.contiguous().numpy())
    assert saved['step'] == data.WARM and saved['targets'] == data.WARM * data.BATCH
    trained = prior.Tables(*initial)
    trained.load_state_dict(saved['model'], strict=True)
    assert prior.condition_hash(*initial) == saved['initial_sha256']
    assert prior.condition_hash(trained.A, trained.B) == saved['trained_sha256']
    tables = saved['condition']['A'], saved['condition']['B']
    torch.testing.assert_close(tables, prior.condition_tables(*initial, trained, recipe, prompts=prompts,
                                                             seed=cfg['seed']), atol=0, rtol=0)
    assert prior.condition_hash(*tables) == saved['condition_init_sha256'] == cfg['condition_init_sha256']
    return tables, source.used[name]


@torch.no_grad()
def verify_start(model, warmed, panels, condition_sha):
    assert prior.condition_hash(model.A, model.B) == condition_sha
    assert not model.U.count_nonzero()
    for panel in panels.values():
        words = panel['x'].flatten(0, 1)
        torch.testing.assert_close(core.evaluate(model, words), core.evaluate(warmed, words), atol=0, rtol=0)


def tensor_bytes(tensors):
    return sum(value.numel() * value.element_size() for value in tensors)


class Shadow:
    def __init__(self, model, alpha):
        self.alpha = alpha
        self.live = {key: getattr(model, key) for key in CONDITION}
        started = perf_counter()
        self.tensors = {key: value.detach().clone() for key, value in self.live.items()}
        self.init_seconds = perf_counter() - started
        self.seconds = []
        self.updates = 0

    @torch.no_grad()
    def advance(self, before, after):
        written = after - before
        assert written in (0, 1)
        seconds = 0.
        if written:
            started = perf_counter()
            for key, value in self.tensors.items():
                value.lerp_(self.live[key], self.alpha)
            seconds = perf_counter() - started
            self.updates += 1
        self.seconds.append(seconds)


@torch.no_grad()
def deploy(scratch, live, overlay):
    scratch.load_state_dict(live.state_dict(), strict=True)
    for key, value in overlay.items():
        getattr(scratch, key).copy_(value)
    return scratch


def parameter_budget(model, schedule):
    counts = model.budget()
    active = {key: any(np.any(np.asarray(row[key]) != 0) for row in schedule) for key in ('lr_q', 'lr_c', 'lr_v')}
    blocks = ('qk_effective', 'condition_parameters', 'value_parameters')
    trainable = sum(counts[key] for key, enabled in zip(blocks, active.values(), strict=True) if enabled)
    return dict(logical_params=counts['effective_parameters'], stored_params=counts['stored_parameters'],
                nominal_active_params=counts['effective_parameters'], trainable_params=trainable,
                qk_adam_groups=counts['qk_adam_groups'], forward_mac_per_example=counts['forward_mac_per_example'])


def costs(k, seconds, shadow, warm_seconds, warm_mac, main_mac, auxiliary):
    targets, aux_forward, aux_train, prior_seconds = auxiliary
    result = dict(warm_seconds=warm_seconds, prior_seconds=prior_seconds, warm_forward_mac=warm_mac,
                  aux_targets=targets, aux_forward_mac=aux_forward, aux_train_matmul_mac=aux_train,
                  shadow_bytes=tensor_bytes(shadow.tensors.values()) if shadow else 0,
                  ema_entries=sum(t.numel() for t in shadow.tensors.values()) if shadow else 0,
                  ema_updates=shadow.updates if shadow else 0)
    for name, stop in (('at_k', k), ('mix', data.MIX), ('full', len(seconds))):
        ema = shadow.init_seconds + sum(shadow.seconds[:stop]) if shadow else 0.
        update = sum(seconds[:stop])
        examples = (data.WARM + stop) * data.BATCH
        fields = dict(seconds=warm_seconds + prior_seconds + update + ema, update_seconds=update,
                      ema_seconds=ema, observed_examples=examples, total_supervision_events=examples + targets,
                      forward_mac=warm_mac + aux_forward + stop * data.BATCH * main_mac)
        result.update({f'{key}_{name}': value for key, value in fields.items()})
    return result


def measure(reader, panels, step, points, correct):
    for name in ar.evaluation_panels(step):
        rows, details = qr.score_panel(reader, panels[name], evaluate_fn=core.evaluate)
        for row in rows:
            points[step, name, row['e']] = {key: row[key] for key in ('n', *report.STAT_FIELDS)}
        if step in qr.BOUNDARIES:
            correct[step, name] = details['pred'] == panels[name]['y']


def quality(points, correct):
    original = {key: value.item() if isinstance(value, np.generic) else value
                for key, value in ar.acceptance(points, correct).items()}
    stable_mid = original['strict'] and all(
        point['accuracy'] >= report.TAIL_ACC and point['risk'] <= report.TAIL_R
        for k in report.MIX_GRID if k >= 192 for e in (1, 2, 3)
        for point in (points[data.WARM + k, 'old_seen', e],))
    return dict(**original, **online.sustained(points, original), stable_mid=stable_mid)


def endpoint(u, dest, name, step, config, model, adam, scratch, shadows):
    path = dest / f'{name}.pt'
    live_hash = ar.checkpoint(path, model, adam, config, step)
    stamps = dict(live_sha256=live_hash, live_file_sha256=u.sha(path),
                  adam_sha256=smooth.tensor_hash(u.digest, adam.state_dict()))
    overlays = {key: value.tensors for key, value in shadows.items()}
    policies = {'live': dict(weights_sha256=live_hash, overlay_sha256=None)}
    for policy, overlay in overlays.items():
        policies[policy] = dict(weights_sha256=qr.weights_hash(deploy(scratch, model, overlay)),
                                overlay_sha256=smooth.tensor_hash(u.digest, overlay))
    path = dest / f'{name}_shadow.pt'
    torch.save(dict(step=step, **stamps, policies=policies, overlays=overlays), path)
    return dict(**stamps, shadow_file_sha256=u.sha(path), policies=policies)


def replay_matches(arm, source_arm):
    return all(arm[key] == source_arm[key] for key in ('mode', 'q', 'a', 'v'))


def train_arm(u, dest, model, adam, identity, arm, source_cfg, train, panels, warm_cost, auxiliary, reference):
    dest.mkdir()
    recipe = dict(source_cfg['arm'], **arm)
    schedule = [qr.learning_rates(step, source_cfg['warm'], recipe) for step in range(data.WARM + 1, data.STEPS + 1)]
    budget = parameter_budget(model, schedule)
    scratch = deepcopy(model).eval()
    shadows = {key: Shadow(model, alpha) for key, alpha in ALPHAS.items()}
    points, correct = ({key: {} for key in POLICIES} for _ in range(2))
    config = dict(identity=identity, recipe=arm, warm=source_cfg['warm'], ramp=recipe['ramp'], review=recipe['review'],
                  condition_tensors=CONDITION, alphas=ALPHAS)
    trace, seconds, stamps = [], [], {}

    def check(step):
        for policy in POLICIES:
            if policy == 'live':
                scratch.load_state_dict(model.state_dict(), strict=True)
            else:
                deploy(scratch, model, shadows[policy].tensors)
            measure(scratch, panels, step, points[policy], correct[policy])

    check(data.WARM)
    assert all(points[policy] == points['live'] for policy in ALPHAS)
    for step, rates in enumerate(schedule, data.WARM + 1):
        before = adam.condition_steps.item()
        result, elapsed = qr.update_batch(model, adam, *(field[step - 1] for field in train), rates, step_fn=core.step)
        after = adam.condition_steps.item()
        for shadow in shadows.values():
            shadow.advance(before, after)
        row = qr.record_update(result, elapsed, rates)
        if reference is not None:
            archived, _, _ = reference
            for key, value in row.items():
                if key != 'step_seconds':
                    np.testing.assert_array_equal(value, archived[key][step - 1], err_msg=f'{step}/{key}')
        trace.append(dict(step=step, tokens=step * data.BATCH, condition_write=after - before,
                          **{key: np.asarray(value).tolist() for key, value in row.items()},
                          **{f'{key}_ema_seconds': shadow.seconds[-1] for key, shadow in shadows.items()}))
        seconds.append(elapsed)
        if step in qr.OLD_STEPS:
            check(step)
        if step in ar.ENDPOINTS:
            name = ar.ENDPOINTS[step]
            stamps[name] = endpoint(u, dest, name, step, config, model, adam, scratch, shadows)
            if reference is not None:
                _, _, archived_endpoints = reference
                saved = archived_endpoints[name]
                torch.testing.assert_close(model.state_dict(), saved['model'], atol=0, rtol=0)
                torch.testing.assert_close(adam.state_dict(), saved['optimizer'], atol=0, rtol=0)
                assert stamps[name]['live_sha256'] == saved['weights_sha256']
                assert qr.weights_hash(model, canonical=True) == saved['canonical_sha256']
    if reference is not None:
        assert points['live'] == reference[1]
    report.write_csv(dest / 'updates.csv', trace)
    u.save(dest / 'evidence.json', dict(**config, endpoints=stamps, exact_source_replay=reference is not None,
                                      ema_init_seconds={key: shadow.init_seconds for key, shadow in shadows.items()}))
    rows, curves = [], []
    for policy in POLICIES:
        scored = points[policy]
        metrics = quality(scored, correct[policy])
        shadow = shadows[policy] if policy != 'live' else None
        accounting = costs(metrics['restricted_k'], seconds, shadow, *warm_cost, budget['forward_mac_per_example'], auxiliary)
        hashes = {}
        for end, values in stamps.items():
            hashes.update({f'{end}_{key}': values[key] for key in ('live_sha256', 'live_file_sha256', 'adam_sha256', 'shadow_file_sha256')})
            hashes.update({f'{end}_{key}': value for key, value in values['policies'][policy].items()})
        rows.append(dict(**identity, policy=policy, inference='hard', q=arm['q'], a=arm['a'], v=arm['v'],
                         ramp=recipe['ramp'], review=recipe['review'], **metrics, **budget, **accounting, **hashes,
                         optimizer_bytes=tensor_bytes(adam.state_dict().values()), exact_source_replay=reference is not None))
        curves.extend(dict(world=identity['world'], label=arm['label'], policy=policy, inference='hard',
                           step=step, tokens=step * data.BATCH, panel=panel, e=e, **point)
                      for (step, panel, e), point in sorted(scored.items()))
    return rows, curves


def source_reference(source, record, cfg, folder):
    points = report.read_metrics(source.file(folder + '/metrics.csv'))
    endpoints = {}
    for step, name in ar.ENDPOINTS.items():
        member = f'{folder}/{name}.pt'
        saved = torch.load(source.file(member), map_location='cpu', weights_only=True)
        assert source.used[member] == record[name]['file_sha256']
        assert saved['config'] == cfg and saved['step'] == saved['data_cursor'] == step
        assert saved['tokens'] == step * data.BATCH
        assert all(saved[key] == record[name][key] for key in ('weights_sha256', 'canonical_sha256'))
        endpoints[name] = saved
    with np.load(source.file(folder + '/updates.npz'), allow_pickle=False) as saved:
        updates = {key: saved[key] for key in ('loss', 'qk_groups', 'lr_q', 'lr_c', 'lr_v', 'loads', 'qk_steps',
                                              'condition_steps', 'value_steps', 'grad_norm', 'delta_norm')}
        np.testing.assert_array_equal(saved['parameters'], core.PARAMETERS)
    return updates, points, endpoints


def world_run(out, source_rel, dataset_rel, pins, setup, record, item, arms, recipe_sha):
    import universal as u

    source, dataset = dose.open_archives(u, source_rel, dataset_rel)
    assert (source.sha, dataset.sha) == pins
    world = record['world']
    assert item['world'] == world and item['file'] == f'w{world}.npz'
    assert item['sha'] == dataset.manifest['files'][item['file']]
    train, panels, stream = qr.read_world(dataset.file(item['file']), item['sha'], u)
    raw = compute.raw_arm(source, record, None, setup, dataset, item, stream, u)
    cfg = raw['cfg']
    warmed = compute.warm_head(source, cfg)
    tables, prior_sha = load_condition(source, cfg, warmed, train)
    condition_sha = prior.condition_hash(*tables)
    warm_cost = (float(raw['seconds'][:data.WARM].sum(dtype=np.float64)),
                 data.WARM * data.BATCH * warmed.budget()['forward_mac_per_example'])
    folder = 'train/' + record['dir']
    reference = source_reference(source, record, cfg, folder) if any(replay_matches(arm, cfg['arm']) for arm in arms) else None
    dest = out / f'w{world}'
    dest.mkdir()
    runs, curves = [], []
    for arm in arms:
        model, adam = start(warmed, arm['mode'], tables)
        verify_start(model, warmed, panels, condition_sha)
        exact = replay_matches(arm, cfg['arm'])
        fork_sha = qr.weights_hash(model)
        if exact and prior_sha is not None:
            assert fork_sha == cfg['fork_weight_sha256']
        identity = dict(world=world, label=arm['label'], mode=arm['mode'], source=source.root.name,
                        source_label=record['label'], source_manifest_sha256=source.sha, data=cfg['data'],
                        data_manifest_sha256=dataset.sha, stream_sha256=stream, data_sha256=item['sha'],
                        warm_sha256=cfg['warm_sha256'], warm_file_sha256=source.used[cfg['warm_checkpoint']],
                        prior_sha256=prior_sha, condition_sha256=condition_sha, fork_sha256=fork_sha,
                        recipe_sha256=recipe_sha)
        rows, series = train_arm(u, dest / arm['label'], model, adam, identity, arm, cfg, train,
                                 panels, warm_cost, raw['prior'], reference if exact else None)
        runs.extend(rows)
        curves.extend(series)
    return runs, curves, dict(source=source.finish(), dataset=dataset.finish())


def access(u, out, role, relative):
    receipt = out / f'access_{role}.json'
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', '--asset', u.registry_id(relative),
                    '--output', str(receipt.resolve())], cwd=u.REPO, check=True)
    return receipt.name, u.sha(receipt)


def run(args):
    import universal as u
    import util

    assert all(name.isidentifier() for name in (args.name, args.source, args.label))
    assert args.worlds and len(args.worlds) == len(set(args.worlds)) and args.workers > 0
    recipe_path = args.recipe.resolve()
    recipe_bytes = recipe_path.read_bytes()
    recipe_sha = sha256(recipe_bytes).hexdigest()
    arms = validate_recipe(json.loads(recipe_bytes))
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    source_rel = 'v5/' + args.source
    source_receipt = access(u, out, 'source', source_rel)
    discovery = dose.st.Archive(u, source_rel, 'v5_qk_run')
    setup = u.read(discovery.file('config.json'))
    qr.validate_config(setup)
    dataset_rel = 'inputs/' + setup['data']
    receipts = dict((source_receipt, access(u, out, 'dataset', dataset_rel)))
    source, dataset = dose.open_archives(u, source_rel, dataset_rel)
    assert source.sha == discovery.sha
    source.file('config.json')
    manifest = source.manifest
    assert manifest['steps'] == data.STEPS and manifest['tokens_per_arm'] == data.STEPS * data.BATCH
    assert manifest['panel_order'] == list(qr.PANELS)
    assert manifest['old_seen_steps'] == list(qr.OLD_STEPS) and manifest['other_panel_steps'] == list(qr.BOUNDARIES)
    worlds = set(args.worlds)
    records = online.qc.side.indexed([row for row in manifest['records'] if row['label'] == args.label and row['world'] in worlds],
                                     lambda row: row['world'], worlds)
    items = online.qc.side.indexed([row for row in dataset.manifest['records'] if row['world'] in worlds],
                                   lambda row: row['world'], worlds)
    assert worlds <= set(setup['worlds']) & set(dataset.manifest['worlds'])
    r = online.replay.r
    modules = (*online.qc.source_modules(u, util), sys.modules[__name__], online, smooth, online.replay,
               r, r.cache, r.credit, r.credit.s, r.profile, online.base, dose, sys.modules['syn_report'])
    paths, hashes = dose.sc.copy_sources(out, u, tuple(dict.fromkeys(modules)))
    with (out / 'src' / 'recipe.json').open('xb') as handle:
        handle.write(recipe_bytes)
    pins = source.sha, dataset.sha
    settings = dict(options=dict(vars(args), recipe=str(recipe_path)), command=[sys.executable, *sys.argv],
                    device='cpu', threads_per_worker=1, deterministic=True, dtype='float32', torch=str(torch.__version__),
                    numpy=np.__version__, source_config=setup, recipe=arms, recipe_sha256=recipe_sha, alphas=ALPHAS,
                    condition_tensors=CONDITION, policies=POLICIES,
                    schedule='Inherit source ramp and review freeze. Replace main-task QK, condition and V rates with recipe values. Tied uses true groups in training only.',
                    clock='EMA starts from each fork and interpolates its current post-step condition tensors when condition Adam advances, including during review if enabled. Scratch uses live Q, K and V.',
                    accounting='Charge archival warm and prior update clocks, measured main native updates and the selected EMA initialization and writes. Forward matrix MACs include warm and prior. Exclude evaluation, hashing, I/O and pointwise work. Trainable counts are logical parameters enabled by the main schedule.',
                    evaluation='Use the original schedule and acceptance on held-out panels. Stable mid adds every scheduled old-seen rare pass from mixed update 192 through 384 to strict.')
    u.save(out / 'settings.json', settings)
    completed = {}
    readers = dict(source=source, dataset=dataset)
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, (out / 'curves.csv').open('x', newline='') as handle, \
            ProcessPoolExecutor(max_workers=min(args.workers, len(args.worlds)), mp_context=mp.get_context('spawn'),
                                initializer=qr.cpu_setup) as pool:
        jobs = {pool.submit(world_run, out, source_rel, dataset_rel, pins, setup, records[w], items[w], arms, recipe_sha): w
                for w in args.worlds}
        writer = None
        for job in as_completed(jobs):
            world = jobs[job]
            rows, curves, bindings = job.result()
            assert len(rows) == len(arms) * len(POLICIES) and all(row['world'] == world for row in rows)
            for role, binding in bindings.items():
                reader = readers[role]
                assert (binding['path'], binding['sha256']) == (str(reader.path), reader.sha)
                for name, digest in binding['files'].items():
                    assert reader.manifest['files'][name] == digest
                    reader.used[name] = digest
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(curves[0]))
                writer.writeheader()
            writer.writerows(curves)
            handle.flush()
            completed[world] = rows
            progress.write(json.dumps(dict(world=world, status='complete', utc=qr.utc_now())) + '\n')
    report.write_csv(out / 'runs.csv', [row for world in args.worlds for row in completed[world]])
    bindings = {role: reader.finish() for role, reader in readers.items()}
    u.save(out / 'inputs.json', bindings)
    dose.sc.verify_sources(out, u, paths, hashes)
    assert u.sha(recipe_path) == u.sha(out / 'src' / 'recipe.json') == recipe_sha
    u.check_files(out, receipts)
    u.seal(out, dict(kind='v5_qk_direct', inputs=bindings, settings=settings, sources=hashes,
                     recipe_sha256=recipe_sha, access_sha256=receipts))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--source', required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--worlds', nargs='+', type=int, required=True)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
