"""Replay public review from sealed joint weights and Adam state on CPU.

Usage: python v5/qk_review.py TAG CONFIG. Outputs are under analysis/TAG.
Each branch runs the same archived review examples in the original order.
"""
import argparse
import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

import qk_core as core
import qk_data as data
import qk_gain as gain
import qk_recombine as recombine
import qk_report as report
import qk_run as qr


ARMS = ('original', 'q_only', 'gate_only', 'both', 'freeze_q', 'v_only', 'reset_m', 'momentum_only')
SCOPES = {'q_only': 'qk', 'gate_only': 'gate', 'both': 'both'}
RAW_FIELDS = ('pred', 'attn_pred', 'attn_hit', 'nll', 'attn_mass')
PAIRED = {'tail_post_risk': -1, 'e0_post_risk': -1, 'tail_held_post_accuracy': 1,
          'tail_review_correct_to_wrong': -1, 'tail_review_wrong_to_correct': 1, 'strict_after': 1}
SEED, DRAWS = 121707, 4096


def validate_config(cfg):
    assert cfg.keys() == {'sources', 'cut'} and cfg['sources']
    assert math.isfinite(cfg['cut']) and 0 < cfg['cut'] <= 1
    names = []
    for source in cfg['sources']:
        assert source.keys() == {'tag', 'label'} and all(name.isidentifier() for name in source.values())
        names.append((source['tag'], source['label']))
    assert len(names) == len(set(names))


def recipe(arm, warm):
    assert (arm['mode'], arm['d'], arm['c'], arm['review']) == ('gain', 32, 32, 'normal')
    spec = arm['spec']
    gain.validate_spec(spec)
    assert spec.keys() == gain.latent.SPEC_FIELDS
    assert (spec['read'], spec['credit']) == ('hard', 'soft')
    assert len(arm['q']) == gain.ROUTES and arm['q'][0] == 0
    return dict(warm=warm, arm={key: value for key, value in arm.items() if key not in ('label', 'q')})


def exact(actual, expected, path='state'):
    assert type(actual) is type(expected), path
    if torch.is_tensor(actual):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=path)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys(), path
        for key in actual:
            exact(actual[key], expected[key], f'{path}[{key!r}]')
    elif isinstance(actual, (tuple, list)):
        assert len(actual) == len(expected), path
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            exact(left, right, f'{path}[{index}]')
    else:
        assert actual == expected, (path, actual, expected)


def restore(saved, cfg):
    """Assign independent tensor copies, including frozen factors and all clocks."""
    with torch.random.fork_rng(devices=[]):
        warmed = core.Head(32, 32, device='cpu', dtype=torch.float32)
        model = gain.Gain(warmed, cfg['arm']['spec'], seed=cfg['seed'] + 700000, mode='gain')
    state = gain.AdamState(model)
    model.load_state_dict(saved['model'], strict=True)
    state.load_state_dict(saved['optimizer'], strict=True)
    exact(model.state_dict(), saved['model'])
    exact(state.state_dict(), saved['optimizer'])
    assert qr.weights_hash(model) == saved['weights_sha256']
    assert qr.weights_hash(model, canonical=True) == saved['canonical_sha256']
    return model, state


def set_branch(model, branch, cut):
    if branch in SCOPES:
        model.spec = dict(model.spec, write=dict(cut=cut, scope=SCOPES[branch], prior_power=1.))
        gain.validate_spec(model.spec)


def review_rates(rates, branch):
    rates = dict(rates)
    if branch in ('freeze_q', 'v_only'):
        rates['lr_q'] = (0.,) * gain.ROUTES
    if branch == 'v_only':
        rates['lr_c'] = 0.
    return rates


@torch.no_grad()
def prefix_admission(model, x, cut):
    z = model.A[x[:, 42] - 71] * model.B[x[:, 43] - 83]
    gate = model.gate(z)
    log_gate = gate if model.spec['split'] else gate.log_softmax(-1)
    return len(x) if cut == 1 else int((log_gate[:, 0].exp() < cut).sum())


def clocks(state):
    return torch.cat((state.qk_steps, state.condition_steps, state.value_steps)).numpy().copy()


@torch.no_grad()
def reset_qk_momentum(state):
    state.Q_m[1:].zero_()
    state.K_m[1:].zero_()


def momentum_only_step(model, state, x, y, group=None, *, lr_q, lr_c, lr_v):
    """Update gate and V at the current weights, then apply zero-gradient QK Adam."""
    rates = torch.as_tensor(lr_q, dtype=torch.float64, device=model.Q.device)
    assert rates[0] == 0
    update = gain.step(model, state, x, y, group, lr_q=0., lr_c=lr_c, lr_v=lr_v)
    with torch.no_grad():
        advancing = rates != 0
        active = advancing.nonzero(as_tuple=True)[0]
        state.qk_steps.add_(advancing)
        for name in ('Q', 'K'):
            weight = getattr(model, name)
            before = weight.clone()
            gradient = torch.zeros_like(weight)
            if active.numel():
                offset = state.offsets(name, gradient, active, state.qk_steps, rates)
                weight.index_add_(0, active, offset)
            update['grad_norm'][name] = core._norm(name, gradient)
            update['delta_norm'][name] = core._norm(name, weight - before)
        update['qk_steps'] = state.qk_steps.clone()
    return update


def review_update(model, state, x, y, rates, branch, cut):
    admits = prefix_admission(model, x, cut)
    before = clocks(state)
    rates = review_rates(rates, branch)
    step_fn = momentum_only_step if branch == 'momentum_only' else gain.step
    update, seconds = qr.update_batch(model, state, x, y, None, None, rates, step_fn=step_fn)
    row = qr.record_update(update, seconds, rates, parameters=gain.PARAMETERS)
    q_admits = admits if branch in ('q_only', 'both') else 0 if branch in ('freeze_q', 'v_only', 'momentum_only') else len(x)
    gate_admits = admits if branch in ('gate_only', 'both') else 0 if branch == 'v_only' else len(x)
    return dict(**row, examples=len(x), prefix_admitted=admits, q_admitted=q_admits, gate_admitted=gate_admits,
                admission_fraction=admits / len(x), clock_increment=clocks(state) - before)


def strict(metrics):
    return (all(metrics[key] for key in ('warm_ok', 'gate_mix', 'gate_post', 'hit', 'tail_post_ok'))
            and metrics['tail_joint_worst_accuracy'] >= report.TAIL_ACC
            and metrics['tail_joint_worst_risk'] <= report.TAIL_R)


def update_totals(arrays):
    examples = int(arrays['examples'].sum())
    assert examples == data.REVIEW * data.BATCH
    increments = arrays['clock_increment'].sum(axis=0)
    moves = arrays['delta_norm']
    q, k, a, b, gate, v = moves.transpose(1, 0, 2)
    norms = dict(qk=np.sqrt((q ** 2 + k ** 2).sum(axis=1)),
                 gate=np.sqrt((a ** 2 + b ** 2 + gate ** 2).sum(axis=1)), v=v[:, 0])
    return dict(review_updates=len(moves), review_examples=examples,
                prefix_admitted=int(arrays['prefix_admitted'].sum()),
                admission_fraction=float(arrays['prefix_admitted'].sum() / examples),
                q_admitted=int(arrays['q_admitted'].sum()), gate_admitted=int(arrays['gate_admitted'].sum()),
                **{f'qk_clock_increment_{i}': int(n) for i, n in enumerate(increments[:gain.ROUTES])},
                condition_clock_increment=int(increments[-2]), value_clock_increment=int(increments[-1]),
                **{name + '_moving_updates': int(np.count_nonzero(norm)) for name, norm in norms.items()},
                **{name + '_path_norm': float(norm.sum()) for name, norm in norms.items()},
                review_mean_train_loss=float(arrays['loss'].mean()), review_step_seconds=float(arrays['step_seconds'].sum()))


def read_checkpoint(path, cfg, stamp, step):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['config'] == cfg and saved['step'] == saved['data_cursor'] == step
    assert saved['tokens'] == data.BATCH * step
    for key in ('weights_sha256', 'canonical_sha256'):
        assert saved[key] == stamp[key]
    return saved


def replay_branch(dest, identity, branch, cut, cfg, joint, final, training, panels, archived, recorded,
                  old_points, old_correctness, archived_loss, u):
    model, state = restore(joint, cfg)
    set_branch(model, branch, cut)
    points, correctness = dict(old_points), dict(old_correctness)
    snapshots = {panel: [] for panel in qr.PANELS}
    metrics_rows, updates = [], []

    def measure(step):
        for name in qr.PANELS if step in qr.BOUNDARIES else qr.PANELS[:1]:
            panel = panels[name]
            metrics, raw = qr.score_panel(model, panel, evaluate_fn=gain.evaluate)
            assert raw.keys() == set(RAW_FIELDS)
            if step == qr.JOINT or branch == 'original':
                recombine.check_replay(name, step, metrics, raw, archived, recorded)
            snapshots[name].append((step, raw))
            for row in metrics:
                e = row['e']
                point = report.recount_point(*(raw[key][e] for key in RAW_FIELDS), panel['y'][e], panel['pos'][e])
                points[step, name, e] = point
                metrics_rows.append(dict(step=step, tokens=step * data.BATCH, panel=name, e=e, **point))
            if step in qr.BOUNDARIES:
                correctness[step, name] = raw['pred'] == panel['y']

    measure(qr.JOINT)
    if branch == 'reset_m':
        reset_qk_momentum(state)
    x, y = training[:2]
    for step in range(qr.JOINT + 1, data.STEPS + 1):
        rates = qr.learning_rates(step, cfg['warm'], cfg['arm'])
        update = review_update(model, state, x[step - 1], y[step - 1], rates, branch, cut)
        updates.append(update)
        if branch == 'original':
            assert update['loss'] == archived_loss[step - qr.JOINT - 1], (identity, step)
        if step in qr.OLD_STEPS:
            measure(step)
    for name in recombine.FROZEN:
        exact(model.state_dict()[name], joint['model'][name])
    for name in ('Q', 'K'):
        exact(model.state_dict()[name][0], joint['model'][name][0])
        for suffix in ('_m', '_v'):
            key = name + suffix
            exact(state.state_dict()[key][0], joint['optimizer'][key][0])
    exact(state.qk_steps[0], joint['optimizer']['qk_steps'][0])
    if branch == 'original':
        exact(model.state_dict(), final['model'])
        exact(state.state_dict(), final['optimizer'])
        assert qr.weights_hash(model) == final['weights_sha256']
        assert qr.weights_hash(model, canonical=True) == final['canonical_sha256']
    arrays = {name: np.stack([row[name] for row in updates]) for name in updates[0]}
    metrics = report.run_metrics(points, correctness)
    pre = strict(report.run_metrics(old_points, old_correctness))
    post = strict(metrics)
    if branch == 'original':
        assert metrics == report.run_metrics(old_points, old_correctness) and pre == post
    detail = report.detail_rows(dict(**identity, branch=branch), points, correctness)
    heldout = {}
    for panel in qr.PANELS[1:]:
        before, after = (correctness[step, panel][1:] for step in (qr.JOINT, data.STEPS))
        heldout.update({panel + '_tail_review_' + key: value
                        for key, value in report.transition_counts(before, after).items()})

    metadata = dict(**identity, branch=branch, cut=cut, initial_step=qr.JOINT,
                    initial_weights_sha256=joint['weights_sha256'], source_config=cfg, effective_spec=model.spec)
    dest.mkdir(parents=True)
    u.save(dest / 'config.json', metadata)
    qr.checkpoint(dest / 'final.pt', model, state, data.STEPS, metadata,
                  lambda path, payload: torch.save(payload, path))
    steps = np.arange(qr.JOINT + 1, data.STEPS + 1)
    np.savez_compressed(dest / 'updates.npz', step=steps, tokens=steps * data.BATCH,
                        parameters=gain.PARAMETERS, clocks=('qk0', 'qk1', 'qk2', 'qk3', 'condition', 'value'), **arrays)
    qr.write_snapshots(dest / 'snapshots.npz', panels, snapshots)
    with (dest / 'metrics.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=qr.METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(metrics_rows)
    report.write_csv(dest / 'details.csv', detail)
    return dict(**identity, branch=branch, strict_preexisting=pre, strict_after=post,
                **metrics, **heldout, **update_totals(arrays), weights_sha256=qr.weights_hash(model),
                checkpoint_sha256=u.sha(dest / 'final.pt'))


def paired_rows(rows, worlds):
    lookup = {(row['world'], row['branch']): row for row in rows}
    assert len(lookup) == len(rows) and lookup.keys() == {(world, branch) for world in worlds for branch in ARMS}
    draws = np.random.default_rng(SEED).integers(len(worlds), size=(DRAWS, len(worlds)))
    original = [lookup[world, 'original'] for world in worlds]
    ident = {key: original[0][key] for key in ('source', 'label', 'data')}
    for branch in ARMS[1:]:
        treated = [lookup[world, branch] for world in worlds]
        for key, favor in PAIRED.items():
            baseline = [float(row[key]) for row in original]
            modified = [float(row[key]) for row in treated]
            yield dict(**ident, branch=branch, reference='original', metric=key,
                       **recombine.confirmation.paired_stat(modified, baseline, draws, favor=favor))


class Archive:
    def __init__(self, u, relative, kind):
        self.u, self.root = u, u.ROOT / relative
        self.path = self.root / 'manifest.json'
        self.sha = u.sha(self.path)
        self.manifest = recombine.confirmation.checked_manifest(self.path, self.sha, u)
        assert self.manifest['id'] == u.registry_id(relative) and self.manifest['kind'] == kind
        self.files = {}

    def check(self, names):
        files = {name: self.manifest['files'][name] for name in names if name not in self.files}
        self.u.check_files(self.root, files)
        self.files.update(files)

    def identity(self):
        assert self.u.sha(self.path) == self.sha
        self.u.check_files(self.root, self.files)
        return dict(path=str(self.path), sha256=self.sha, files=self.files)


def load_world(source, dataset, source_cfg, arm, record, item):
    u = source.u
    world, label = record['world'], arm['label']
    name = f'w{world}_{label}'
    assert record['dir'] == name
    prefix = f'train/{name}/'
    source.check(prefix + name for name in ('config.json', 'metrics.csv', 'snapshots.npz', 'updates.npz', 'joint.pt', 'final.pt'))
    folder = source.root / prefix
    cfg = u.read(folder / 'config.json')
    assert cfg['world'] == world and cfg['arm'] == arm and cfg['warm'] == source_cfg['warm']
    assert cfg['seed'] == world + source_cfg['seed_offset']
    assert cfg['data'] == source_cfg['data'] and cfg['data_manifest_sha256'] == dataset.sha
    assert cfg['warm_sha256'] == record['warm_sha256']
    filename = f'w{world}.npz'
    assert item['file'] == filename and item['sha'] == dataset.manifest['files'][filename] == cfg['data_file_sha256']
    dataset.check([filename])
    training, panels, stream = qr.read_world(dataset.root / filename, item['sha'], u)
    assert stream == cfg['stream_sha256'] == record['stream_sha256']
    assert not training[2][qr.JOINT:].any(), 'review must use public examples'
    checkpoints = []
    for name, step in recombine.ENDPOINTS:
        stamp = record[name]
        assert source.files[f'{prefix}{name}.pt'] == stamp['file_sha256']
        checkpoints.append(read_checkpoint(folder / (name + '.pt'), cfg, stamp, step))
    with np.load(folder / 'updates.npz', allow_pickle=False) as updates:
        np.testing.assert_array_equal(updates['step'], np.arange(1, data.STEPS + 1))
        np.testing.assert_array_equal(updates['tokens'], updates['step'] * data.BATCH)
        loss = updates['loss'][qr.JOINT:]
        assert loss.shape == (data.REVIEW,) and np.isfinite(loss).all()
    with np.load(folder / 'snapshots.npz', allow_pickle=False) as snapshots:
        archived = dict(snapshots)
    for panel in qr.PANELS:
        for key in ('y', 'pos'):
            np.testing.assert_array_equal(archived[f'{panel}_{key}'], panels[panel][key])
    recorded = report.read_metrics(folder / 'metrics.csv')
    old_points, old_correctness = report.recount(archived, recorded)
    return (cfg, *checkpoints, training, panels, archived, recorded, old_points, old_correctness, loss)


def strict_assets(u, out, assets, filename):
    flags = [arg for asset in assets for arg in ('--asset', asset)]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags,
                    '--output', str((out / filename).resolve())], cwd=u.REPO, check=True)


def run(tag, config_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u
    import util

    assert tag.isidentifier()
    cfg = u.read(config_path)
    validate_config(cfg)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    u.save(out / 'config.json', cfg)
    source_tags = list(dict.fromkeys(source['tag'] for source in cfg['sources']))
    strict_assets(u, out, [u.registry_id('v5/' + name) for name in source_tags], 'source_access.json')
    sources = {name: Archive(u, 'v5/' + name, 'v5_qk_run') for name in source_tags}
    configs = {}
    for name, source in sources.items():
        source.check(['config.json'])
        configs[name] = u.read(source.root / 'config.json')
        assert (source.manifest['steps'], source.manifest['tokens_per_arm']) == (data.STEPS, data.STEPS * data.BATCH)
    datasets = list(dict.fromkeys(config['data'] for config in configs.values()))
    assert all(name.isidentifier() for name in datasets)
    strict_assets(u, out, [u.registry_id('inputs/' + name) for name in datasets], 'data_access.json')
    corpora = {name: Archive(u, 'inputs/' + name, 'v5_qk_evidence') for name in datasets}
    for dataset in corpora.values():
        fields = ('span', 'batch', 'warm', 'mix', 'review', 'eval_rows', 'noise')
        assert tuple(dataset.manifest[key] for key in fields) == (45, data.BATCH, data.WARM, data.MIX,
                                                                 data.REVIEW, data.EVAL_ROWS, data.NOISE)
    plan = []
    for entry in cfg['sources']:
        name, label = entry['tag'], entry['label']
        config, source = configs[name], sources[name]
        arm, = (arm for arm in config['arms'] if arm['label'] == label)
        dataset = corpora[config['data']]
        assert source.manifest['data_asset'] == dataset.manifest['id']
        assert source.manifest['data_manifest_sha256'] == dataset.sha
        worlds = config['worlds']
        assert len(worlds) == len(set(worlds)) > 0
        records = recombine.confirmation.exact_index([r for r in source.manifest['records'] if r['label'] == label],
                                                     worlds, (label,))
        items = {r['world']: r for r in dataset.manifest['records']}
        assert len(items) == len(dataset.manifest['records']) and set(worlds) <= items.keys()
        plan.append((name, label, source, dataset, config, arm, worlds, records, items))
    common_recipe = recipe(plan[0][5], plan[0][4]['warm'])
    for name, label, _, _, config, arm, *_ in plan:
        assert recipe(arm, config['warm']) == common_recipe, (name, label, 'source recipes differ beyond Q rate')

    qr.cpu_setup()
    prefix_bank = sys.modules[gain.latent.PrefixRouter.__module__]
    modules = (core, data, gain, gain.latent, qr, recombine, recombine.confirmation, report,
               prefix_bank, prefix_bank.learn, u, util)
    code = [Path(__file__).resolve(), *(Path(module.__file__).resolve() for module in modules)]
    src = out / 'src'
    src.mkdir()
    hashes = {str(path): u.sha(path) for path in code}
    for path in code:
        shutil.copyfile(path, src / path.name)
    rows, paired = [], []
    for name, label, source, dataset, config, arm, worlds, records, items in plan:
        source_rows = []
        for world in worlds:
            bundle = load_world(source, dataset, config, arm, records[world, label], items[world])
            ident = dict(source=name, label=label, world=world, data=config['data'])
            for branch in ARMS:
                dest = out / 'runs' / name / label / f'w{world}' / branch
                dest.parent.mkdir(parents=True, exist_ok=True)
                source_rows.append(replay_branch(dest, ident, branch, cfg['cut'], *bundle, u))
            print(name, label, world, 'review replay complete', flush=True)
        rows.extend(source_rows)
        paired.extend(paired_rows(source_rows, worlds))
    report.write_csv(out / 'rows.csv', rows)
    report.write_csv(out / 'paired.csv', paired)
    assert all(u.sha(path) == u.sha(src / path.name) == hashes[str(path)] for path in code)
    inputs = dict(sources={name: source.identity() for name, source in sources.items()},
                  datasets={name: dataset.identity() for name, dataset in corpora.items()})
    u.save(out / 'inputs.json', inputs)
    settings = dict(command=[sys.executable, *sys.argv], torch=str(torch.__version__), numpy=np.__version__,
                    recipe=common_recipe, branches=ARMS, seed=SEED, draws=DRAWS,
                    interval='95% paired percentile, equal weights over worlds within each source and label.',
                    strict='Archived V5 warm, mix, hit, public review and final tail criteria, plus worst tail at joint.',
                    admission='Prefix count uses the current pre-update gate on all 64 examples in every branch. Q and gate admission count examples eligible to supply fresh gradients. Clock increments and movement are measured separately.',
                    momentum_controls='reset_m clears private QK first moments once after joint evaluation. momentum_only uses zero fresh QK gradients on every review update, with Adam clocks advancing for private slots with nonzero original rates. Gate and V use the original objective at the start of each update.',
                    movement='Path norm sums actual per-update block L2 displacements. Gate includes A and B.',
                    evaluation='Branch snapshots contain joint and review only. Aggregate metrics reuse verified archived warm and mix points before joint.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_qk_review', config=cfg, inputs=inputs, sources=hashes, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('config', type=Path)
    args = cli.parse_args()
    run(args.tag, args.config)
