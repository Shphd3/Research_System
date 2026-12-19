"""Audit frozen four-branch QK checkpoints with counterfactual route selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import permutations, product
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

import qk_aggregate as agg
import qk_aggregate_run as ar
import qk_data as data
import qk_report as report
import qk_run as qr
import syn_confirm as sc
import syn_transfer as st


Q24_WORLDS = frozenset(range(173501, 173541))
TRACE_WORLD = 173510
RULES = range(4)
BRANCH_ATOL = 2e-5
METRICS = ('accuracy', 'nll', 'risk', 'attn_mass', 'attn_acc')


class AnalysisArchive(st.Archive):
    """Pin a sealed QK aggregate bundle by its analysis tag and manifest hash."""

    def __init__(self, u, tag):
        assert tag.isidentifier(), tag
        relative = 'analysis/' + tag
        self.u = u
        self.root = u.ROOT / relative
        self.path = self.root / 'manifest.json'
        self.sha = u.sha(self.path)
        self.manifest = u.read(self.path)
        assert self.manifest['kind'] == 'v5_qk_aggregate', self.path
        assert self.manifest['config']['name'] == tag, self.path
        if 'id' in self.manifest:
            assert self.manifest['id'] == u.registry_id(relative), self.path
        self.used = {}


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def index_rows(rows, key, expected):
    index = {key(row): row for row in rows}
    assert len(index) == len(rows) and index.keys() == expected
    return index


def fit_assignment(joint_old_seen_nll):
    """Fit on the joint old_seen rule-by-branch mean expected NLL matrix."""
    private = range(1, 4)
    best = min(permutations(private), key=lambda order: sum(
        joint_old_seen_nll[e, branch] for e, branch in zip(private, order, strict=True)))
    independent = joint_old_seen_nll[1:, 1:].argmin(axis=1) + 1
    return (0, *best), (0, *map(int, independent))


def route_policies(native, nll, bijection, independent, e):
    """Use frozen maps for rule policies and clean-outcome NLL for the upper bound."""
    return dict(native=native, bijective=np.full_like(native, bijection[e]),
                independent=np.full_like(native, independent[e]), cycle=np.asarray(agg.CYCLE)[native],
                public=np.zeros_like(native), clairvoyant=nll.argmin(axis=1))


def observation(scores, attention, clean, position):
    """Per-example metrics with an optional branch dimension before the class axis."""
    return dict(accuracy=scores.argmax(-1) == clean, nll=data.expected_nll(scores, clean),
                attn_mass=np.take_along_axis(attention, position[..., None], axis=-1).squeeze(-1),
                attn_acc=attention.argmax(-1) == position)


def reduce_metrics(values):
    row = {key: float(value.mean()) for key, value in values.items()}
    return dict(n=len(values['nll']), **row, risk=row['nll'] - report.ENTROPY)


def check_archived(row, actual):
    assert int(row['n']) == actual['n']
    for key in METRICS:
        assert float(row[key]) == actual[key], (key, row[key], actual[key])


def check_selected(full, hard):
    """Require numerical parity and count argmax differences at near ties."""
    np.testing.assert_allclose(full, hard, atol=BRANCH_ATOL, rtol=0)
    rows = np.arange(len(hard))
    selected, deployed = full.argmax(-1), hard.argmax(-1)
    np.testing.assert_array_less(hard[rows, deployed] - hard[rows, selected], 2 * BRANCH_ATOL)
    return int(np.count_nonzero(selected != deployed))


@torch.no_grad()
def read_panel(model, panel, parts):
    x = panel['x'].flatten(0, 1)
    log_gate, logits, attention, _ = agg._read(model, x, 'probability', parts, 'native')
    hard_gate, hard_logits, hard_attention, pick = agg._read(model, x, 'hard', parts, 'native')
    torch.testing.assert_close(log_gate, hard_gate, atol=0, rtol=0)
    assert torch.equal(pick, log_gate.argmax(-1))
    assert all(t.isfinite().all() for t in (log_gate, logits, attention, hard_logits, hard_attention))
    clean, pos = panel['y'], panel['pos']
    n = clean.shape[1]
    scores = logits.double().numpy().reshape(4, n, 4, data.COLORS)
    weights = attention.double().numpy().reshape(4, n, 4, 4)
    deployed_scores = hard_logits.double().numpy().reshape(4, n, data.COLORS)
    deployed_weights = hard_attention.double().numpy().reshape(4, n, 4)
    probabilities = log_gate.exp().double().numpy().reshape(4, n, 4)
    picks = pick.numpy().reshape(4, n)
    for e in RULES:
        selected = np.arange(n), picks[e]
        ties = dict(color_argmax_near_ties=check_selected(scores[e][selected], deployed_scores[e]),
                    row_argmax_near_ties=check_selected(weights[e][selected], deployed_weights[e]))
        branches = observation(scores[e], weights[e], np.broadcast_to(clean[e, :, None], (n, 4)),
                               np.broadcast_to(pos[e, :, None], (n, 4)))
        native = observation(deployed_scores[e], deployed_weights[e], clean[e], pos[e])
        yield branches, native, picks[e], probabilities[e], ties


def panel_rows(reads, mapping, identity, archived):
    policies, matrix = [], []
    bijection, independent = mapping
    for e, (branches, native, pick, probabilities, ties) in enumerate(reads):
        key = dict(identity, e=e)
        native_metrics = reduce_metrics(native)
        check_archived(archived[e], native_metrics)
        n = native_metrics['n']
        gate_counts = np.bincount(pick, minlength=4)
        mean_probs = probabilities.mean(axis=0)
        gate = {f'gate_count_{i}': int(gate_counts[i]) for i in RULES}
        gate.update({f'gate_probability_{i}': float(mean_probs[i]) for i in RULES})
        choices = route_policies(pick, branches['nll'], bijection, independent, e)
        for policy, selected in choices.items():
            metrics = native_metrics if policy == 'native' else reduce_metrics({
                name: values[np.arange(n), selected] for name, values in branches.items()})
            counts = np.bincount(selected, minlength=4)
            policies.append(dict(**key, policy=policy, **metrics, **gate, **ties,
                                 **{f'selected_count_{i}': int(counts[i]) for i in RULES}))
        for i in RULES:
            metrics = reduce_metrics({name: values[:, i] for name, values in branches.items()})
            matrix.append(dict(**key, branch=i, **metrics, gate_count=int(gate_counts[i]),
                               gate_fraction=float(gate_counts[i] / n), gate_probability=float(mean_probs[i]),
                               bijective=i == bijection[e], independent=i == independent[e],
                               meets_tail_thresholds=metrics['accuracy'] >= report.TAIL_ACC and metrics['risk'] <= report.TAIL_R))
    return policies, matrix


def read_analysis(archive, tag, source_name, source, dataset, source_cfg, worlds):
    u = archive.u
    manifest = archive.manifest
    options = manifest['config']
    assert (options['source'], options['operation']) == (source_name, 'train'), tag
    assert sorted(options['worlds']) == sorted(manifest['worlds']) == sorted(worlds)
    assert u.read(archive.file('settings.json')) == manifest['settings']
    assert manifest['settings']['options'] == options and manifest['settings']['source_config'] == source_cfg
    assert u.read(archive.file('inputs.json')) == manifest['inputs']
    archive.file('access.json')
    assert archive.used['access.json'] == manifest['access_sha256']
    for key, original in (('source', source), ('dataset', dataset)):
        identity = manifest['inputs'][key]
        assert (Path(identity['path']).resolve(), identity['sha256']) == (original.path.resolve(), original.sha)
        assert all(original.manifest['files'][name] == digest for name, digest in identity['files'].items())
    for name, digest in manifest['sources'].items():
        assert manifest['files']['src/' + name] == digest
    arms = options['arms']
    assert arms and len(set(arms)) == len(arms)
    key = lambda row: (int(row['world']), row['arm'])
    run_rows = read_csv(archive.file('runs.csv'))
    assert all(row['primary'] == str(row['inference'] == 'hard') for row in run_rows)
    primary = index_rows([r for r in run_rows if r['primary'] == 'True'], key, set(product(worlds, arms)))
    curves = {k: {} for k in primary}
    for row in read_csv(archive.file('curves.csv')):
        step = int(row['step'])
        if row['inference'] == 'hard' and step in ar.ENDPOINTS:
            block = curves[key(row)]
            coord = step, row['panel'], int(row['e'])
            assert coord not in block and int(row['tokens']) == step * data.BATCH
            block[coord] = row
    expected = set(product(ar.ENDPOINTS, qr.PANELS, RULES))
    assert all(block.keys() == expected for block in curves.values())
    return options, primary, curves


def read_endpoint(path, step, settings, stamp, model, optimizer, initial, parts):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    assert payload['config'] == settings and payload['step'] == payload['data_cursor'] == step
    assert payload['tokens'] == step * data.BATCH
    model.load_state_dict(payload['model'], strict=True)
    optimizer.load_state_dict(payload['optimizer'], strict=True)
    assert qr.weights_hash(model) == payload['weights_sha256'] == stamp
    assert qr.weights_hash(model, canonical=True) == payload['canonical_sha256']
    restored = optimizer.state_dict()
    torch.testing.assert_close(restored, payload['optimizer'], atol=0, rtol=0)
    for key, value in restored.items():
        assert torch.isfinite(value).all(), key
        if key.endswith('_steps'):
            assert ((0 <= value) & (value <= step - data.WARM)).all(), key
        if key.endswith('_v'):
            assert (value >= 0).all(), key
    assert optimizer.qk_steps[0] == 0
    for name in model.state_dict().keys() & {'W', 'Wprivate', 'Q0', 'K0'}:
        torch.testing.assert_close(model.state_dict()[name], initial[name], atol=0, rtol=0)
    for name in ('Q', 'K'):
        frozen = slice(None) if name.lower() not in parts or settings['init'] == 'wblank' else slice(1)
        torch.testing.assert_close(getattr(model, name)[frozen], initial[name][frozen], atol=0, rtol=0)
    return payload['canonical_sha256']


def check_identity(row, expected):
    for key, value in expected.items():
        assert row[key] == str(value), (key, row[key], value)


def audit_arm(out, archive, tag, options, row, points, cfg, warmed, forked, panels, identity):
    arm = row['arm']
    read, parts, value, deploy = ar.ARMS[arm]
    assert read == 'probability' and 'hard' in deploy
    init, free_lr = options['init'], options.get('free_lr', 0.)
    write = options.get('write', 'all')
    ar.validate_initialization('train', (arm,), init)
    ar.validate_write('train', (arm,), write)
    ar.validate_free_lr('train', (arm,), init, write, options['lr'], free_lr)
    check_identity(row, dict(**identity, init=init, train_read=read, parts=parts, value=value, inference='hard'))
    if write != 'all':
        assert row['write'] == write
    if free_lr:
        assert float(row['free_lr']) == free_lr
    for point in points.values():
        check_identity(point, dict(**identity, init=init, train_read=read, arm=arm, inference='hard'))
    world = cfg['world']
    prefix = f'w{world}/{arm}'
    settings = archive.u.read(archive.file(f'{prefix}/config.json'))
    seed = cfg['seed'] + 700000
    model, optimizer = ar.new_arm(warmed, forked, seed, arm, init=init, free_lr=free_lr)
    expected = dict(identity=identity, source_config=cfg, arm=arm, training_read=read, parts=parts, value=value,
                    init=init, primary_read='hard', seed=seed, fork_sha256=qr.weights_hash(model),
                    source_fork_sha256=cfg['fork_weight_sha256'])
    assert all(settings[key] == value for key, value in expected.items())
    assert settings['evaluation_reads'] == (['hard', 'hard_cycle', 'pick0'] if init in agg.W_INITIALIZATIONS else list(deploy))
    assert settings.get('free_lr', 0.) == free_lr and settings.get('write', 'all') == write
    assert row['fork_sha256'] == expected['fork_sha256']
    check_identity(row, ar.parameter_counts(model, parts, value, read))
    initial = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    model.eval().requires_grad_(False)
    rows, matrix, trace, endpoints = [], [], {}, {}
    base = dict(run=tag, world=world, arm=arm, init=init, free_lr=free_lr)
    for step, mark in ar.ENDPOINTS.items():
        relative = f'{prefix}/{mark}.pt'
        canonical = read_endpoint(archive.file(relative), step, settings, row[f'{mark}_sha256'],
                                  model, optimizer, initial, parts)
        endpoints[mark] = dict(file=relative, file_sha256=archive.used[relative],
                               weights_sha256=row[f'{mark}_sha256'], canonical_sha256=canonical)
        for panel in qr.PANELS:
            reads = list(read_panel(model, panels[panel], parts))
            if (step, panel) == (qr.JOINT, 'old_seen'):
                fit_nll = np.stack([values['nll'].mean(axis=0) for values, *_ in reads])
                mapping = fit_assignment(fit_nll)
            archived = [points[step, panel, e] for e in RULES]
            new, branches = panel_rows(reads, mapping, dict(**base, step=step, panel=panel), archived)
            rows.extend(new)
            matrix.extend(branches)
            if world == TRACE_WORLD:
                for e, (values, native, selected, probs, _) in enumerate(reads):
                    coordinate = f'{mark}_{panel}_e{e}'
                    arrays = dict(pick=selected, gate_probability=probs, **values,
                                  **{f'native_{key}': value for key, value in native.items()})
                    choices = route_policies(selected, values['nll'], *mapping, e)
                    arrays.update({f'branch_{key}': value for key, value in choices.items()})
                    trace.update({f'{coordinate}_{key}': value for key, value in arrays.items()})
        assert qr.weights_hash(model) == endpoints[mark]['weights_sha256']
    if trace:
        np.savez_compressed(out / f'trace_{world}_{tag}_{arm}.npz', **trace)
    assignment = dict(**base, **{f'bijective_e{e}': mapping[0][e] for e in RULES},
                      **{f'independent_e{e}': mapping[1][e] for e in RULES})
    return rows, matrix, assignment, dict(**base, strict=row['strict'] == 'True', endpoints=endpoints)


def process_world(out, world, source_name, tags, source_cfg, raw_records, item, work, pins):
    import universal as u

    source = st.Archive(u, 'v5/' + source_name, 'v5_qk_run')
    dataset = st.Archive(u, 'inputs/' + source_cfg['data'], 'v5_qk_evidence')
    archives = {tag: AnalysisArchive(u, tag) for tag in tags}
    inputs = dict(source=source, dataset=dataset, **archives)
    assert {name: (archive.path.resolve(), archive.sha) for name, archive in inputs.items()} == pins
    filename = f'w{world}.npz'
    assert item['file'] == filename and item['sha'] == dataset.manifest['files'][filename]
    training, panels, stream = qr.read_world(dataset.file(filename), item['sha'], u)
    forks, rows, matrix, assignments, stamps = {}, [], [], [], []
    for tag, options, row, points in work:
        label = options['label']
        if label not in forks:
            record = raw_records[label]
            assert record['dir'] == f'w{world}_{label}'
            cfg = u.read(source.file(f'train/{record["dir"]}/config.json'))
            arm, = (arm for arm in source_cfg['arms'] if arm['label'] == label)
            assert cfg['world'] == world and cfg['arm'] == arm and cfg['warm'] == source_cfg['warm']
            assert cfg['seed'] == world + source_cfg['seed_offset']
            assert cfg['data'] == source_cfg['data'] and cfg['data_manifest_sha256'] == dataset.sha
            assert cfg['data_file_sha256'] == item['sha'] and cfg['stream_sha256'] == stream == record['stream_sha256']
            assert cfg['warm_sha256'] == record['warm_sha256']
            forked, _ = st.load_fork(source, cfg, training)
            with torch.random.fork_rng(devices=[]):
                warmed = st.core.Head(arm['d'], arm['c'], device='cpu', dtype=torch.float32)
            warm = torch.load(source.file(cfg['warm_checkpoint']), map_location='cpu', weights_only=True)
            warmed.load_state_dict(warm['model'], strict=True)
            assert qr.weights_hash(warmed) == warm['weights_sha256']
            assert qr.weights_hash(warmed, canonical=True) == warm['canonical_sha256'] == cfg['warm_sha256']
            forks[label] = cfg, warmed, forked
        cfg, warmed, forked = forks[label]
        identity = dict(source=source_name, label=label, world=world, data=cfg['data'], stream_sha256=stream,
                        data_sha256=item['sha'], warm_sha256=cfg['warm_sha256'], prior_sha256=cfg['prior_checkpoint_sha256'])
        new, branches, assignment, stamp = audit_arm(out, archives[tag], tag, options, row, points, cfg,
                                                     warmed, forked, panels, identity)
        rows.extend(new)
        matrix.extend(branches)
        assignments.append(assignment)
        stamps.append(stamp)
    return rows, matrix, assignments, stamps, {name: archive.finish() for name, archive in inputs.items()}


def summarize(rows, worlds):
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in ('run', 'arm', 'step', 'panel', 'e', 'policy'))
        groups.setdefault(key, []).append(row)
    result = []
    for (run, arm, step, panel, e, policy), block in groups.items():
        assert sorted(row['world'] for row in block) == sorted(worlds)
        result.append(dict(run=run, arm=arm, step=step, panel=panel, e=e, policy=policy, worlds=len(worlds),
                           **{key: float(np.mean([row[key] for row in block])) for key in METRICS}))
    return result


def run(args):
    import universal as u
    import util

    assert args.name.isidentifier() and all(tag.isidentifier() for tag in args.runs)
    assert len(set(args.runs)) == len(args.runs) and args.name not in args.runs
    assert args.workers > 0 and len(args.worlds) == len(set(args.worlds))
    assert not {'source', 'dataset'} & set(args.runs)
    if args.source == 'q24a':
        assert set(args.worlds) == Q24_WORLDS
    source_rel, dataset_rel = 'v5/' + args.source, 'inputs/' + ar.DATASETS[args.source]
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    flags = [arg for rel in (source_rel, dataset_rel) for arg in ('--asset', u.registry_id(rel))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    source = st.Archive(u, source_rel, 'v5_qk_run')
    dataset = st.Archive(u, dataset_rel, 'v5_qk_evidence')
    assert source.manifest['data_asset'] == dataset.manifest['id']
    assert source.manifest['data_manifest_sha256'] == dataset.sha
    assert source.manifest['steps'] == data.STEPS and source.manifest['tokens_per_arm'] == data.STEPS * data.BATCH
    fields = ('span', 'batch', 'warm', 'mix', 'review', 'eval_rows', 'noise')
    assert tuple(dataset.manifest[key] for key in fields) == (45, data.BATCH, data.WARM, data.MIX,
                                                             data.REVIEW, data.EVAL_ROWS, data.NOISE)
    source_cfg = u.read(source.file('config.json'))
    assert source_cfg['data'] == ar.DATASETS[args.source]
    assert set(args.worlds) <= set(source_cfg['worlds']) & set(dataset.manifest['worlds'])
    items = index_rows(dataset.manifest['records'], lambda row: row['world'], set(dataset.manifest['worlds']))
    archives = {tag: AnalysisArchive(u, tag) for tag in args.runs}
    work = {world: [] for world in args.worlds}
    labels = set()
    for tag, archive in archives.items():
        options, primary, curves = read_analysis(archive, tag, args.source, source, dataset, source_cfg, args.worlds)
        labels.add(options['label'])
        for key, row in primary.items():
            work[key[0]].append((tag, options, row, curves[key]))
    raw = index_rows([r for r in source.manifest['records'] if r['world'] in work and r['label'] in labels],
                     lambda r: (r['world'], r['label']), set(product(args.worlds, labels)))
    inputs = dict(source=source, dataset=dataset, **archives)
    pins = {name: (archive.path.resolve(), archive.sha) for name, archive in inputs.items()}
    prefix_bank = sys.modules[st.latent.PrefixRouter.__module__]
    paths, sources = sc.copy_sources(out, u, (sys.modules[__name__], ar, agg, data, qr, report, st, st.core,
                                             st.gain, st.latent, st.prior, prefix_bank, prefix_bank.learn,
                                             sys.modules[st.TopKSAE.__module__], u, util))
    rows, matrix, assignments, stamps = [], [], [], []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(work)), mp_context=mp.get_context('spawn'),
                             initializer=qr.cpu_setup) as pool:
        futures = [pool.submit(process_world, out, world, args.source, args.runs, source_cfg,
                               {label: raw[world, label] for label in labels}, items[world], work[world], pins)
                   for world in args.worlds]
        for future in futures:
            policies, branches, fitted, checked, used = future.result()
            rows.extend(policies)
            matrix.extend(branches)
            assignments.extend(fitted)
            stamps.extend(checked)
            for name, archive in inputs.items():
                identity = used[name]
                assert (identity['path'], identity['sha256']) == (str(archive.path), archive.sha)
                for file, digest in identity['files'].items():
                    assert archive.manifest['files'][file] == digest
                    archive.used[file] = digest
    for name, table in (('world', rows), ('branches', matrix), ('assignments', assignments),
                        ('means', summarize(rows, args.worlds))):
        report.write_csv(out / f'{name}.csv', table)
    lineage = {name: archive.finish() for name, archive in inputs.items()}
    u.save(out / 'inputs.json', lineage)
    u.save(out / 'checkpoints.json', stamps)
    settings = dict(config=vars(args), command=[sys.executable, *sys.argv], torch=str(torch.__version__),
                    numpy=np.__version__, device='cpu', threads_per_worker=1, branch_atol=BRANCH_ATOL,
                    assignment='Fit on step 768 old_seen only using clean answers and rule IDs. Minimize sum of the three private rule mean expected NLLs. Rule 0 maps to branch 0. Independent may reuse a branch.',
                    evaluation='Apply the same maps to every panel at both endpoints. Rule policies use rule IDs and are diagnostic. Clairvoyant uses the clean answer to choose minimum expected NLL per example from all four branches.',
                    ties='Use lowest index for argmin and argmax ties and lexicographic order for tied bijections. Score native with the deployed hard kernel and count near-tie disagreements against the all-branch kernel.',
                    averaging='Examples are averaged within each rule and worlds are weighted equally within each run and arm. Clairvoyant bounds NLL only.',
                    trace_world=TRACE_WORLD, trace_order='Original example order within panel and rule')
    u.save(out / 'settings.json', settings)
    sc.verify_sources(out, u, paths, sources)
    assert u.sha(receipt) == receipt_sha
    u.seal(out, dict(kind='v5_qk_route_audit', inputs=lineage, sources=sources,
                     access_sha256=receipt_sha, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--source', choices=ar.DATASETS, required=True)
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=3)
    run(parser.parse_args())
